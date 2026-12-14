"""Tune the diagnostic weight and decoder blend on source centers only."""

import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from medicalprohrust.experiments.metrics import bootstrap_counts, weighted_rank_metrics
from scripts.run_picai_task_aware_gpa import OUT as PRIOR
from scripts.run_picai_task_aware_gpa import (
    ci,
    coordinates,
    fit_rotation,
    load_panel,
    prepare,
    probability,
    representation,
    retrieval,
)

OUT = Path("outputs/picai_task_aware_gpa_followup")
PROTOCOL = Path("docs/picai_task_aware_gpa_followup.md")
LAMBDAS = (0.01, 0.1, 1, 10, 30, 100, 300)
FRACTIONS = (0, 0.1, 0.25, 0.5, 0.75, 1)
METHODS = (*LAMBDAS, 0, "concat")


def blend(local, native, fraction):
    return fraction * local + (1 - fraction) * native


def model_scores(train, test, y, methods):
    pre, start, cross = prepare(train)
    t, a = coordinates(pre, train.mean(1, dtype=float))
    tt, aa = coordinates(pre, test)
    scores, rotations, diagnostics = {}, {}, {}
    for method in dict.fromkeys(methods):
        if method == "concat":
            x, z = np.c_[t, a], np.c_[tt, aa]
        else:
            r = start
            if method:
                r, diagnostics[method] = fit_rotation(t, a, y, start, cross, method)
            rotations[method] = r
            x, z = representation(t, a, r), representation(tt, aa, r)
        scores[method] = probability(x, y, z)
    return scores, rotations, diagnostics, tt, aa


def tune(patches, y, sites, native):
    means = patches.mean(1, dtype=float)
    settings = {(method, fraction): [] for method in METHODS for fraction in FRACTIONS}
    for center in np.unique(sites):
        train = sites != center
        scores, *_ = model_scores(patches[train], means[~train], y[train], METHODS)
        for (method, fraction), values in settings.items():
            values.append(roc_auc_score(y[~train], blend(scores[method], native[~train], fraction)))

    def best(methods, fractions):
        candidates = [(m, w) for w in fractions for m in methods]
        return max(candidates, key=lambda x: np.mean(settings[x]))

    return {
        "extended": best(LAMBDAS, (1,)),
        "adaptive_task": best(LAMBDAS, FRACTIONS),
        "adaptive_gpa": best((0,), FRACTIONS),
        "adaptive_concat": best(("concat",), FRACTIONS),
    }, [dict(method=m, fraction=w, validation_auroc=values) for (m, w), values in settings.items()]


def summarize(block, rows, seed):
    comparisons = {
        "extended": ("fixed10", "gpa"),
        "adaptive_task": ("decoder", "fixed_blend", "adaptive_gpa", "adaptive_concat"),
    }
    stats, centers, stored = {}, {}, {}
    for i, (site, ids, y, pred, rank) in enumerate(rows):
        counts = np.vstack(
            [
                np.ones(len(y), dtype=int),
                bootstrap_counts(y, np.repeat(site, len(y)), 5000, seed + 100 * i),
            ]
        )
        values = {}
        for name, scores in pred.items():
            auc, ap = weighted_rank_metrics(y, scores, counts)
            assert np.isclose(auc[0], roc_auc_score(y, scores))
            values[name] = dict(auroc=auc, ap=ap)
            if name in rank:
                for k in (1, 5):
                    values[name][f"top{k}"] = counts @ (rank[name] <= k).astype(float) / len(y)
        stats[site] = values
        centers[site] = dict(
            n=len(y),
            positive=int(y.sum()),
            auroc={name: float(metrics["auroc"][0]) for name, metrics in values.items()},
        )
        stored[site + "_ids"] = ids
        stored[site + "_y"] = y
        stored.update({site + "_" + k: v for k, v in pred.items()})
        stored.update({site + "_" + k + "_rank": v for k, v in rank.items()})
    macro = {
        name: {k: np.mean([s[name][k] for s in stats.values()], axis=0) for k in v}
        for name, v in values.items()
    }
    delta = {
        f"{a}_minus_{b}": {k: ci(v - macro[b][k]) for k, v in macro[a].items() if k in macro[b]}
        for a, baselines in comparisons.items()
        for b in baselines
    }
    np.savez_compressed(OUT / f"{block}.npz", **stored)
    return dict(
        centers=centers,
        delta=delta,
        macro={name: {k: ci(v) for k, v in v.items()} for name, v in macro.items()},
    )


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    cache = {}
    base, extra = (load_panel(e, cache) for e in (False, True))
    assert base[0][:180] == extra[0][:180]
    assert len(set(base[1]) | set(extra[1])) == 710
    prior_hashes = json.loads((PRIOR / "inputs.json").read_text())
    assert all(v[2] == prior_hashes[k]["pairs"] for k, v in cache.items())
    dev = np.stack([cache[k][0] for k in base[0][:180]])
    native_dev = np.array([cache[k][1] for k in base[0][:180]])
    y, sites = base[2][:180], base[3][:180]
    panels = {}
    for block, data in (("base", base), ("extra", extra)):
        cases, ids, labels, centers = data
        cases = cases[180:]
        panels[block] = (
            ids[180:],
            labels[180:],
            centers[180:],
            np.stack([cache[k][0].mean(0, dtype=float) for k in cases]),
            np.array([cache[k][1] for k in cases]),
        )
    choices, table = {}, {}
    for site in np.unique(sites):
        source = sites != site
        choices[site], table[site] = tune(dev[source], y[source], sites[source], native_dev[source])
        print(site, choices[site], flush=True)
    (OUT / "selection.json").write_text(
        json.dumps(dict(choices=choices, validation=table), indent=2)
    )
    predictions = {block: [] for block in panels}
    diagnostics = {}
    for site, selected in choices.items():
        source = sites != site
        methods = [0, 10, *(m for m, w in selected.values() if w > 0)]
        test = np.concatenate(
            [means[centers == site] for _, _, centers, means, _ in panels.values()]
        )
        scores, rotations, diagnostics[site], t, a = model_scores(
            dev[source], test, y[source], methods
        )
        offset = 0
        for block, (ids, labels, centers, _, native) in panels.items():
            test_mask = centers == site
            end = offset + int(test_mask.sum())
            view = {k: v[offset:end] for k, v in scores.items()}
            native = native[test_mask]
            ext = selected["extended"][0]
            preds = dict(
                gpa=view[0],
                fixed10=view[10],
                extended=view[ext],
                decoder=native,
                fixed_blend=blend(view[10], native, 0.25),
            )
            for key, (method, w) in selected.items():
                if key != "extended":
                    preds[key] = blend(view[method], native, w) if w else native
            ranks = {
                name: retrieval(t[offset:end], a[offset:end] @ rotations[method])
                for name, method in (("extended", ext), ("fixed10", 10), ("gpa", 0))
            }
            with np.load(PRIOR / f"{block}.npz") as prior:
                np.testing.assert_array_equal(ids[test_mask], prior[site + "_ids"])
                np.testing.assert_allclose(preds["fixed10"], prior[site + "_task"], atol=1e-8)
            predictions[block].append((site, ids[test_mask], labels[test_mask], preds, ranks))
            offset = end
    result = dict(
        protocol_sha256=hashlib.sha256(PROTOCOL.read_bytes()).hexdigest(),
        choices=choices,
        optimization=diagnostics,
    )
    for i, (block, rows) in enumerate(predictions.items()):
        result[block] = summarize(block, rows, 140501 + i)
    (OUT / "report.json").write_text(json.dumps(result, indent=2, allow_nan=False) + chr(10))


if __name__ == "__main__":
    torch.set_num_threads(1)
    with threadpool_limits(2):
        main()
