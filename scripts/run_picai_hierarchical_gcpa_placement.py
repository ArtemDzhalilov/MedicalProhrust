"""Compare GCPA placement in the two-stage MRI alignment."""

import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from medicalprohrust.experiments.metrics import bootstrap_counts, weighted_rank_metrics
from scripts.article_analysis import base, ci
from scripts.run_picai_gcpa_hierarchy import OPTIONS, SEEDS
from scripts.run_picai_gpa_four_variants import aligned, project
from scripts.run_picai_hierarchical_gcpa import OUT as PREVIOUS
from scripts.run_picai_hierarchical_gcpa import correct_views
from scripts.run_picai_task_aware_gpa import probability

OUT = Path("outputs/picai_hierarchical_gcpa_placement")
PROTOCOL = Path("docs/picai_hierarchical_gcpa_placement_protocol.md")


def correct_preserving_norms(views, source, seed):
    unit, diagnostics = correct_views(views, source, seed, OPTIONS["gcpa_cohort"])
    lengths = np.linalg.norm(views, axis=-1, keepdims=True)
    corrected = unit * lengths
    np.testing.assert_allclose(np.linalg.norm(corrected, axis=-1), lengths[..., 0], rtol=2e-6)
    return corrected, diagnostics


def predict_center(z, y, source, test):
    diffusion = aligned(z[:, 1:], source, (1, 1))

    def second_stage(views):
        return aligned(np.stack([z[:, 0], views.mean(1)], axis=1), source, (1, 1))

    def predict(branches):
        values = branches.mean(1)
        return probability(values[source], y[source], values[test])

    final = second_stage(diffusion)
    scores = {"hierarchy": [predict(final)], "first": [], "second": [], "both": []}
    diagnostics = []
    for seed in SEEDS:
        corrected_diffusion, first = correct_preserving_norms(diffusion, source, seed)
        first_only = second_stage(corrected_diffusion)
        second_only, second = correct_preserving_norms(final, source, seed)
        both, last = correct_preserving_norms(first_only, source, seed)
        for name, views in (("first", first_only), ("second", second_only), ("both", both)):
            scores[name].append(predict(views))
        diagnostics.append(dict(seed=seed, first=first, second=second, last_after_first=last))
    return scores, diagnostics


def main():
    rows, x, y, sites = base()
    ids = np.array([r["patient"] for r in rows])
    dev = np.array([r["split"] == "train" for r in rows])
    assert len(set(ids)) == 475 and dev.sum() == 180 and y[~dev].sum() == 90
    stats, centers, saved = {}, {}, {}
    with np.load(PREVIOUS / "predictions.npz") as reference:
        for index, site in enumerate(np.unique(sites)):
            source = dev & (sites != site)
            test = ~dev & (sites == site)
            scores, diagnostics = predict_center(project(x, source), y, source, test)
            np.testing.assert_array_equal(ids[test], reference[site + "_ids"])
            np.testing.assert_array_equal(y[test], reference[site + "_y"])
            for name, key in (("hierarchy", "hierarchy"), ("second", "gcpa_cohort_rescale")):
                np.testing.assert_allclose(scores[name], reference[f"{site}_{key}"], atol=1e-10)
            counts = np.vstack(
                [
                    np.ones(test.sum(), dtype=int),
                    bootstrap_counts(y[test], sites[test], 5000, 198427 + index),
                ]
            )
            stats[site] = {}
            center_auc = {}
            for name, values in scores.items():
                auc, ap = np.mean(
                    [weighted_rank_metrics(y[test], p, counts) for p in values], axis=0
                )
                assert np.isclose(auc[0], np.mean([roc_auc_score(y[test], p) for p in values]))
                stats[site][name] = dict(auroc=auc, ap=ap)
                center_auc[name] = float(auc[0])
                saved[f"{site}_{name}"] = np.stack(values)
            saved[site + "_ids"], saved[site + "_y"] = ids[test], y[test]
            centers[site] = dict(n=int(test.sum()), auroc=center_auc, diagnostics=diagnostics)
    macro = {
        name: {
            metric: np.mean([s[name][metric] for s in stats.values()], axis=0)
            for metric in ("auroc", "ap")
        }
        for name in scores
    }
    contrasts = [(name, "hierarchy") for name in ("first", "second", "both")]
    contrasts.append(("both", "first"))
    result = dict(
        protocol_sha256=hashlib.sha256(PROTOCOL.read_bytes()).hexdigest(),
        seeds=SEEDS,
        centers=centers,
        macro={k: {m: ci(v) for m, v in metrics.items()} for k, metrics in macro.items()},
        delta={
            f"{a}_minus_{b}": {m: ci(macro[a][m] - macro[b][m]) for m in ("auroc", "ap")}
            for a, b in contrasts
        },
    )
    OUT.mkdir(exist_ok=True, parents=True)
    (OUT / "report.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    np.savez_compressed(OUT / "predictions.npz", **saved)


if __name__ == "__main__":
    torch.set_num_threads(1)
    with threadpool_limits(2):
        main()
