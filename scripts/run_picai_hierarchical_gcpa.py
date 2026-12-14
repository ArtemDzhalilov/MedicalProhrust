"""Apply the shared GCPA residual to the two final hierarchical GPA branches."""

import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from medicalprohrust.experiments.alignment import Alignment
from medicalprohrust.experiments.metrics import bootstrap_counts, weighted_rank_metrics
from scripts.article_analysis import base, ci
from scripts.run_picai_gcpa_hierarchy import OPTIONS, REFERENCE, SEEDS
from scripts.run_picai_gpa_four_variants import hierarchical_views, project
from scripts.run_picai_task_aware_gpa import probability

OUT = Path("outputs/picai_hierarchical_gcpa")
PROTOCOL = Path("docs/picai_hierarchical_gcpa_protocol.md")


def correct_views(branches, source, seed, options):
    corrector = Alignment("GCPA", seed=seed, **options)
    corrector.diagnostics = {}
    corrector._fit_corrector(branches[source])
    batch = torch.tensor(branches.reshape(-1, branches.shape[-1]), dtype=torch.float32)
    with torch.inference_mode():
        unit = corrector.corrector_(batch).numpy().reshape(branches.shape)
    np.testing.assert_allclose(np.linalg.norm(unit, axis=2), 1, atol=1e-6)
    return unit, corrector.diagnostics


def scores_for_center(branches, y, source, test):
    lengths = np.linalg.norm(branches, axis=-1, keepdims=True)
    assert np.isfinite(lengths).all() and (lengths > 1e-12).all()

    def predict(values):
        features = values.mean(axis=1)
        return probability(features[source], y[source], features[test])

    predictions = {
        "hierarchy": [predict(branches)],
        "hierarchy_unit": [predict(branches / lengths)],
    }
    diagnostics = {}
    for name, options in OPTIONS.items():
        predictions[name], predictions[name + "_rescale"], diagnostics[name] = [], [], []
        for seed in SEEDS:
            unit, record = correct_views(branches, source, seed, options)
            predictions[name].append(predict(unit))
            predictions[name + "_rescale"].append(predict(unit * lengths))
            diagnostics[name].append(record)
    return predictions, diagnostics


def main():
    rows, x, y, sites = base()
    ids = np.array([r["patient"] for r in rows])
    dev = np.array([r["split"] == "train" for r in rows])
    assert len(set(ids)) == 475 and dev.sum() == 180 and y[~dev].sum() == 90
    stats, details, stored = {}, {}, {}
    with np.load(REFERENCE) as reference:
        for i, site in enumerate(np.unique(sites)):
            source = dev & (sites != site)
            test = ~dev & (sites == site)
            branches = hierarchical_views(project(x, source), source)
            predictions, diagnostics = scores_for_center(branches, y, source, test)
            np.testing.assert_array_equal(ids[test], reference[site + "_ids"])
            np.testing.assert_array_equal(y[test], reference[site + "_y"])
            np.testing.assert_allclose(
                predictions["hierarchy"][0], reference[site + "_hierarchy"], atol=1e-10
            )
            counts = np.vstack(
                [
                    np.ones(test.sum(), dtype=int),
                    bootstrap_counts(y[test], sites[test], 5000, 198427 + i),
                ]
            )
            stats[site] = {
                k: np.mean([weighted_rank_metrics(y[test], p, counts) for p in v], axis=0)
                for k, v in predictions.items()
            }
            details[site] = dict(
                n=int(test.sum()), positive=int(y[test].sum()), diagnostics=diagnostics, auroc={}
            )
            for k, v in predictions.items():
                auc = float(stats[site][k][0, 0])
                assert np.isclose(auc, np.mean([roc_auc_score(y[test], p) for p in v]))
                details[site]["auroc"][k] = auc
                stored[site + "_" + k] = np.stack(v)
            stored[site + "_ids"], stored[site + "_y"] = ids[test], y[test]
            print(site, details[site]["auroc"], flush=True)
    macro = {name: np.mean([m[name] for m in stats.values()], axis=0) for name in predictions}
    pairs = [("hierarchy_unit", "hierarchy")]
    for name in OPTIONS:
        pairs.extend(
            [(name, "hierarchy_unit"), (name, "hierarchy"), (name + "_rescale", "hierarchy")]
        )
    result = dict(
        protocol_sha256=hashlib.sha256(PROTOCOL.read_bytes()).hexdigest(),
        seeds=SEEDS,
        centers=details,
        macro={k: dict(auroc=ci(v[0]), ap=ci(v[1])) for k, v in macro.items()},
        delta={
            f"{a}_minus_{b}": dict(
                auroc=ci(macro[a][0] - macro[b][0]), ap=ci(macro[a][1] - macro[b][1])
            )
            for a, b in pairs
        },
    )
    OUT.mkdir(exist_ok=True, parents=True)
    (OUT / "report.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    np.savez_compressed(OUT / "predictions.npz", **stored)


if __name__ == "__main__":
    torch.set_num_threads(1)
    with threadpool_limits(2):
        main()
