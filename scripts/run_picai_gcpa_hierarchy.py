"""Diagnostic comparison of GCPA and hierarchical GPA on held-out centers."""

import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from medicalprohrust.experiments.alignment import Alignment
from medicalprohrust.experiments.metrics import bootstrap_counts, weighted_rank_metrics
from scripts.article_analysis import base, ci
from scripts.run_picai_task_aware_gpa import probability

OUT = Path("outputs/picai_gcpa_hierarchy")
PROTOCOL = Path("docs/picai_gcpa_hierarchy_protocol.md")
REFERENCE = Path("outputs/picai_gpa_four_variants/predictions.npz")
SEEDS = (13, 37, 73)
OPTIONS = {
    "gcpa_cohort": {},
    "gcpa_author_schedule": dict(
        gcpa_sampling="author", gcpa_epochs=50, gcpa_steps_per_epoch=200, gcpa_batch_size=4096
    ),
}


def evaluate(x, y, site, dev, ids):
    metric, stored, details = {}, {}, {}
    with np.load(REFERENCE) as ref:
        for index, center in enumerate(np.unique(site)):
            source = dev & (site != center)
            test = ~dev & (site == center)
            np.testing.assert_array_equal(ids[test], ref[center + "_ids"])
            np.testing.assert_array_equal(y[test], ref[center + "_y"])
            data = x[source | test]
            train = source[source | test]
            gpa = Alignment("GPA", pca_dim=16).fit(x[source]).transform(data)
            norms = np.linalg.norm(gpa, axis=2, keepdims=True)
            normalized = (gpa / norms).mean(1)
            scores = {
                "hierarchy": [ref[center + "_hierarchy"]],
                "gpa": [ref[center + "_gpa"]],
                "ensemble": [ref[center + "_ensemble"]],
                "gpa_unit": [probability(normalized[train], y[source], normalized[~train])],
            }
            diagnostics = {}
            for name, options in OPTIONS.items():
                scores[name], scores[name + "_rescale"], diagnostics[name] = [], [], []
                for seed in SEEDS:
                    model = Alignment("GCPA", pca_dim=16, seed=seed, **options).fit(x[source])
                    unit = model.transform(data)
                    rotated = np.einsum("nmd,mdk->nmk", model._preprocess(data), model.rotations_)
                    lengths = np.linalg.norm(rotated, axis=2, keepdims=True)
                    for key, features in ((name, unit), (name + "_rescale", unit * lengths)):
                        vectors = features.mean(1)
                        scores[key].append(probability(vectors[train], y[source], vectors[~train]))
                    diagnostics[name].append(model.diagnostics)
                print(center, name, flush=True)
            b = bootstrap_counts(y[test], site[test], 5000, 198427 + index)
            counts = np.vstack([np.ones(test.sum(), dtype=int), b])
            metric[center] = {
                key: np.mean([weighted_rank_metrics(y[test], p, counts) for p in forecasts], axis=0)
                for key, forecasts in scores.items()
            }
            details[center] = dict(
                n=int(test.sum()),
                positive=int(y[test].sum()),
                diagnostics=diagnostics,
                auroc={k: float(v[0, 0]) for k, v in metric[center].items()},
            )
            stored.update({f"{center}_{name}": np.stack(p) for name, p in scores.items()})
            stored[center + "_y"], stored[center + "_ids"] = y[test], ids[test]
    macro = {name: np.mean([v[name] for v in metric.values()], axis=0) for name in scores}
    result = dict(
        protocol_sha256=hashlib.sha256(PROTOCOL.read_bytes()).hexdigest(),
        seeds=SEEDS,
        centers=details,
        macro={k: dict(auroc=ci(v[0]), ap=ci(v[1])) for k, v in macro.items()},
        delta={
            key: {
                control: ci(v[0] - macro[control][0])
                for control in ("hierarchy", "gpa_unit", "gpa")
            }
            for key, v in macro.items()
            if key.startswith("gcpa")
        },
    )
    OUT.mkdir(exist_ok=True, parents=True)
    (OUT / "report.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    np.savez_compressed(OUT / "predictions.npz", **stored)


if __name__ == "__main__":
    torch.set_num_threads(1)
    with threadpool_limits(2):
        rows, x, y, site = base()
        dev = np.array([r["split"] == "train" for r in rows])
        ids = np.array([r["patient"] for r in rows])
        assert dev.sum() == 180 and (~dev).sum() == 295 and len(set(ids)) == 475
        evaluate(x, y, site, dev, ids)
