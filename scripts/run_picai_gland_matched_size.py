"""Separate center exposure from training-set size in the PI-CAI gland ablation."""

import hashlib
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from medicalprohrust.experiments.metrics import bootstrap_counts
from scripts.article_analysis import SEED, ci, logistic, ranks
from scripts.run_picai_gland_by_center import load_views, pairs_weighted_auc
from scripts.run_picai_transfer_round2 import apply, project, rotations

OUT = Path("outputs/picai_gland_matched_size/report.json")


def matched_indices(train, external, y, rng):
    return np.sort(
        np.concatenate(
            [
                rng.choice(
                    np.flatnonzero(train & (y == label)),
                    int((external & (y == label)).sum()),
                    replace=False,
                )
                for label in (0, 1)
            ]
        )
    )


def stats(views, tr, te, y, b):
    result = []
    for v in views.values():
        a, q = project(v[tr], v[te])
        r = rotations(a, [1, 1, 1])
        p = logistic(0.01).fit(apply(a, r)[:, 0], y[tr]).decision_function(apply(q, r)[:, 1])
        result.append(ranks(y[te], p, b))
    return np.stack(result)


def summarize(vals):
    delta = {k: v[1] - v[0] for k, v in vals.items()}
    return {
        "AUROC_clean_gland": {k: [ci(x) for x in v] for k, v in vals.items()},
        "gland_minus_clean": {k: ci(v) for k, v in delta.items()},
        "regional_delta_matched_minus_held": ci(delta["matched"] - delta["held"]),
    }


def main():
    views, y, sites, train = load_views()
    rng = np.random.default_rng(SEED)
    records, metrics, weights = {}, [], []
    for idx, site in enumerate(np.unique(sites)):
        tr, te = train & (sites != site), ~train & (sites == site)
        yt = y[te]
        b = np.vstack([np.ones(len(yt), int), bootstrap_counts(yt, sites[te], 5000, SEED + idx)])
        draws = [matched_indices(train, tr, y, rng) for _ in range(24)]
        vals = {
            "held": stats(views, tr, te, y, b),
            "full": stats(views, train, te, y, b),
            "matched": np.mean([stats(views, p, te, y, b) for p in draws], axis=0),
        }
        weights.append(int(yt.sum() * (len(yt) - yt.sum())))
        metrics.append(vals)
        records[str(site)] = {
            "n_train_matched": int(tr.sum()),
            "n_test": len(yt),
            "local_train_count_median": float(np.median([(sites[p] == site).sum() for p in draws])),
            **summarize(vals),
        }
    out = {k: pairs_weighted_auc([row[k] for row in metrics], weights) for k in metrics[0]}
    report = {
        "dataset": "PI-CAI",
        "status": "retrospective_exploratory",
        "seed": SEED,
        "protocol_sha256": hashlib.sha256(
            Path("docs/picai_gland_matched_size_protocol.md").read_bytes()
        ).hexdigest(),
        "centers": records,
        "within_center_weighted": summarize(out),
    }
    OUT.parent.mkdir(exist_ok=True, parents=True)
    OUT.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(OUT)


if __name__ == "__main__":
    with threadpool_limits(1):
        main()
