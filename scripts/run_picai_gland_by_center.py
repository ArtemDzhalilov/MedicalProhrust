"""Fixed regional pooling ablation with no training on held-out PI-CAI centers."""

import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits

from scripts.article_analysis import ROOT, SEED, Alignment, base, ci, logistic, ranks
from scripts.run_picai_transfer_round2 import apply, project, rotations

OUT = Path("outputs/picai_gland_by_center/report.json")


def pairs_weighted_auc(values, weights):
    """Pool only within-center comparisons; first axis identifies centers."""
    return np.average(values, axis=0, weights=weights)


def predict(train, query, y):
    t, q = project(train, query)
    r = rotations(t, [1, 1, 1])
    align = Alignment("RAW").fit(train)
    r_t, r_q = align.transform(train).astype(float), align.transform(query).astype(float)
    ridge = Ridge(alpha=1).fit(t[:, 1], t[:, 0])
    return {
        "RAW": logistic(0.01).fit(r_t[:, 0], y).decision_function(r_q[:, 1]),
        "PCA16": logistic(0.01).fit(t[:, 0], y).decision_function(q[:, 1]),
        "GPA": logistic(0.01).fit(apply(t, r)[:, 0], y).decision_function(apply(q, r)[:, 1]),
        "Ridge": logistic(0.01).fit(t[:, 0], y).decision_function(ridge.predict(q[:, 1])),
        "direct_ADC16": logistic(0.01).fit(t[:, 1], y).decision_function(q[:, 1]),
    }


def summarize(vals):
    methods = list(vals)
    return {
        "methods_auroc": {k: ci(v) for k, v in vals.items()},
        "gland_minus_clean": {
            k.removeprefix("gland_"): ci(vals[k] - vals[k.replace("gland_", "clean_", 1)])
            for k in methods
            if k.startswith("gland_")
        },
        "gland_GPA_minus_gland_RAW": ci(vals["gland_GPA"] - vals["gland_RAW"]),
        "interaction_vs": {
            k: ci(vals["gland_GPA"] - vals["clean_GPA"] - vals[f"gland_{k}"] + vals[f"clean_{k}"])
            for k in ("PCA16", "Ridge")
        },
    }


def load_views():
    rows, x, y, sites = base()
    assert all(row["split"] == "train" for row in rows[:180])
    assert all(row["split"] == "test" for row in rows[180:])
    train = np.arange(len(y)) < 180
    views = {"clean": x.copy(), "gland": x.copy()}
    for i, row in enumerate(rows):
        with np.load(ROOT / "features" / (row["case"] + ".npz")) as f:
            views["clean"][i, 1] = f["clean"].mean(0)
            views["gland"][i, 1] = f["gland"]
    return views, y, sites, train


def main():
    views, y, sites, train = load_views()
    weights, store, centers = [], [], {}
    for idx, site in enumerate(np.unique(sites)):
        tr, te = train & (sites != site), ~train & (sites == site)
        labels = y[te]
        # Offset RNG seeds across site strata to resample them independently.
        from medicalprohrust.experiments.metrics import bootstrap_counts

        b = np.vstack(
            [np.ones(len(labels), int), bootstrap_counts(labels, sites[te], 5000, SEED + idx)]
        )
        vals = {}
        for k, v in views.items():
            for method, p in predict(v[tr], v[te], y[tr]).items():
                vals[f"{k}_{method}"] = ranks(labels, p, b)
        w = int(labels.sum() * (len(labels) - labels.sum()))
        centers[str(site)] = {
            "n_train": int(tr.sum()),
            "n_test": len(labels),
            "pairs": w,
            **summarize(vals),
        }
        store.append(vals)
        weights.append(w)
    pooled = {k: pairs_weighted_auc([v[k] for v in store], weights) for k in store[0]}
    report = {
        "dataset": "PI-CAI",
        "status": "retrospective_exploratory",
        "seed": SEED,
        "protocol_sha256": hashlib.sha256(
            Path("docs/picai_gland_center_protocol.md").read_bytes()
        ).hexdigest(),
        "centers": centers,
        "within_center_weighted": summarize(pooled),
    }
    OUT.parent.mkdir(exist_ok=True, parents=True)
    OUT.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(OUT)


if __name__ == "__main__":
    with threadpool_limits(1):
        main()
