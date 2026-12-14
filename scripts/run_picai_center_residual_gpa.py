"""Estimate GPA rotations on within-center residuals, then apply to global coordinates."""

import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from scripts.article_analysis import SEED, Alignment, base, boot, ci, ranks, retrieval, score

OUT = Path("outputs/picai_center_residual_gpa/report.json")
N_TRAIN = 180


def center_residuals(z, centers):
    result = z.copy()
    for center in np.unique(centers):
        mask = centers == center
        result[mask] -= z[mask].mean(axis=0)
    return result


def fit_projections(train, centers, query, *, residual):
    # Fix identical global train-only PCA coordinates for both variants.
    pca = Alignment("RAW", pca_dim=16, seed=SEED).fit(train)
    z = pca._preprocess(train)
    rotations = (
        Alignment("GPA", standardize=False, seed=SEED)
        .fit(center_residuals(z, centers) if residual else z)
        .rotations_
    )
    return (
        np.einsum("nmd,mdr->nmr", pca._preprocess(query), rotations).astype("float32").astype(float)
    )


def panel(train, test, x, y, site):
    query = np.r_[train, test]
    n = len(train)
    yt = y[test]
    b = boot(yt, site[test])
    stats = {}
    report = {"train": n, "test": len(test), "positive_test": int(yt.sum()), "methods": {}}
    for name in ("RAW", "GPA", "ResidualGPA"):
        z = (
            Alignment("RAW", seed=SEED).fit(x[train]).transform(x[query]).astype(float)
            if name == "RAW"
            else fit_projections(x[train], site[train], x[query], residual=name == "ResidualGPA")
        )
        auc = ranks(yt, score(z, y[query], n), b)
        hit = b @ retrieval(z, n) / len(test)
        stats[name] = (auc, hit)
        report["methods"][name] = {"auroc": ci(auc), "top1": ci(hit)}
    report["paired_delta"] = {
        ref: {m: ci(a - t) for m, a, t in zip(("auroc", "top1"), stats["ResidualGPA"], stats[ref])}
        for ref in ("GPA", "RAW")
    }
    return report


def main():
    _, x, y, site = base()
    train, test = np.arange(N_TRAIN), np.arange(N_TRAIN, len(y))
    held = {
        str(center): panel(train[site[train] != center], test[site[test] == center], x, y, site)
        for center in np.unique(site[test])
    }
    report = {
        "dataset": "PI-CAI",
        "status": "retrospective_exploratory",
        "seed": SEED,
        "point_low_high": {"all_centers": panel(train, test, x, y, site), "held_out_center": held},
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(OUT)


if __name__ == "__main__":
    with threadpool_limits(1):
        main()
