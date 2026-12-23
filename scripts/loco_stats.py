"""Paired patient bootstrap with tie-aware AUROC and average precision."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from medicalprohrust.experiments.metrics import SUBSET_NAMES

D = Path("outputs/loco_gcpa")
B = 5000
SEED = 9231


def metrics(y, p, w):
    idx = np.argsort(-p)
    ends = np.r_[np.flatnonzero(np.diff(p[idx])), len(p) - 1]
    a = w[:, idx]
    tp = np.cumsum(a * y[idx], 1, dtype=float)[:, ends]
    total = np.cumsum(a, 1, dtype=float)[:, ends]
    fp = total - tp
    inc = np.diff(tp, prepend=0, axis=1)
    auc = 1 - (inc * (fp + np.diff(fp, prepend=0, axis=1) * (-0.5))).sum(1) / tp[:, -1] / fp[:, -1]
    ap = (inc * tp / np.maximum(total, 1)).sum(1) / tp[:, -1]
    np.testing.assert_allclose(
        [auc[0], ap[0]], [roc_auc_score(y, p), average_precision_score(y, p)]
    )
    return auc, ap


def estimate(x):
    return [x[0], *np.quantile(x[1:], [0.025, 0.975])]


def main():
    z = np.load(D / "pred.npz")
    audit = np.load(D / "audit.npz")
    sites = np.unique(z["site"])
    rng = np.random.default_rng(SEED)
    rows = []
    tests = []
    losses = []
    cohort = []
    for group, methods in [
        ("LOCO", ["RAW", "GPA", "GCPA", "Weighted", "Stacking", "Fusion"]),
        ("UDA", ["GCPA", "Norm", "CORAL"]),
    ]:
        data = {}
        for i, c in enumerate(sites):
            use = z["site"] == c
            if group == "UDA":
                use &= ~z["pool"]
            y = z["y"][use]
            year = audit["year"][use].astype(int)
            cohort.append(
                [
                    group,
                    c,
                    len(y),
                    sum(y),
                    y.mean(),
                    audit["age"][use].astype(int).mean(),
                    year.min(),
                    np.median(year),
                    year.max(),
                    *audit["norm"][use].mean(0),
                    *audit["norm"][use].std(0),
                ]
            )
            w = np.ones((B + 1, len(y)), dtype=np.int16)
            for label in [0, 1]:
                n = sum(y == label)
                w[1:, y == label] = rng.multinomial(n, np.ones(n) / n, B)
            for m in methods:
                a, p = np.array([metrics(y, t, w) for t in z[m][use].T]).transpose(1, 0, 2)
                data[c, m] = np.vstack(
                    [
                        a,
                        a[:6].mean(0),
                        p[:6].mean(0),
                        a[6] - a[3:6].mean(0),
                        a[6] - a[:3].mean(0),
                        p,
                    ]
                )
        for m in methods:
            arr = np.array([data[c, m] for c in sites])
            data["Macro", m] = arr.mean(0)
            rows.append([group, "Worst", m, "MM", *estimate(arr[:, 7].min(0))])
        for c in [*sites, "Macro"]:
            for m in methods:
                for k, v in zip(
                    [
                        *SUBSET_NAMES,
                        "MM",
                        "MM_AP",
                        "loss1",
                        "loss2",
                        *["AP_" + n for n in SUBSET_NAMES],
                    ],
                    data[c, m],
                    strict=True,
                ):
                    rows.append([group, c, m, k, *estimate(v)])
            for m in methods:
                if m == "GCPA":
                    continue
                left, r = ("GCPA", m) if group == "LOCO" else (m, "GCPA")
                for j in [9, 10]:
                    losses.append(
                        [group, c, left, r, j - 8, *estimate(data[c, left][j] - data[c, r][j])]
                    )
                d = data[c, left][7] - data[c, r][7]
                p = (1 + sum(abs(d[1:] - d[0]) >= abs(d[0]))) / (B + 1)
                tests.append([group, c, left, r, *estimate(d), p])
    pd.DataFrame(losses, columns="group site left right missing delta low high".split()).to_csv(
        D / "loss_contrasts.csv", index=False
    )
    df = pd.DataFrame(tests, columns="group site left right delta low high p".split()).sort_values(
        "p"
    )
    df["holm"] = (df.p * np.arange(len(df), 0, -1)).cummax().clip(upper=1)
    df.to_csv(D / "tests.csv", index=False)
    df = pd.DataFrame(rows, columns="group site method metric value low high".split())
    df.to_csv(D / "metrics.csv", index=False)
    df.pivot(index=["group", "method"], columns=["metric", "site"], values="value")["MM"].to_csv(
        D / "summary.csv"
    )
    pd.DataFrame(
        cohort, columns="group site n positive rate age first median last T H A sdT sdH sdA".split()
    ).to_csv(D / "cohort.csv", index=False)


if __name__ == "__main__":
    main()
