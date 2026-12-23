"""Fold means with paired patient multiplier inference, conditional on fitted models."""

import json
import sys
from pathlib import Path

import numpy as np

from medicalprohrust.experiments.data import sha256, write_csv, write_json
from medicalprohrust.experiments.metrics import SUBSET_NAMES, holm_adjust, weighted_rank_metrics

ROOT = Path("outputs/picai_label_efficiency")


def estimates(y, p):
    # First row is the point estimate. Remaining rows delete one test patient.
    weights = np.ones((len(y) + 1, len(y)), dtype=np.int8)
    np.fill_diagonal(weights[1:], 0)
    scores = np.stack([weighted_rank_metrics(y, s, weights) for s in p.T], axis=-1)
    return np.concatenate([scores[:, :, :6].mean(2, keepdims=True), scores], axis=2)


def main(stage):
    root = ROOT / stage
    receipt = json.loads((root / "complete.json").read_text())
    for name, h in receipt["sha256"].items():
        if sha256(root / name) != h:
            raise ValueError(name)
    cfg = json.loads((root / "manifest.json").read_text())["config"]
    y = np.load(root / "patients.npz")["y"]
    methods = cfg["methods"]
    budgets = cfg["budgets"]
    n = cfg[stage]
    k = cfg["folds"]
    point = np.zeros((len(budgets), len(methods), 2, 8))
    influence = np.zeros((*point.shape, len(y)))
    seen = []
    rows = []
    for f in range(k):
        for i, b in enumerate(budgets):
            for r in range(n):
                with np.load(root / f"{f}_{b}_{r}.npz") as a:
                    tr, te, labelled, p = a["train"], a["test"], a["labelled"], a["p"]
                np.testing.assert_array_equal(np.sort(np.r_[tr, te]), np.arange(len(y)))
                assert len(set(labelled)) == len(labelled) == b and set(labelled) <= set(tr)
                assert abs(y[labelled].sum() - b * y[tr].mean()) <= 1
                assert p.shape == (len(methods), len(te), 7) and ((p >= 0) & (p <= 1)).all()
                if not i and not r:
                    seen.extend(te)
                    fixed = te
                np.testing.assert_array_equal(te, fixed)
                for j, m in enumerate(methods):
                    score = estimates(y[te], p[j])
                    point[i, j] += score[:, 0] / (n * k)
                    delta = score[:, 0:1] - score[:, 1:]
                    influence[i, j][:, :, te] += delta.transpose(0, 2, 1) / (n * k)
                    rows.append(
                        dict(
                            fold=f,
                            budget=b,
                            repeat=r,
                            method=m,
                            auc=score[0, 0, 0],
                            ap=score[1, 0, 0],
                        )
                    )
        influence[..., fixed] -= influence[..., fixed].mean(axis=-1, keepdims=True)
        influence[..., fixed] *= np.sqrt((len(fixed) - 1) / len(fixed))
        print(f, flush=True)
    np.testing.assert_array_equal(sorted(seen), np.arange(len(y)))
    write_csv(root / "draws.csv", rows)
    rng = np.random.default_rng(cfg["seed"] + 100)
    noise = influence @ rng.standard_normal((len(y), cfg["bootstrap"]))
    lo, hi = np.quantile(noise, [0.025, 0.975], axis=-1) + point
    summary = []
    tests = []
    for i, b in enumerate(budgets):
        for j, m in enumerate(methods):
            for t, metric in enumerate(["AUROC", "AP"]):
                for v, view in enumerate(("mean_missing", *SUBSET_NAMES)):
                    idx = i, j, t, v
                    summary.append(
                        dict(
                            budget=b,
                            method=m,
                            metric=metric,
                            view=view,
                            value=point[idx],
                            low=lo[idx],
                            high=hi[idx],
                        )
                    )
        for j in [0, 1, 3, 4, 5]:
            d = point[i, 2, 0, 0] - point[i, j, 0, 0]
            e = noise[i, 2, 0, 0] - noise[i, j, 0, 0]
            a, z = d + np.quantile(e, [0.025, 0.975])
            tests.append(
                dict(
                    budget=b,
                    contrast="GPA - " + methods[j],
                    delta=d,
                    low=a,
                    high=z,
                    p=(1 + np.sum(abs(e) >= abs(d))) / (len(e) + 1),
                )
            )
    for row, h in zip(tests, holm_adjust([r["p"] for r in tests]), strict=True):
        row["holm"] = h
    write_csv(root / "metrics.csv", summary)
    write_csv(root / "paired.csv", tests)
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for t, ax in enumerate(axes):
        for j, m in enumerate(methods):
            (line,) = ax.plot(
                budgets, point[:, j, t, 0], marker="o", ms=4, label=m, ls="--" if j >= 4 else "-"
            )
            if j == 2:
                ax.fill_between(
                    budgets, lo[:, j, t, 0], hi[:, j, t, 0], color=line.get_color(), alpha=0.12
                )
        ax.set(
            xticks=budgets,
            xlabel="Labelled patients per training fold",
            ylabel=["Mean-Missing AUROC", "Mean-Missing average precision"][t],
        )
        ax.grid(alpha=0.2)
    fig.suptitle(f"PI-CAI  ·  5 folds × {n} draws  |  shading shows GPA 95% CI")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=6)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(root / "curves.png", dpi=180)
    write_json(
        root / "analysis.json",
        {
            str(p): sha256(p)
            for p in [
                Path(__file__),
                *root.glob("*.csv"),
                root / "curves.png",
                root / "complete.json",
            ]
        },
    )


if __name__ == "__main__":
    main(sys.argv[1])
