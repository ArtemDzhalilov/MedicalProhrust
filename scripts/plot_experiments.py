"""Standalone scientific figures from actual locked experiment reports."""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "outputs/experiments/results"


def read(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def main():
    figures = RESULTS / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    rows = [
        r for r in read(RESULTS / "summary_metrics.csv") if not r["method"].endswith("_calibrated")
    ]
    rows.sort(key=lambda r: float(r["mean_missing_auroc"]))
    plt.rcParams.update({"font.size": 10, "figure.dpi": 150, "savefig.bbox": "tight"})
    fig, ax = plt.subplots(figsize=(8, max(4, 0.31 * len(rows))))
    means = np.array([float(r["mean_missing_auroc"]) for r in rows])
    lo = np.array([float(r["mean_missing_auroc_ci_low"]) for r in rows])
    hi = np.array([float(r["mean_missing_auroc_ci_high"]) for r in rows])
    ax.errorbar(
        means,
        np.arange(len(rows)),
        xerr=np.maximum(np.stack([means - lo, hi - means]), 0),
        fmt="o",
        capsize=3,
        color="#244b74",
    )
    ax.set_yticks(np.arange(len(rows)), [r["method"] for r in rows])
    ax.axvline(0.5, color="gray", linestyle=":", linewidth=1)
    ax.set_xlabel("Mean-Missing AUROC (six incomplete input sets)")
    ax.set_title("Locked PI-CAI test: patient-stratified 95% bootstrap CI")
    ax.grid(axis="x", alpha=0.2)
    fig.savefig(figures / "mean_missing_auroc.png")
    fig.savefig(figures / "mean_missing_auroc.pdf")
    plt.close(fig)
    names = ("t2w", "hbv", "adc", "t2w+hbv", "t2w+adc", "hbv+adc", "t2w+hbv+adc")
    details = read(RESULTS / "subset_metrics.csv")
    matrix = np.array(
        [
            [
                np.mean(
                    [
                        float(r["auroc"])
                        for r in details
                        if r["method"] == row["method"] and r["available_set"] == name
                    ]
                )
                for name in names
            ]
            for row in rows
        ]
    )
    fig, ax = plt.subplots(figsize=(10, max(4, 0.35 * len(rows))))
    im = ax.imshow(
        matrix, vmin=0.5, vmax=max(0.8, float(matrix.max())), cmap="YlGnBu", aspect="auto"
    )
    ax.set_yticks(np.arange(len(rows)), [r["method"] for r in rows])
    ax.set_xticks(np.arange(7), names, rotation=30, ha="right")
    for i in range(len(rows)):
        for j in range(7):
            ax.text(
                j,
                i,
                f"{matrix[i, j]:.3f}",
                ha="center",
                va="center",
                fontsize=8,
                color="black" if matrix[i, j] < 0.75 else "white",
            )
    fig.colorbar(im, ax=ax, label="AUROC (mean metric across individual seeds)")
    ax.set_title("Seven available-sequence sets; same 296 patients")
    fig.savefig(figures / "subset_auroc.png")
    fig.savefig(figures / "subset_auroc.pdf")
    plt.close(fig)
    transfer = read(RESULTS / "transfer_metrics.csv")
    methods = ["RAW", "procrustes", "ridge", "cca", "GCCA", "GPA", "GCPA"]
    pairs = [(a, b) for a in range(3) for b in range(3) if a != b]
    values = np.array(
        [
            [
                np.mean(
                    [
                        float(r["auroc"])
                        for r in transfer
                        if r["method"] == m and int(r["source"]) == a and int(r["target"]) == b
                    ]
                )
                for a, b in pairs
            ]
            for m in methods
        ]
    )
    fig, ax = plt.subplots(figsize=(9, 4.3))
    im = ax.imshow(
        values, vmin=0.5, vmax=max(0.8, float(values.max())), cmap="YlGnBu", aspect="auto"
    )
    sequence = ["T2W", "HBV", "ADC"]
    ax.set_xticks(
        range(6), [f"{sequence[a]} → {sequence[b]}" for a, b in pairs], rotation=25, ha="right"
    )
    ax.set_yticks(range(len(methods)), methods)
    for i in range(len(methods)):
        for j in range(6):
            ax.text(j, i, f"{values[i, j]:.3f}", ha="center", va="center", fontsize=9)
    fig.colorbar(im, ax=ax, label="Target test AUROC")
    ax.set_title("Frozen source-head transfer; source-only validation selection")
    fig.savefig(figures / "transfer_auroc.png")
    fig.savefig(figures / "transfer_auroc.pdf")
    plt.close(fig)
    print(figures)


if __name__ == "__main__":
    main()
