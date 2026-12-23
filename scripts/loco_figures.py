"""Generate manuscript panels and compact estimates."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from scripts.loco_stats import SUBSET_NAMES, D

plt.rcParams.update(
    {"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42}
)
df = pd.read_csv(D / "metrics.csv").set_index(["group", "site", "method", "metric"])
sites = ["PCNN", "RUMC", "ZGT", "Macro"]
models = ["RAW", "GPA", "GCPA", "Weighted", "Stacking", "Fusion"]
labels = ["Raw + LR", "GPA + LR", "GCPA + LR", "Weighted ensemble", "OOF stacking", "GCPA-Fusion"]
colors = ["#667585", "#4477aa", "#c14c23", "#578461", "#966a9f", "#007979"]


def save(fig, key):
    for ext in ["png", "pdf"]:
        fig.savefig(D / (key + "." + ext), dpi=320, bbox_inches="tight")
    plt.close(fig)


fig, axes = plt.subplots(2, 2, figsize=(10, 6.1), layout="constrained")
for ax, c in zip(axes.flat, sites, strict=True):
    a = np.array([[df.loc["LOCO", c, m, k].value for k in SUBSET_NAMES] for m in models])
    im = ax.imshow(a, cmap="RdBu", vmin=0.25, vmax=0.75, aspect="auto")
    ax.set_xticks(range(7), ["T", "H", "A", "T+H", "T+A", "H+A", "All"])
    ax.set_yticks(range(6), labels)
    ax.set_title(c, loc="left", fontweight="bold")
    for (i, j), v in np.ndenumerate(a):
        ax.text(
            j,
            i,
            f"{v:.3f}",
            ha="center",
            va="center",
            fontsize=9,
            color="white" if abs(v - 0.5) > 0.14 else "#162534",
        )
fig.colorbar(im, ax=axes, label="AUROC", shrink=0.8)
fig.supxlabel("Available sequences      T = T2W      H = HBV      A = ADC", fontsize=10)
save(fig, "heatmap")
for g, ms, ls, cs in [
    ("LOCO", models, labels, colors),
    (
        "UDA",
        ["GCPA", "Norm", "CORAL"],
        ["Zero-shot", "Target normalization", "CORAL"],
        ["#c14c23", "#4477aa", "#007979"],
    ),
]:
    fig, ax = plt.subplots(figsize=(8, 5 if g == "LOCO" else 3.8), layout="constrained")
    for m, label, col, off in zip(ms, ls, cs, np.linspace(-0.31, 0.31, len(ms)), strict=True):
        a, b, d = np.array([df.loc[g, c, m, "MM"].values for c in sites]).T
        ax.errorbar(
            a,
            np.arange(4) + off,
            xerr=[a - b, d - a],
            fmt="o",
            ms=5,
            capsize=2,
            color=col,
            label=label,
        )
    ax.axvline(0.5, ls=":", color="gray")
    ax.axhspan(2.5, 3.5, color="#edf3f7", zorder=-2)
    ax.set_yticks(range(4), sites)
    ax.set_ylim(3.5, -0.5)
    ax.set_xlim(0.43, 0.78)
    ax.set_xlabel("Mean-missing AUROC (95% CI)")
    ax.grid(axis="x", alpha=0.2)
    ax.legend(loc="center left", bbox_to_anchor=(1, 0.5), frameon=False)
    ax.set_title(
        "Held-out centers  ·  n = 1,476"
        if g == "LOCO"
        else "Adaptation with 100 unlabeled patients per center  ·  evaluation n = 1,176",
        loc="left",
        fontsize=11,
    )
    save(fig, g.lower())
    rows = []
    for m, label in zip(ms, ls, strict=True):
        rows.append(
            [
                label,
                *[
                    f"{v:.3f} ({lo:.3f}–{hi:.3f})"
                    for v, lo, hi in [df.loc[g, c, m, "MM"].values for c in sites + ["Worst"]]
                    + [
                        df.loc[g, "Macro", m, k].values
                        for k in ["MM_AP", "t2w+hbv+adc", "loss1", "loss2"]
                    ]
                ],
            ]
        )
    pd.DataFrame(
        rows, columns=["Model", *sites, "Worst", "AP", "Complete", "Loss 1", "Loss 2"]
    ).to_csv(D / (g + "_table.csv"), index=False)
