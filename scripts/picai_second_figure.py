"""Aggregate depiction of the automatic review results on PI-CAI."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

out = Path("outputs/picai_second_read")
report = json.loads((out / "report.json").read_text())
sensitivity = json.loads((out / "sensitivity.json").read_text())
fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.4), gridspec_kw={"width_ratios": [1.04, 1]})
fig.subplots_adjust(left=0.075, right=0.975, bottom=0.22, top=0.75, wspace=0.31)
ink = "#183852"
green = "#00776D"
orange = "#B64C23"
fig.text(
    0.032,
    0.896,
    "PI-CAI    /    Повторная проверка отрицательных заключений",
    size=16,
    color=ink,
    weight="bold",
)
for ax in [a, b]:
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, colors=ink, labelsize=9)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#e4eaef")
a.set_title(
    "Из 78 обследований выбраны шесть", loc="left", size=11, color=ink, weight="bold", pad=12
)
for i, (k, label, color) in enumerate(
    [("score", "Близость к порогу", ink), ("primary", "Новая модель", green)]
):
    row = sensitivity["comparison"][k]
    values = [row[j]["n"] for j in ("found", "high", "localized")]
    bars = a.bar([j - 0.18 + i * 0.36 for j in range(3)], values, 0.32, color=color, label=label)
    a.bar_label(bars, padding=2, color=color)
a.set(
    xticks=[0, 1, 2],
    xticklabels=["Пропуски\nиз 15", "ISUP ≥ 3\nиз 5", "Точка в очаге\nиз 15"],
    yticks=range(6),
    ylim=(0, 5.4),
)
a.legend(loc="upper left", ncol=2, frameon=False, fontsize=8)
b.set_title(
    "Как меняется результат с объёмом очереди",
    loc="left",
    size=11,
    color=ink,
    weight="bold",
    pad=12,
)
for key, color, label in [
    ("score", ink, "Близость к порогу"),
    ("primary", green, "Новая модель"),
    ("global", orange, "Без локальных данных"),
]:
    rows = report["cuts"]["80"]["queues"].values()
    b.plot(
        [0, 4, 6, 8, 16, 24, 30],
        [
            0,
            *[q["methods"][key]["case"] for q in list(rows)[:1]],
            sensitivity["comparison"][key]["found"]["n"],
            *[q["methods"][key]["case"] for q in list(rows)[1:]],
        ],
        color=color,
        lw=2,
        marker="o",
        ms=4,
        label=label,
    )
b.set(
    xlabel="Число обследований в очереди",
    ylabel="Пропуски в очереди из 15",
    xticks=[0, 4, 6, 8, 16, 24, 30],
    yticks=range(0, 16, 3),
    ylim=(-0.25, 15.2),
)
b.legend(loc="upper left", frameon=False, fontsize=8)
fig.text(
    0.032,
    0.035,
    "Для шести мест объём очереди задан фактическим срабатыванием порога. Случаи ISUP ≥ 3 входят в общее число пропусков.",
    size=9,
    color=ink,
)
fig.savefig(out / "review.pdf")
fig.savefig(out / "review.png", dpi=165)
