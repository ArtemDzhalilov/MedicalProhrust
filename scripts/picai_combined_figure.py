"""Plot equal-workload results from aggregate reports."""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from scripts.picai_combined_fetch import OUT


def main():
    report = json.loads((OUT / "report.json").read_text())
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.7), sharey=True)
    titles = {"score": "Близость к порогу", "adc": "Балл ADC", "primary": "Новая очередь"}
    fig.subplots_adjust(left=0.085, right=0.97, bottom=0.22, top=0.75, wspace=0.22)
    ink = "#183852"
    fig.text(
        0.028,
        0.90,
        "PI-CAI  /  Пересмотр и локализация пропущенных опухолей",
        fontsize=16,
        color=ink,
        weight="bold",
    )
    for ax, (panel, label) in zip(
        axes, [("base", "Прежняя группа"), ("extra", "Дополнительная группа")], strict=True
    ):
        group = report[panel]
        row = group["queues"]["10"]
        ax.set_title(
            f"{label} · {group['n']} обследований\n{row['review']} мест из {group['negative']} отрицательных",
            loc="left",
            fontsize=11,
            color=ink,
            pad=12,
        )
        for i, k in enumerate(titles):
            v = row["methods"][k]
            bars = ax.bar(
                [i - 0.19, i + 0.19],
                [v["case"]["count"], v["gpa"]["count"]],
                0.34,
                color=["#204E72", "#008178"],
            )
            ax.bar_label(bars, padding=2, fontsize=9)
        ax.set_xticks(range(len(titles)), titles.values(), fontsize=9)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#e2eaf0")
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0)
    axes[0].set_ylabel("Число пациентов")
    fig.legend(
        axes[0].containers[0],
        ["Пропущенный рак в очереди", "Первая точка GPA у очага"],
        loc="lower center",
        ncol=2,
        frameon=False,
        bbox_to_anchor=(0.5, 0.04),
    )
    for ext in ["pdf", "png"]:
        fig.savefig(OUT / f"combined.{ext}", dpi=165)


if __name__ == "__main__":
    main()
