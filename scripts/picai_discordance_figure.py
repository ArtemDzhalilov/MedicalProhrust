"""Plot aggregate PI-CAI results without opening any individual predictions."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

OUT = Path("outputs/picai_discordance")


def main():
    report = json.loads((OUT / "clinical.json").read_text())["score_80"]
    qc = json.loads((OUT / "qc.json").read_text())
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "axes.spines.bottom": False,
            "text.color": "#122D46",
            "axes.labelcolor": "#122D46",
            "xtick.color": "#38536A",
            "ytick.color": "#122D46",
            "font.family": "DejaVu Sans",
            "pdf.fonttype": 42,
        }
    )
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(11.6, 4.7), gridspec_kw={"width_ratios": [1, 1.1]})
    fig.subplots_adjust(left=0.065, right=0.969, bottom=0.22, top=0.76, wspace=0.61)
    fig.text(
        0.028, 0.90, "PI-CAI   /   Где помогает рассогласование серий?", fontsize=16, weight="bold"
    )
    ax.set_title("Пропуски среди 78 отрицательных", loc="left", pad=15, weight="bold", fontsize=11)
    for name, color, label in [
        ("near", "#234968", "Близость к порогу"),
        ("geo", "#c54c22", "Расхождение GPA-16"),
        ("hbv", "#008479", "Балл HBV"),
    ]:
        q = report["queues"].values()
        ax.plot(
            [0] + [v["n"] for v in q],
            [0] + [v["methods"][name]["found"] for v in q],
            marker="o",
            ms=4,
            lw=2,
            label=label,
            color=color,
        )
    ax.plot([0, 30], [0, 30 * 15 / 78], ls="--", color="#8a99a7", label="Случайный отбор")
    ax.set(
        xticks=[0, 4, 8, 16, 24, 30],
        yticks=[0, 3, 6, 9, 12, 15],
        ylim=(-0.3, 15.4),
        xlabel="Сколько обследований пересмотрено",
        ylabel="Сколько из 15 пропусков в очереди",
    )
    ax.grid(axis="y", color="#e5edf1")
    ax.legend(
        frameon=False, loc="upper left", fontsize=8, ncol=2, columnspacing=0.8, handlelength=1.6
    )
    bx.set_title("Подмена ADC и пропуски рака", loc="left", pad=15, weight="bold", fontsize=11)
    rows = [
        ("Подмена · GPA-384", "gpa384"),
        ("Подмена · GPA-16", "gpa16"),
        ("Подмена · исходные", "raw"),
        ("Пропуск · GPA-384", "geo384"),
        ("Пропуск · GPA-16", "geo"),
        ("Пропуск · порог", "near"),
    ]
    for j, (label, k) in enumerate(rows):
        val, lo, hi = qc[k]["results"]["site_class_adc"]["auc"] if j < 3 else report["fn"][k]["auc"]
        color = "#008479" if j < 3 else "#234968" if k == "near" else "#c54c22"
        bx.errorbar(
            val, 5 - j, xerr=[[val - lo], [hi - val]], fmt="o", color=color, ms=5, capsize=3
        )
        bx.text(0.996, 5 - j, f"{val:.3f}".replace(".", ","), ha="right", va="center", color=color)
    bx.axvline(0.5, ls="--", color="#8a99a7", lw=1)
    bx.set(
        yticks=list(range(5, -1, -1)),
        yticklabels=[a for a, _ in rows],
        xlim=(0.2, 1),
        ylim=(-0.5, 5.5),
        xticks=[0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9],
        xlabel="AUROC и 95% доверительный интервал",
    )
    bx.xaxis.set_major_formatter(FuncFormatter(lambda x, pos: f"{x:.1f}".replace(".", ",")))
    for a in [ax, bx]:
        a.tick_params(length=0, pad=6, labelsize=9)
    fig.text(
        0.028,
        0.046,
        "Подмены смоделированы внутри одного центра и класса диагноза. Попадание в очередь на пересмотр не гарантирует обнаружения очага.",
        fontsize=9,
        color="#38536A",
    )
    fig.savefig(OUT / "discordance.png", dpi=180)
    fig.savefig(OUT / "discordance.pdf")


if __name__ == "__main__":
    main()
