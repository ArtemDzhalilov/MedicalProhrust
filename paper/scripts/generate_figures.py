"""Rebuild the manuscript's vector figures and LaTeX tables from aggregates."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter

root = Path(__file__).resolve().parents[1]
D = root / "data"


def read(key):
    return pd.read_csv(D / (key + ".csv"))


df = read("metrics").set_index(["group", "site", "method", "metric"])
tests = read("tests")
co = read("cohort")
conf = json.loads((D / "settings.json").read_text())["selected"]
sites = ["PCNN", "RUMC", "ZGT"]
ms = ["RAW", "GPA", "GCPA", "Weighted", "Stacking", "Fusion"]
names = ["RAW + LR", "GPA + LR", "GCPA + LR", "Взвешивание", "Стекинг", "GCPA-Fusion"]
dark = "0.08"
labels = dict(zip(ms, names))
labels.update(Norm="Нормировка", CORAL="CORAL")
seq = ["t2w", "hbv", "adc", "t2w+hbv", "t2w+adc", "hbv+adc", "t2w+hbv+adc"]


def f(x, n=3):
    return f"{x:.{n}f}".replace(".", ",").replace("-", "−")


def get(m, k="MM", c="Macro", g="LOCO"):
    return df.loc[g, c, m, k]


def val(*args):
    return get(*args).value


def ci(row, n=3):
    return f"[{f(row.low, n)}; {f(row.high, n)}]"


def full(*args):
    r = get(*args)
    return f(r.value) + " " + ci(r)


plt.rcParams.update(
    {
        "font.size": 9,
        "font.family": "DejaVu Serif",
        "pdf.fonttype": 42,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "text.color": dark,
        "axes.labelcolor": dark,
        "xtick.color": dark,
        "ytick.color": dark,
        "axes.edgecolor": "0.55",
        "axes.linewidth": 0.6,
    }
)


def save(fig, key):
    fig.savefig(root / "figures" / (key + ".pdf"), bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


def board(h):
    fig, ax = plt.subplots(figsize=(6.3, h))
    ax.set(xlim=(0, 100), ylim=(0, 100))
    ax.axis("off")
    return fig, ax


def rule(y, lw=0.5):
    ax.plot([0, 100], [y, y], color=dark, lw=lw)


def txt(x, y, t, bold=False, align="center", size=8.7):
    ax.text(
        x,
        y,
        t,
        ha=align,
        va="center",
        fontsize=size,
        weight="bold" if bold else "normal",
    )


def arrow(x, y, X, Y):
    ax.annotate(
        "", (X, Y), (x, y), arrowprops={"arrowstyle": "->", "color": dark, "lw": 0.75}
    )


fig, ax = board(2.62)
rule(99, 1)
for x, t in [(20, "Обучение и выбор"), (61, "Проверка"), (90, "Пациенты")]:
    txt(x, 91, t, True)
rule(83)
for y, c in zip([75, 60, 45], sites):
    txt(20, y, " + ".join(i for i in sites if i != c))
    arrow(40, y, 50, y)
    txt(61, y, c)
    txt(90, y, str(co.query("group=='LOCO' and site==@c").iloc[0].n))
rule(37)
txt(50, 27, "6 моделей × 7 наборов серий в каждом центре", True)
txt(
    50,
    11,
    "AUROC   →   среднее по 6 неполным наборам   →   среднее по 3 центрам",
    size=8.1,
)
rule(1, 1)
save(fig, "study_design")
fig, ax = board(3.0)
rule(99, 1)
txt(50, 91, "T2W, HBV, ADC    →    ProViCNet    →    384 признака на серию", True)
rule(83)
for i, (y, label, op) in enumerate(
    zip(
        [74, 55, 36, 12],
        ["А   RAW", "Б   GPA", "В   GCPA", "Г   E4"],
        [
            "PCA 16",
            "PCA 16 → GPA",
            "PCA 16 → GPA\n→ коррекция",
            "GPA 128 + проекция\n→ коррекция",
        ],
    )
):
    txt(1, y, label, True, "left")
    txt(36, y, op)
    arrow(51, y, 56, y)
    txt(66, y, "Среднее" if i < 3 else "Внимание")
    arrow(76, y, 81, y)
    txt(91, y, "LR → p" if i < 3 else "MLP → p")
rule(24)
rule(1, 1)
save(fig, "model_architecture")
fig, ax = board(1.48)
rule(99, 1)
rule(76)
rule(1, 1)
for i, m in enumerate(["T2W", "HBV", "ADC"]):
    txt(1, 63 - 24 * i, m, True, "left")
for j, t in enumerate(seq):
    x = 19 + j * 12.45
    txt(
        x,
        87,
        t.upper().replace("T2W", "T").replace("HBV", "H").replace("ADC", "A"),
        True,
    )
    for i, m in enumerate(seq[:3]):
        txt(x, 63 - 24 * i, "+" if m in t else "−", m in t, size=11)
save(fig, "modality_matrix")


def heat(ax, a, cols, rows, lo, hi, counts=False):
    ax.imshow(a, cmap="Greys", vmin=lo, vmax=hi, aspect="auto")
    ax.set_xticks(range(len(cols)), cols)
    ax.set_yticks(range(len(rows)), rows)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    for (i, j), v in np.ndenumerate(a):
        ax.text(
            j,
            i,
            str(int(v)) if counts else f(v),
            ha="center",
            va="center",
            color="white" if v > lo + 0.59 * (hi - lo) else dark,
        )


fig, ax = plt.subplots(figsize=(4.35, 2))
heat(
    ax,
    np.array([[val(m, "MM", c) for c in sites] for m in ms]),
    sites,
    names,
    0.49,
    0.71,
)
save(fig, "performance_heatmap")
fig, axs = plt.subplots(1, 2, figsize=(4.28, 2.1), sharey=True)
for j, ax in enumerate(axs):
    for i, m in enumerate(ms):
        r = get(m, "loss" + str(j + 1))
        ax.errorbar(
            r.value,
            i,
            xerr=[[r.value - r.low], [r.high - r.value]],
            color=dark,
            fmt="o",
            ms=4,
            capsize=2,
            lw=0.9,
        )
    ax.set(
        xlim=(0, 0.073),
        ylim=(5.6, -0.6),
        yticks=range(6),
        yticklabels=names,
        xticks=[0, 0.02, 0.04, 0.06],
    )
    ax.set_title(["Нет одной серии", "Нет двух серий"][j], fontsize=9)
    ax.grid(axis="x", alpha=0.25)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f(x, 2)))
fig.supxlabel("Снижение AUROC относительно полного набора", y=-0.12, fontsize=8.5)
save(fig, "missing_modality_robustness")
fig, axs = plt.subplots(1, 2, figsize=(5.23, 1.98), gridspec_kw={"wspace": 0.52})
cm = pd.read_csv(D / "confusion.csv", index_col=0).values
heat(axs[0], cm, sites, sites, 0, 500, True)
axs[0].set_title(
    "А   Сбал. точность " + f(100 * np.mean(np.diag(cm) / cm.sum(1)), 1) + " %",
    fontsize=9,
)
axs[0].set_xlabel("Прогноз центра")
axs[0].set_ylabel("Истинный центр")
a = read("pca")
ax = axs[1]
for j, c in enumerate(sites):
    b = a[a.site == c]
    ax.scatter(
        b.x,
        b.y,
        s=b.n * 1.65,
        marker=["o", "^", "s"][j],
        facecolors=["black", "none", "0.55"][j],
        edgecolors="black",
        alpha=0.85,
        lw=0.4,
        label=c,
    )
ax.set_xlabel("ГК 1  (" + f(a.v1[0] * 100, 1) + " %)")
ax.set_ylabel("ГК 2  (" + f(a.v2[0] * 100, 1) + " %)")
ax.set_title("Б   Проекция признаков", fontsize=9)
ax.legend(
    ncol=3,
    loc="upper center",
    bbox_to_anchor=(0.42, -0.27),
    fontsize=7.6,
    frameon=False,
    handletextpad=0.1,
    columnspacing=0.5,
    markerscale=1.6,
)
save(fig, "center_shift")


markers = ["o", "s", "^", "D"]
styles = ["-", "--", ":", "-."]


def forest(ax, r, y, j):
    ax.hlines(y, r.low, r.high, color=dark, ls=styles[j], lw=0.95)
    ax.vlines([r.low, r.high], y - 0.055, y + 0.055, color=dark, lw=0.8)
    ax.plot(
        r.delta,
        y,
        marker=markers[j],
        mfc=dark if r.holm < 0.05 else "white",
        mec=dark,
        ms=4.4,
        mew=0.9,
    )


def legend(ax, names):
    handles = [
        Line2D(
            [],
            [],
            color=dark,
            ls=styles[j],
            lw=0.95,
            marker=markers[j],
            mfc="white",
            ms=4.4,
            label=name,
        )
        for j, name in enumerate(names)
    ]
    ax.legend(
        handles=handles,
        ncol=len(names),
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        frameon=False,
        fontsize=8,
        handlelength=1.9,
        handletextpad=0.45,
        columnspacing=1.2,
    )


def setup(ax):
    ax.axvline(0, color=dark, lw=0.8, ls="--")
    ax.grid(axis="x", alpha=0.2)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f(x, 2)))


fig, ax = plt.subplots(figsize=(4.58, 2.05))
for i, c in enumerate(sites + ["Macro"]):
    for j, m in enumerate(["Norm", "CORAL"]):
        r = tests.query("site==@c and left==@m").iloc[0]
        forest(ax, r, i + [-0.14, 0.14][j], j)
ax.set(
    yticks=range(4),
    yticklabels=sites + ["Среднее"],
    ylim=(3.5, -0.5),
    xlim=(-0.055, 0.035),
    xlabel="Разность AUROC относительно модели без адаптации",
)
setup(ax)
legend(ax, ["Нормировка", "CORAL"])
save(fig, "coral_comparison")
fig, ax = plt.subplots(figsize=(4.13, 2.3))
for i, m in enumerate(["RAW", "GPA", "Weighted", "Stacking", "Fusion"]):
    for j, c in enumerate(sites + ["Macro"]):
        r = tests.query("site==@c and right==@m").iloc[0]
        forest(ax, r, i + (j - 1.5) * 0.19, j)
ax.set(
    yticks=range(5),
    yticklabels=[names[i] for i in [0, 1, 3, 4, 5]],
    ylim=(4.55, -0.55),
    xlim=(-0.095, 0.10),
    xticks=[-0.08, -0.04, 0, 0.04, 0.08],
    xlabel="Разность AUROC (GCPA − метод сравнения)",
)
legend(ax, sites + ["Среднее"])
setup(ax)
save(fig, "statistical_comparison")
fig, ax = plt.subplots(figsize=(4.6, 2))
heat(
    ax,
    np.array([[val(m, k) for k in seq] for m in ms]),
    ["T", "H", "A", "T+H", "T+A", "H+A", "Все"],
    names,
    0.48,
    0.72,
)
save(fig, "masks_macro")


def table(key, caption, head, rows):
    def line(row):
        return " & ".join(map(str, row)) + r"\\" + "\n"

    t = (
        r"\begin{table}[!htbp]\caption{"
        + caption
        + r"}\label{t:"
        + key
        + r"}\setlength{\tabcolsep}{3pt}\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}l"
        + "c" * (len(head) - 1)
        + r"@{}}\toprule"
        + "\n"
    )
    t += (
        line(head)
        + r"\midrule"
        + "\n"
        + "".join(line(row) for row in rows)
        + r"\botrule\end{tabular*}\end{table}"
        + "\n"
    )
    (root / "tables" / (key + ".tex")).write_text(t)


table(
    "dataset",
    "Состав выборки по центрам. Возраст дан в годах, календарный год обследования представлен медианой и диапазоном.",
    ["Центр", "Пациенты", "ISUP $\\geq$ 2", "Доля, \\%", "Ср. возраст", "Год МРТ"],
    [
        [
            r.site,
            r.n,
            r.positive,
            f(100 * r.rate, 1),
            f(r.age, 1),
            f"{int(r.median)} ({r.first}–{r.last})",
        ]
        for r in co.iloc[:3].itertuples()
    ],
)
table(
    "main_results",
    "Средние по центрам для неполных наборов и AUROC полного набора. В скобках приведены 95\\%-е доверительные интервалы (ДИ).",
    ["Метод", "MM-AUROC", "MM-AP", "Все серии"],
    [[labels[m], full(m), full(m, "MM_AP"), f(val(m, seq[-1]))] for m in ms],
)
table(
    "center_results",
    "MM-AUROC в каждом отложенном центре с 95\\%-м ДИ. Наименьшая оценка для каждой модели получена в PCNN.",
    ["Метод", *sites],
    [[labels[m], *[full(m, "MM", c) for c in sites]] for m in ms],
)
table(
    "modality_results",
    "Потери AUROC при исключении серий. В последнем столбце указана средняя AUROC трёх одиночных входов.",
    ["Метод", "Нет одной (95\\% ДИ)", "Нет двух (95\\% ДИ)", "Одна серия"],
    [
        [
            labels[m],
            full(m, "loss1"),
            full(m, "loss2"),
            f(val(m, seq[-1]) - val(m, "loss2")),
        ]
        for m in ms
    ],
)
table(
    "coral",
    "MM-AUROC в общей выборке оценки адаптации. В скобках у числа пациентов указано число положительных исходов.",
    ["Центр", "Пациенты", "Без адаптации", "Нормировка", "CORAL"],
    [
        [
            c if c != "Macro" else "Среднее",
            "{} ({})".format(*conf[c]["eval"]) if c != "Macro" else "1176 (331)",
            *[full(m, "MM", c, "UDA") for m in ["GCPA", "Norm", "CORAL"]],
        ]
        for c in sites + ["Macro"]
    ],
)


def contrast(r):
    return (
        ("GCPA − " + labels[r.right].replace(" + LR", ""))
        if r.group == "LOCO"
        else labels[r.left] + " − без адапт."
    )


def testrow(r):
    return [
        contrast(r),
        f(r.delta, 4),
        ci(r, 4),
        f(r.p, 4),
        f(r.holm, 4) + ("$^*$" if r.holm < 0.05 else ""),
    ]


head = ["Контраст", "$\\Delta$", "95\\% ДИ", "$p$", "$p_{\\mathrm{Holm}}$"]
table(
    "statistical_tests",
    "Парные различия средних по центрам MM-AUROC. Последние две строки относятся к отдельной выборке адаптации.",
    head,
    [
        testrow(r)
        for r in tests.query("site=='Macro'").sort_values("group").itertuples()
    ],
)
for c in sites:
    table(
        "tests" + c,
        "Парные контрасты в "
        + c
        + ". Звёздочкой отмечены результаты с поправленным $p<0{,}05$.",
        head,
        [testrow(r) for r in tests.query("site==@c").sort_values("group").itertuples()],
    )
    for g, methods in [("LOCO", ms), ("UDA", ["GCPA", "Norm", "CORAL"])]:
        table(
            g + c,
            "AUROC для всех наборов, "
            + c
            + (" без адаптации." if g == "LOCO" else " в выборке адаптации."),
            ["Модель", "T", "H", "A", "T+H", "T+A", "H+A", "Все"],
            [[labels[m], *[f(val(m, k, c, g)) for k in seq]] for m in methods],
        )
