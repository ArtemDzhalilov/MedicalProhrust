"""Generate one table from verified scores and draw the model diagram."""

from pathlib import Path
import csv
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

root = Path(__file__).resolve().parents[1]
with (root / "data/transfer.csv").open() as src:
    data = {(r["source"], r["target"], r["model"]): r for r in csv.DictReader(src)}
models = ["GCPA", "Weighted", "Stacking", "RAW"]
sites = ["PCNN", "RUMC", "ZGT"]
pairs = [(a, b) for a in sites for b in sites if a != b]


def num(v, sign=False):
    return format(v, "+.3f" if sign else ".3f").replace(".", ",").replace("-", "−")


lines = []
for a, b in pairs:
    rows = [data[a, b, m] for m in models]
    best = max(float(r["external"]) for r in rows)
    cells = []
    for r in rows:
        val = float(r["external"])
        assert abs(float(r["internal"]) - val - float(r["loss"])) < 1e-12
        cells.append(
            (r"\textbf{" + num(val) + "}" if val == best else num(val))
            + " ("
            + num(float(r["loss"]), True)
            + ")"
        )
    lines.append(a + r" $\to$ " + b + " & " + " & ".join(cells) + r"\\")
lines.append(r"\midrule")
for key, label in [
    ("internal", "Свой центр"),
    ("external", "Другой центр"),
    ("loss", "Потеря AUROC"),
]:
    row = []
    best = (min if key == "loss" else max)(float(data["Mean", "Mean", m][key]) for m in models)
    for m in models:
        avg = sum(float(data[a, b, m][key]) for a, b in pairs) / 6
        assert abs(avg - float(data["Mean", "Mean", m][key])) < 1e-12
        row.append(r"\textbf{" + num(avg) + "}" if abs(avg - best) < 1e-12 else num(avg))
    lines.append(label + " & " + " & ".join(row) + r"\\")
(root / "scores.tex").write_text("\n".join(lines) + "\n")
plt.rcParams.update({"font.family": "DejaVu Serif", "font.size": 9, "pdf.fonttype": 42})
fig, ax = plt.subplots(figsize=(6, 5.55))
fig.subplots_adjust(0, 0, 1, 1)
ax.set(xlim=(0, 100), ylim=(0, 100))
ax.axis("off")


def label(x, y, s, bold=False, size=9):
    ax.text(
        x,
        y,
        s,
        ha="center",
        va="center",
        fontsize=size,
        weight="bold" if bold else "normal",
    )


def box(x, y, w, h, t, bold=False):
    ax.add_patch(Rectangle((x - w / 2, y - h / 2), w, h, fill=False, lw=0.7))
    label(x, y, t, bold)


def line(x, y, X, Y):
    ax.plot([x, X], [y, Y], c="black", lw=0.7)


def arrow(x, y, Y):
    ax.annotate(
        "",
        (x, Y),
        (x, y),
        arrowprops=dict(arrowstyle="->", color="black", lw=0.8, shrinkA=0, shrinkB=1),
    )


for x, name in zip([16, 50, 84], ["T2W", "HBV", "ADC"]):
    label(x, 97, name + " · все срезы", True, 9.5)
    arrow(x, 94, 91)
    box(x, 83, 31, 16, "ProViCNet\n26 фрагментов\n↓\n384 признака")
    line(x, 75, x, 73)
line(16, 73, 84, 73)
for x, t in [(24, "Объединение признаков"), (76, "Объединение прогнозов")]:
    arrow(x, 73, 68)
    label(x, 65, t, True, 9.3)
box(24, 54, 46, 12, "Для каждой серии\n16 главных компонент")
box(76, 54, 46, 12, "Для каждой серии\nлогистическая регрессия")
for x in [24, 76]:
    line(x, 48, x, 43)
    line(x - 12, 43, x + 12, 43)
    for X in (x - 12, x + 12):
        arrow(X, 43, 38)
box(12, 31, 22, 14, "GCPA, затем\nсреднее")
box(36, 31, 22, 14, "Среднее\nбез GCPA")
box(64, 31, 22, 14, "Взвешенное\nсреднее")
box(88, 31, 22, 14, "Стекинг\n(вторая LR)")
for x in [12, 36, 64, 88]:
    arrow(x, 24, 18)
    if x < 50:
        box(x, 11, 22, 14, "Прогноз LR\n" + ("GCPA" if x == 12 else "RAW"), True)
    else:
        box(x, 11, 22, 14, "Прогноз\n" + ("ансамбля" if x == 64 else "стекинга"), True)
fig.savefig(root / "models.pdf", bbox_inches="tight", pad_inches=0.02)
