"""Generate compact tables from a verified local run."""

import argparse

import numpy as np

from medicalprohrust.experiments.data import read_csv
from medicalprohrust.experiments.metrics import SUBSET_NAMES
from scripts.run_gcpa_fusion import ROOT


def summarize(path):
    metrics = read_csv(path / "metrics.csv")
    rows = {(r["model"], r["subset"]): r for r in metrics}
    names = sorted(
        {r["model"] for r in metrics}, key=lambda m: -float(rows[m, "Mean-Missing"]["auc"])
    )
    lines = [
        "# PI-CAI · результаты по 885 пациентам",
        "",
        "Среднее пяти внешних фолдов. AP — площадь под ступенчатой precision-recall кривой. В скобках 95% интервалы по 5000 выборкам пациентов. Все подмножества и их интервалы доступны в [metrics.csv](metrics.csv).",
        "",
    ]

    def table(headers, values):
        lines.extend(["| " + " | ".join(headers) + " |", "|:---|" + "---:|" * (len(headers) - 1)])
        lines.extend("| " + " | ".join(map(str, row)) + " |" for row in values)
        lines.append("")

    def interval(r, col="auc", prefix=""):
        return (
            f"{float(r[col]):.4f} ({float(r[prefix + 'low']):.4f}…{float(r[prefix + 'high']):.4f})"
        )

    table(
        ["Модель", "Mean-Missing AUROC", "Mean-Missing AP", "Все серии AUROC"],
        [
            [
                m,
                interval(rows[m, "Mean-Missing"]),
                interval(rows[m, "Mean-Missing"], "ap", "ap_"),
                interval(rows[m, SUBSET_NAMES[-1]]),
            ]
            for m in names
        ],
    )
    for key in ["auc", "ap"]:
        lines.extend(["## " + ("AUROC" if key == "auc" else "Average precision"), ""])
        table(
            ["Модель", *SUBSET_NAMES],
            [[m, *[f"{float(rows[m, s][key]):.4f}" for s in SUBSET_NAMES]] for m in names],
        )
    lines.extend(
        [
            "## Парные сравнения Mean-Missing AUROC",
            "",
            "Разность вычислена как первая модель минус вторая. Интервалы без поправки, p Holm для единой семьи тестов.",
            "",
        ]
    )
    table(
        ["Модель", "Сравнение", "Δ (95% ДИ)", "p", "p Holm"],
        [
            [
                r["model"],
                r["reference"],
                interval(r, "delta"),
                f"{float(r['p']):.4f}",
                f"{float(r['holm']):.4f}",
            ]
            for r in read_csv(path / "paired.csv")
        ],
    )
    lines.extend(
        [
            "## Разброс по фолдам и seeds",
            "",
            "По каждому seed приведено среднее по пяти фолдам. В колонках фолдов усреднены вероятности до подсчёта AUROC.",
            "",
        ]
    )
    folds = read_csv(path / "folds.csv")
    seeds = read_csv(path / "seeds.csv")

    def avg(records, key):
        return f"{np.mean([float(r[key]) for r in records]):.4f}" if records else "—"

    table(
        ["Модель", *["Fold " + str(i) for i in range(5)], "11", "29", "47"],
        [
            [
                m,
                *[f"{float(r['auc']):.4f}" for r in folds if r["model"] == m],
                *[
                    avg([r for r in seeds if r["model"] == m and r["seed"] == s], "auc")
                    for s in ["11", "29", "47"]
                ],
            ]
            for m in names
        ],
    )
    errors = read_csv(path / "errors.csv")
    lines.extend(
        [
            "## Ошибки и центры",
            "",
            "AUROC внутри центра усреднена по шести неполным входам и пяти фолдам. FN и FP подсчитаны только на полном входе при фиксированном пороге 0.5. Порог не оптимизировали. Brier — средний квадрат ошибки вероятности на полном входе.",
            "",
        ]
    )
    err = []
    for m in names:
        full = [r for r in errors if r["model"] == m and r["subset"] == SUBSET_NAMES[-1]]
        err.append(
            [
                m,
                *[
                    avg(
                        [
                            r
                            for r in errors
                            if r["model"] == m
                            and r["center"] == s
                            and r["subset"] != SUBSET_NAMES[-1]
                        ],
                        "auc",
                    )
                    for s in ["PCNN", "RUMC", "ZGT"]
                ],
                *[sum(int(r[key]) for r in full) for key in ["fn", "fp"]],
                f"{sum(float(r['squared_error_sum']) for r in full) / 885:.4f}",
            ]
        )
    table(["Модель", "PCNN", "RUMC", "ZGT", "FN / 250", "FP / 635", "Brier"], err)
    lines.extend(
        [
            "## Геометрия на полном входе",
            "",
            "Средний косинус с фиксированным консенсусом GPA до и после преобразования. Дрейф равен единице минус косинус с исходным направлением. Для E1 нет общего базиса с GPA.",
            "",
        ]
    )
    geo = read_csv(path / "geometry.csv")
    table(
        ["Модель", "Часть", "До", "После", "Дрейф"],
        [
            [
                m,
                s,
                *[
                    avg([r for r in geo if r["model"] == m and r["split"] == s], key)
                    for key in ["anchor_cos", "output_cos", "drift"]
                ],
            ]
            for m in names
            if m != "E1" and any(r["model"] == m for r in geo)
            for s in ["fit", "outer"]
        ],
    )
    lines.extend(
        [
            "## Кривые обучения",
            "",
            "Каждая линия соответствует одному фолду и seed. Точки отмечают выбранные эпохи.",
            "",
            "![Кривые обучения](curves.png)",
        ]
    )
    (path / "tables.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run")
    summarize(ROOT / parser.parse_args().run)
