"""Concise tables for every completed historical and practical experiment."""

import csv
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OLD = ROOT / "outputs/experiments"
NEW = ROOT / "outputs/practical_experiments"

METHODS = {
    "RAW": "Общая голова без alignment",
    "PW": "Pairwise Procrustes",
    "GPA": "GPA",
    "GCPA": "GCPA",
    "GCCA": "GCCA",
    "GPA_UNIT": "GPA + unit norm",
    "GCPA_RESCALE": "GCPA + rescale",
    "E1": "Среднее вероятностей",
    "E2": "Взвешенный ансамбль",
    "E3": "Stacking",
    "F1": "Конкатенация + LR",
    "F2": "MLP + ModDrop",
    "H": "HeMIS",
    "E": "EmbraceNet",
    "S": "SFusion",
    "O": "7 голов",
    "GCPA_E1": "GCPA + отдельные probes + среднее",
    "GCPA_E3": "GCPA + probes + stacking",
    "LEARNED": "Выбранный fusion",
    "MIL": "MIL",
    "DISTILL": "Distillation",
}


def read_rows(path):
    with Path(path).open(newline="") as handle:
        return list(csv.DictReader(handle))


def number(value):
    return "—" if value in (None, "") else f"{float(value):.3f}"


def interval(row, key="mean_missing_auroc"):
    return f"{number(row[key])} [{number(row[key + '_ci_low'])}; {number(row[key + '_ci_high'])}]"


def table(headers, rows):
    def safe(value):
        return str(value).replace("|", "/").replace("\n", " ")

    lines = ["| " + " | ".join(map(safe, headers)) + " |"]
    lines.append("| " + " | ".join("---" for _ in headers) + " |")
    lines += ["| " + " | ".join(map(safe, row)) + " |" for row in rows]
    return lines + [""]


def section(title, description):
    return [f"## {title}", "", description, ""]


EXTENSIONS = {
    "budget": (
        "Число пар для alignment",
        "Карты обучали на 50/100/250/500/885 парах; головы сохраняли полный разрешённый бюджет меток. Нормализация использовала весь train, поэтому это бюджет пар, а не всех изображений.",
    ),
    "correspondence": (
        "Ошибочные соответствия",
        "Часть пар пациентов переставляли до обучения alignment. Доля ошибок не зависела от диагноза.",
    ),
    "trust": (
        "Trust penalty",
        "Проверили GCPA с ограничением геометрического дрейфа и без него. GPA служит фиксированным ориентиром.",
    ),
    "dimension": (
        "Размерность представлений",
        "PCA обучали только на train. Размерности 64/128/384 сравнивали при тех же семи сочетаниях входов.",
    ),
    "spaces": (
        "Два и три пространства",
        "Сравнили T2W+ADC, T2W+HBV и три последовательности. Средние по двум и шести неполным сочетаниям несопоставимы напрямую; эффект третьего входа проверяется по одинаковым поднаборам.",
    ),
    "positions": (
        "Позиционные токены",
        "Сравнили признаки с анатомической позицией и без неё. Состав пациентов одинаковый.",
    ),
    "slice_levels": (
        "Число сохранённых уровней",
        "Для классификации использовали 1/3/5 геометрических уровней. Диагноз относится к пациенту, а не отдельному срезу.",
    ),
    "slice_pooling": (
        "Объединение срезов",
        "Сравнили mean и max pooling до обучения карт и голов. Для каждого варианта карты и головы обучали заново.",
    ),
    "capacity": (
        "Контроль ёмкости головы",
        "На RAW/GPA/GCPA обучили сопоставимую MLP-голову. Это отделяет эффект alignment от ёмкости классификатора.",
    ),
    "attention_mil": (
        "Attention MIL",
        "Сравнили обучаемый attention pooling с mean-контролем на тех же замороженных признаках срезов. Метки срезам не присваивались.",
    ),
    "incomplete_train": (
        "Неполные обследования при обучении",
        "Скрывали последовательности до оценки статистик и карт; alignment использовал оставшиеся полные bags. Доли неполных пациентов: 30/60/90%.",
    ),
    "center_holdout": (
        "Перенос между центрами",
        "Каждый центр целиком исключали из обучения и выбора настроек. Это внутренний сдвиг центра; N здесь отличается от исходного test=296.",
    ),
    "training_only": (
        "Дополнительные обследования только при обучении",
        "На inference доступен только T2W. Проверили, помогает ли использование HBV/ADC на этапе согласования.",
    ),
    "distillation": (
        "Обучение T2W от многовходового teacher",
        "Student использует только T2W; teacher формировал cross-fitted подсказки на train. Остальные последовательности при inference не нужны.",
    ),
}


def historical_sections():
    """Read derived tables only; never re-evaluate or mutate historical artifacts."""
    results = OLD / "results"
    summary = {r["method"]: r for r in read_rows(results / "summary_metrics.csv")}
    lines = section(
        "Проверка исходных признаков и бейзлайнов",
        "Проверили отдельные probes, ансамбль и конкатенацию на train-OOF и validation до основной оценки. Все 384 координаты каждого пространства меняются; test в этой проверке не использовался.",
    )
    sanity = [r for r in read_rows(OLD / "A/sanity_metrics.csv") if r["center"] == "all"]
    splits = list(dict.fromkeys(r["split"] for r in sanity))
    methods = list(dict.fromkeys(r["method"] for r in sanity))
    lookup = {(r["split"], r["method"]): r for r in sanity}
    lines += table(
        ["Метод / AUROC"] + splits,
        [[m] + [number(lookup.get((s, m), {}).get("auroc")) for s in splits] for m in methods],
    )
    lines += [
        "**Эффект Procrustes:** не проверяется; это проверка исходной информации и базовых классификаторов.",
        "",
    ]
    lines += section(
        "Исходные одно-входовые модели",
        "Отдельные probes обучали распознавать csPCa по каждой последовательности. Это ориентиры качества, alignment здесь не применяется.",
    )
    lines += table(
        ["Вход", "AUROC", "AUPRC"],
        [
            [r["sequence"], number(r["auroc"]), number(r["auprc"])]
            for r in read_rows(results / "unimodal/unimodal_metrics.csv")
        ],
    )
    lines += ["**Эффект Procrustes:** не проверяется в этом контроле.", ""]
    lines += section(
        "Одна система для семи сочетаний входов и калибровка",
        "MM — средняя AUROC шести неполных сочетаний; полный набор оценивается отдельно. Platt-калибровка использовала только patient-level OOF прогнозы train; меньший Brier лучше.",
    )
    lines += table(
        ["Метод", "MM AUROC [95% CI]", "Все 3: AUROC", "Brier до → после"],
        [
            [
                METHODS.get(m, m),
                interval(r),
                number(r["full_auroc"]),
                f"{number(r['mean_missing_brier'])} → {number(summary[m + '_calibrated']['mean_missing_brier'])}",
            ]
            for m, r in summary.items()
            if not m.endswith("_calibrated")
        ],
    )
    lines += [
        "**Эффект Procrustes:** GPA выше RAW по точечной MM AUROC, но GCPA не превзошёл GPA/stacking в предзаданных проверках; преимущества над простым ансамблем не установлено.",
        "",
    ]
    paired = read_rows(results / "paired_effects_ci.csv")
    # Preserve authoritative column names in a compact table; no inferred p-values.
    lines += ["Парные основные проверки:", ""]
    lines += table(
        ["Сравнение", "Δ AUROC [95% CI]", "p Holm"],
        [
            [
                f"{r['method']} − {r['reference']}",
                f"{number(r['difference'])} [{number(r['difference_ci_low'])}; {number(r['difference_ci_high'])}]",
                number(r["holm_p_value"]),
            ]
            for r in paired
        ],
    )

    lines += section(
        "Перенос готовой головы между последовательностями",
        "Голову обучали на source и применяли к target без целевого дообучения. Общие диагнозы тех же пациентов позволяют проверить совместимость представлений, но не экономию независимых аннотаций.",
    )
    transfers = read_rows(results / "secondary/transfer_summary.csv")
    methods = list(dict.fromkeys(r["method"] for r in transfers))
    directions = sorted({(r["source"], r["target"]) for r in transfers})
    lookup = {(r["source"], r["target"], r["method"]): r for r in transfers}
    lines += table(
        ["Перенос"] + methods,
        [
            [f"{a} → {b}"] + [number(lookup[a, b, m]["primary_auroc"]) for m in methods]
            for a, b in directions
        ],
    )
    lines += [
        "**Эффект Procrustes:** перенос улучшается в ряде направлений относительно RAW; GCPA выигрывает не во всех направлениях. Таблица показывает точечные оценки, не отдельные подтверждающие тесты всех разностей.",
        "",
    ]

    lines += section(
        "Качество при каждом доступном сочетании",
        "AUROC рассчитана отдельно для семи наборов входов. Это позволяет увидеть, какие добавленные обследования помогают одной и той же системе.",
    )
    subsets = read_rows(results / "subset_metrics.csv")
    names = list(dict.fromkeys(r["available_set"] for r in subsets))
    selected = ["RAW", "GPA", "GCPA", "E1", "E3"]
    lines += table(
        ["Входы"] + selected,
        [
            [name]
            + [
                number(
                    np.mean(
                        [
                            float(r["auroc"])
                            for r in subsets
                            if r["method"] == method and r["available_set"] == name
                        ]
                    )
                )
                for method in selected
            ]
            for name in names
        ],
    )
    lines += [
        "**Эффект Procrustes:** зависит от сочетания; добавление последовательности само по себе не гарантирует роста AUROC.",
        "",
    ]

    extensions = read_rows(results / "secondary/extension_summary.csv")
    for group, (title, description) in EXTENSIONS.items():
        rows = [r for r in extensions if r["group"] == group]
        if not rows:
            raise ValueError(f"Missing historical group: {group}")
        methods = list(dict.fromkeys(r["method"] for r in rows))
        scenarios = list(dict.fromkeys(r["scenario"] for r in rows))
        lookup = {(r["scenario"], r["method"]): r for r in rows}
        lines += section(title, description)
        lines += table(
            ["Условие / AUROC"] + methods,
            [
                [s] + [number(lookup.get((s, m), {}).get("primary_auroc")) for m in methods]
                for s in scenarios
            ],
        )
        if group == "spaces":
            effect = "Эффект третьего пространства по разным MM-средним не определён; сопоставимые поднаборы сохранены в исходной таблице extension_subset_ci.csv."
        else:
            contrasts = []
            reference = "RAW" if "RAW" in methods else "GPA"
            method = "GPA" if reference == "RAW" else "GCPA"
            for s in scenarios:
                if (s, method) in lookup and (s, reference) in lookup:
                    delta = float(lookup[s, method]["primary_auroc"]) - float(
                        lookup[s, reference]["primary_auroc"]
                    )
                    contrasts.append(f"{s}: {delta:+.3f}")
            effect = (
                f"Точечные Δ {method}−{reference}: "
                + "; ".join(contrasts)
                + ". Отдельное подтверждённое превосходство этими разностями не установлено."
                if contrasts
                else "Отдельный эффект Procrustes здесь не проверяется; это контроль/дополнительный метод."
            )
        lines += [f"**Эффект Procrustes:** {effect}", ""]

    lines += section(
        "Отрицательный перенос",
        "Каждую систему сравнили с лучшим доступным одиночным probe, выбранным на validation. Ниже число поднаборов из семи, где непоправленный парный 95% CI целиком выше или ниже нуля; это исследовательские сравнения.",
    )
    negative = read_rows(results / "negative_transfer.csv")
    lines += table(
        ["Метод", "CI > 0", "CI < 0", "Минимальная Δ AUROC"],
        [
            [
                METHODS.get(m, m),
                sum(float(r["delta_ci_low"]) > 0 for r in negative if r["method"] == m),
                sum(float(r["delta_ci_high"]) < 0 for r in negative if r["method"] == m),
                number(min(float(r["delta_auroc"]) for r in negative if r["method"] == m)),
            ]
            for m in summary
            if not m.endswith("_calibrated")
        ],
    )
    lines += [
        "**Эффект Procrustes:** универсального выигрыша над доступным одиночным обследованием нет; отрицательный перенос зависит от входов.",
        "",
    ]

    lines += section(
        "Ухудшение качества HBV",
        "К пикселям HBV добавляли Gaussian noise σ=0/0.1/0.25/0.5 от valid-pixel SD до исходной предобработки; головы не переобучали. Это синтетический стресс, а не проверка реальных артефактов сканера.",
    )
    quality = [r for r in read_rows(OLD / "quality_stress/summary.csv") if r["mode"] == "raw"]
    methods = list(dict.fromkeys(r["method"] for r in quality))
    lookup = {(r["alpha"], r["method"]): r for r in quality}
    lines += table(
        ["σ / MM AUROC"] + methods,
        [
            [a] + [number(lookup[a, m]["mean_missing_auroc"]) for m in methods]
            for a in sorted({r["alpha"] for r in quality}, key=float)
        ],
    )
    stress = lookup["0.5", "GCPA"]
    lines += [
        f"**Эффект Procrustes:** при σ=0.5 изменение GCPA к чистому входу {number(stress['delta_vs_clean'])}, CI [{number(stress['delta_ci_low'])}; {number(stress['delta_ci_high'])}]; подтверждённого изменения и доказательства реальной scanner-robustness нет.",
        "",
    ]

    lines += section(
        "Геометрия и поиск парного пациента",
        "Измерили сохранение структуры и retrieval без нового обучения. CKA сравнивает исходное и согласованное представление внутри одной последовательности; patient retrieval не заменяет диагностику рака.",
    )
    geometry = [
        r
        for r in read_rows(results / "diagnostics/representation_stats_summary.csv")
        if r["split"] == "test"
    ]
    retrieval = [
        r for r in read_rows(results / "diagnostics/retrieval_summary.csv") if r["split"] == "test"
    ]
    keys = list(dict.fromkeys((r["condition"], r["method"]) for r in geometry))
    diagnostic_rows = []
    for condition, method in keys:
        g = [r for r in geometry if (r["condition"], r["method"]) == (condition, method)]
        t = [r for r in retrieval if (r["condition"], r["method"]) == (condition, method)]
        diagnostic_rows.append(
            [
                f"{condition}/{method}",
                number(np.mean([float(r["covariance_entropy_effective_rank_mean"]) for r in g])),
                number(np.mean([float(r["norm_mean_mean"]) for r in g])),
                number(np.mean([float(r["linear_cka_original_to_aligned_mean"]) for r in g])),
                number(np.mean([float(r["recall_at_1_mean"]) for r in t])),
            ]
        )
    lines += table(["Условие", "Effective rank", "Норма", "CKA", "Recall@1"], diagnostic_rows)
    lines += [
        "**Эффект Procrustes:** поиск парного пациента заметно улучшился; прирост диагностической AUROC из этого не следует. UMAP не запускался.",
        "",
    ]

    lines += section(
        "Balanced loss",
        "Сравнили обычную и inverse-frequency взвешенную LR loss. Реализация выполнена после открытия исходного test, поэтому это отдельный исследовательский анализ.",
    )
    balanced = json.loads((OLD / "balanced_loss/summary.json").read_text())["methods"]
    lines += table(
        ["Метод", "Loss", "MM AUROC", "Все 3: AUROC"],
        [
            [r["method"], r["loss"], number(r["mean_missing_auroc"]), number(r["full_auroc"])]
            for r in balanced
        ],
    )
    lines += [
        "**Эффект Procrustes:** балансировка loss не дала дополнительного точечного выигрыша GPA/GCPA; основной вывод прежнего сравнения не изменился.",
        "",
    ]
    lines += section(
        "Вычислительные затраты",
        "Отдельно измерили 10 CPU2 replay исходных конфигураций; validation-прогнозы совпали с оригиналами. RSS включает runtime и данные; время — replay fit и validation inference, без image encoder; исходные core OOF durations не восстановлены.",
    )
    memory = read_rows(results / "secondary/memory_benchmark.csv")
    lines += table(
        ["Семейство", "Peak RSS, GB", "Fit + validation, s"],
        [
            [
                r["family"],
                number(float(r["isolated_process_peak_rss_bytes"]) / 1e9),
                number(r["fit_and_validation_inference_wall_seconds"]),
            ]
            for r in memory
        ],
    )
    lines += [
        "**Эффект Procrustes:** alignment имеет дополнительную вычислительную стоимость; клинического выигрыша этот benchmark не устанавливает. Ledger параметров содержит все 472 исходных pipeline; latency голов измерена для семи состояний вместе, encoder benchmark — только T2W.",
        "",
    ]
    return lines


def source_manifest(paths):
    """Record sources for the final human report without rewriting those sources."""
    return {
        str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(set(paths))
    }


def practical_sections():
    """Format the separately locked follow-up; preserve every evaluated condition."""
    summary = read_rows(NEW / "results/summary.csv")
    effects = read_rows(NEW / "results/paired_effects.csv")
    if {r["hypothesis"] for r in summary} != {"H1", "H2", "H3"}:
        raise ValueError("All three hypotheses need actual metrics before delivery")
    lines = []
    descriptions = {
        "H1": (
            "Новая гипотеза 1: подключение энкодера по малому числу пациентов",
            "Исходную систему обучали на 600 пациентах, затем подключали исключённую последовательность по 5/10/20/50 другим пациентам без диагнозов anchors. Сравнения: обучение новой головы по размеченным anchors и отдельные большие supervised-референсы; старые головы при добавлении заморожены.",
        ),
        "H2": (
            "Новая гипотеза 2: один адаптер для библиотеки голов",
            "Один адаптер переносит головы ISUP ≥1/≥2/≥3 без повторного alignment под задачу. Основные условия пользовательского бюджета: complete n5=15 сканов и mixed n10=20 сканов; это связанные задачи одной болезни, не три независимых заболевания.",
        ),
        "H3": (
            "Новая гипотеза 3: более информативное обследование",
            "Слабую и сильную последовательности выбирали только по source validation; проверяли замену входа и добавление входа с фиксированной головой. Референсы с переобучением головы и ансамбли показаны отдельно; выбор ролей использовал больший бюджет target-изображений, чем anchors, поэтому это не утверждение о 20 target-сканах за весь эксперимент.",
        ),
    }
    for hypothesis, (title, description) in descriptions.items():
        lines += section(title, description)
        rows = [r for r in summary if r["hypothesis"] == hypothesis]
        curve_rows = (
            [r for r in rows if r["task"].lower().startswith("macro")]
            if hypothesis == "H2"
            else rows
        )
        if not curve_rows:
            raise ValueError("Missing macro-head library curves")
        contexts = list(
            dict.fromkeys((r["target"], r["anchor_regime"], r["task"]) for r in curve_rows)
        )
        for target, regime, task in contexts:
            selected = [
                r
                for r in curve_rows
                if (r["target"], r["anchor_regime"], r["task"]) == (target, regime, task)
            ]
            budgets = sorted({int(r["n"]) for r in selected})
            methods = list(dict.fromkeys(r["method"] for r in selected))
            lookup = {(int(r["n"]), r["method"]): r for r in selected}
            if len(lookup) != len(selected):
                raise ValueError("Duplicate practical summary key")
            primary_n = (5 if regime == "complete_two_old" else 10) if hypothesis == "H2" else 20
            lines += [f"**{target}; {regime}; {task}.** AUROC, среднее по отборам anchors.", ""]
            lines += table(
                ["Метод"] + [f"n={n}" for n in budgets] + [f"AUPRC, n={primary_n}"],
                [
                    [m]
                    + [number(lookup.get((n, m), {}).get("auroc")) for n in budgets]
                    + [number(lookup.get((primary_n, m), {}).get("auprc"))]
                    for m in methods
                ],
            )
        if hypothesis == "H2":
            detailed = [
                r
                for r in rows
                if (
                    (int(r["n"]) == 5 and r["anchor_regime"] == "complete_two_old")
                    or (int(r["n"]) == 10 and r["anchor_regime"] == "mixed_one_old")
                )
                and r["task"] in {"isup_ge1", "isup_ge2", "isup_ge3"}
                and r["method"] == "GPA_ADD_LIFT"
            ]
            if len(detailed) != 18:
                raise ValueError("H2 needs three heads × three spaces × two anchor regimes")
            lines += [
                "Отдельные головы при 15/20 суммарных сканах; reference — старая голова на старых входах. Retention=(AUROC−0.5)/(reference−0.5), без ограничения единицей, не определена при reference≤0.5:",
                "",
            ]
            lines += table(
                [
                    "Вход",
                    "Пациенты / все сканы",
                    "Задача",
                    "LIFT AUROC [95% CI]",
                    "Reference AUROC",
                    "Δ к reference [95% CI]",
                    "Retention",
                ],
                [
                    [
                        r["target"],
                        f"{r['n']} / {int(r['n']) * (3 if r['anchor_regime'] == 'complete_two_old' else 2)}",
                        r["task"],
                        interval(r, "auroc"),
                        number(r.get("reference_auroc")),
                        f"{number(r.get('delta_vs_reference'))} [{number(r.get('delta_reference_ci_low'))}; {number(r.get('delta_reference_ci_high'))}]",
                        number(r.get("retention")),
                    ]
                    for r in detailed
                ],
            )
        paired = [r for r in effects if r.get("hypothesis") == hypothesis]
        if not paired:
            raise ValueError(f"Missing paired effects for {hypothesis}")
        family = {"H1": "H1_primary_LIFT_n20", "H2": "H2_scan_budget15_20", "H3": "H3_native_n20"}[
            hypothesis
        ]
        primary = [r for r in paired if r.get("family") == family]
        if not primary:
            raise ValueError(f"Missing predeclared comparison family: {family}")
        lines += ["Основные парные разности (остальные условия и все CI — в CSV):", ""]
        lines += table(
            ["Условие", "Сравнение", "Δ AUROC [95% CI]", "p Holm"],
            [
                [
                    "; ".join(str(r.get(k, "")) for k in ["target", "anchor_regime", "task"]),
                    r["comparison"],
                    f"{number(r['delta'])} [{number(r['ci_low'])}; {number(r['ci_high'])}]",
                    number(r.get("p_holm")),
                ]
                for r in primary
            ],
        )
        controls = [
            r
            for r in paired
            if r.get("family")
            in {
                "H1_secondary_NO_ALIGNMENT_OLD0_n20",
                "H1_secondary_pairwise_n20",
                "H1_secondary_SHUFFLED_GPA_ADD_LIFT_n20",
                "H3_secondary_no_alignment_n20",
            }
        ]
        if controls:
            lines += ["Дополнительные контроли новой карты (отдельные семейства проверок):", ""]
            lines += table(
                ["Вход", "Сравнение", "Δ AUROC [95% CI]", "p Holm"],
                [
                    [
                        r["target"],
                        r["comparison"],
                        f"{number(r['delta'])} [{number(r['ci_low'])}; {number(r['ci_high'])}]",
                        number(r.get("p_holm")),
                    ]
                    for r in controls
                ],
            )
        procrustes_contrasts = [
            r for r in primary if r.get("method", r["comparison"]).startswith("GPA_ADD_LIFT")
        ]
        positive = [
            r
            for r in procrustes_contrasts
            if r.get("p_holm") not in (None, "")
            and float(r["p_holm"]) < 0.05
            and float(r["ci_low"]) > 0
        ]
        lines += [
            f"**Эффект Procrustes:** у GPA_ADD_LIFT положительные парные разности с CI выше нуля и p Holm <0.05 получены в {len(positive)} из {len(procrustes_contrasts)} показанных сравнений. Это результат указанных сравнений, а не универсальная гарантия переносимости; ridge и переобученные головы в этот вывод не включены.",
            "",
        ]
        if hypothesis == "H2":
            preserved = sum(float(r["delta_reference_ci_low"]) > -0.03 for r in detailed)
            lines += [
                f"Сохранение качества старых голов: у {preserved}/18 условий нижняя граница парного CI выше −0.03 AUROC. Интервалы не поправлены на 18 сравнений; это описательная оценка, а не доказательство noninferiority всей библиотеки.",
                "",
            ]
    return lines


def render_all_experiments(destination=None):
    destination = Path(destination or ROOT / "docs/all_experiments_results.md")
    sources = [
        OLD / "A/sanity_metrics.csv",
        OLD / "results/summary_metrics.csv",
        OLD / "results/subset_metrics.csv",
        OLD / "results/paired_effects_ci.csv",
        OLD / "results/negative_transfer.csv",
        OLD / "results/unimodal/unimodal_metrics.csv",
        OLD / "results/secondary/transfer_summary.csv",
        OLD / "results/secondary/extension_summary.csv",
        OLD / "quality_stress/summary.csv",
        OLD / "balanced_loss/summary.json",
        OLD / "results/diagnostics/representation_stats_summary.csv",
        OLD / "results/diagnostics/retrieval_summary.csv",
        OLD / "results/secondary/memory_benchmark.csv",
        NEW / "results/summary.csv",
        NEW / "results/paired_effects.csv",
    ]
    lines = [
        "# Все эксперименты MedicalProhrust",
        "",
        "PI-CAI: 1476 пациентов, T2W/HBV/ADC, пять 2D-уровней на последовательность; замороженные ProViCNet. Исходный test: 296 пациентов. Новые опыты используют 600 source-пациентов, отдельный anchor-pool 285 и прежние validation/test 295/296; test уже просмотрен, поэтому follow-up исследовательский. Пересечение с пациентами предобучения энкодеров не установлено; геометрическая подготовка исходных признаков использовала все последовательности.",
        "",
        "Единица n — пациент; один «скан» в таблицах — входная серия из пяти сохранённых срезов. ADC производна от diffusion acquisition: HBV и ADC не означают два независимых физических сканирования. Бюджет считает входные серии, а не время/стоимость MRI-процедур или отдельные 2D-изображения.",
        "",
        "Новые методы: GPA_ADD — отдельная заранее обученная малая база d=min(8,n−1); GPA_ADD_FULL — полный 384-D поворот; GPA_ADD_LIFT — малое согласование с восстановлением в 384-D для неизменной полной головы. RIDGE — контроль регрессионного отображения. Метки source уже использованы исходными головами; «0 новых меток» относится только к anchors, а не всему предобучению системы.",
        "",
        "Головы для новых опытов обучены на source600 до подключения энкодера; это имитация существующей системы, а не изменение старых подписанных моделей train885. H1 и H2 с ISUP ≥2 используют пересекающиеся условия и не являются независимыми подтверждениями одного эффекта. TARGET_LR_600 — контроль с 600 target-обследованиями, а не конкурент с бюджетом20; он не является гарантированным теоретическим upper bound.",
        "",
    ]
    lines += [
        "У новых опытов CI учитывают повторный отбор пациентов и anchors; перестановочные p условны на наблюдавшихся десяти наборах anchors. Положительный вывод в отчёте требует одновременно CI выше нуля и p Holm <0.05, поэтому отдельное p<0.05 при CI, включающем ноль, не считается устойчивым выигрышем.",
        "",
    ]
    lines += historical_sections()
    lines += practical_sections()
    lines += [
        "## Исходные таблицы",
        "",
        "[Прежний подробный отчёт](experiment_results_2026-10-31.md) · [Новый протокол](practical_experiments_protocol.md) · [Новые метрики](../outputs/practical_experiments/results/summary.csv) · [Новые парные разности](../outputs/practical_experiments/results/paired_effects.csv). Числа округлены до трёх знаков; полные вероятности, метрики и provenance сохранены в outputs.",
        "",
    ]
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text("\n".join(lines) + "\n")
    manifest = NEW / "results/all_experiments_report_sources.json"
    manifest.write_text(
        json.dumps(
            {
                "report": str(destination.relative_to(ROOT)),
                "source_sha256": source_manifest(sources),
                "report_sha256": hashlib.sha256(destination.read_bytes()).hexdigest(),
            },
            indent=2,
        )
        + "\n"
    )
    return destination
