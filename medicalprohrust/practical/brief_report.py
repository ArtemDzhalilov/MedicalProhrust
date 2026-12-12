"""Five main experiments, rendered from completed and unchanged metric tables."""

import hashlib
import json

from .summary import METHODS, NEW, OLD, ROOT, interval, number, read_rows, source_manifest, table


def render_main_experiments():
    old_path = OLD / "results/summary_metrics.csv"
    transfer_path = OLD / "results/secondary/transfer_summary.csv"
    summary_path = NEW / "results/summary.csv"
    effects_path = NEW / "results/paired_effects.csv"
    old = {r["method"]: r for r in read_rows(old_path)}
    summary = read_rows(summary_path)
    effects = read_rows(effects_path)
    roles_path = NEW / "roles.json"
    roles = json.loads(roles_path.read_text())
    if (roles["weak"], roles["strong"]) != (1, 0):
        raise ValueError("The fixed report describes HBV-to-T2W roles from this campaign")

    def row(hypothesis, target, n, regime, task, method):
        found = [
            r
            for r in summary
            if (
                r["hypothesis"],
                r["target"],
                int(r["n"]),
                r["anchor_regime"],
                r["task"],
                r["method"],
            )
            == (hypothesis, target, n, regime, task, method)
        ]
        if len(found) != 1:
            raise ValueError("Missing or duplicate principal metric")
        return found[0]

    def chapter(title, description):
        return [f"## {title}", "", description, ""]

    lines = [
        "# Пять основных экспериментов MedicalProhrust",
        "",
        "PI-CAI, замороженные энкодеры T2W/HBV/ADC; test — 296 пациентов. В прежних опытах train=885, в новых — 600 пациентов для исходной системы и отдельный пул 285 для пар подключения; новые результаты исследовательские, поскольку test уже просмотрен. Один вход — серия из пяти срезов; ADC производна от DWI, поэтому число входных серий не равно числу независимых MRI-процедур.",
        "",
    ]
    lines += chapter(
        "1. Один классификатор для разных доступных обследований",
        "Сравнили общее пространство с ансамблями и обучаемыми fusion-моделями на семи сочетаниях входов. MM AUROC — среднее по шести неполным сочетаниям; полный набор оценён отдельно.",
    )
    methods = ["RAW", "E1", "E2", "E3", "F2", "E", "H", "S", "PW", "GPA", "GCPA"]
    lines += table(
        ["Метод", "MM AUROC [95% CI]", "Все три: AUROC"],
        [[METHODS[m], interval(old[m]), number(old[m]["full_auroc"])] for m in methods],
    )
    lines += [
        "**Эффект Procrustes:** преимущества над обычным ансамблем не получено. GCPA−GPA: −0.001, CI [−0.017; 0.015], p Holm=1.000.",
        "",
    ]

    lines += chapter(
        "2. Перенос готового классификатора между последовательностями",
        "Голову обучали на одной последовательности и применяли к другой без целевого дообучения. Здесь проверяется совместимость представлений; диагнозы одних пациентов не считаются независимыми аннотациями разных последовательностей.",
    )
    transfers = read_rows(transfer_path)
    lookup = {(r["source"], r["target"], r["method"]): r for r in transfers}
    directions = sorted({(r["source"], r["target"]) for r in transfers})
    methods = ["RAW", "procrustes", "GPA", "GCPA", "ridge"]
    lines += table(
        ["Перенос / AUROC", "Без alignment", "Попарный PA", "GPA", "GCPA", "Ridge"],
        [
            [f"{a} → {b}"] + [number(lookup[a, b, m]["primary_auroc"]) for m in methods]
            for a, b in directions
        ],
    )
    lines += [
        "**Эффект Procrustes:** точечное качество переноса повышается относительно RAW, но GCPA не выигрывает во всех направлениях и не всегда лучше Ridge. Отдельное превосходство всех направлений статистически не установлено.",
        "",
    ]

    lines += chapter(
        "3. Подключение нового энкодера по 20 пациентам",
        "Новую последовательность подключали по 20 парным пациентам без их диагнозов, сохраняя исходную 384-мерную голову. Procrustes-LIFT согласует малое подпространство и восстанавливает 384 измерения; LR20 обучается на 20 размеченных пациентах, LR600 — отдельный контроль с большим бюджетом.",
    )
    methods = [
        "DIRECT_LR",
        "GPA_ADD_FULL",
        "GPA_ADD_LIFT",
        "PAIRWISE_ADD_LIFT",
        "RIDGE_ADD_FULL",
        "NO_ALIGNMENT_OLD0",
        "TARGET_LR_600",
    ]
    lines += table(
        [
            "Новый вход / AUROC",
            "LR20",
            "Полный PA",
            "PA-LIFT",
            "Попарный LIFT",
            "Ridge",
            "Без новой карты",
            "LR600",
        ],
        [
            [target.upper()]
            + [
                number(row("H1", target, 20, "complete_two_old", "isup_ge2", m)["auroc"])
                for m in methods
            ]
            for target in ["t2w", "hbv", "adc"]
        ],
    )
    adc = next(
        r
        for r in effects
        if r["family"] == "H1_primary_LIFT_n20"
        and r["target"] == "adc"
        and r["comparison"] == "GPA_ADD_LIFT - DIRECT_LR"
    )
    lines += [
        f"**Эффект Procrustes:** частичный — для ADC выигрыш над LR20: Δ={number(adc['delta'])}, CI [{number(adc['ci_low'])}; {number(adc['ci_high'])}], p Holm={number(adc['p_holm'])}. Выигрыш не универсален, LR600 остаётся лучше; преимущество общей карты перед попарным LIFT не подтверждено.",
        "",
    ]

    lines += chapter(
        "4. Одна карта для библиотеки классификаторов",
        "Одним адаптером переносили три головы ISUP≥1/≥2/≥3 без отдельного согласования под каждую задачу. Проверили 15 входных серий (5 пациентов ×3) и 20 серий (10 пациентов ×2); ниже средняя AUROC трёх связанных задач.",
    )
    library = []
    for target in ["t2w", "hbv", "adc"]:
        for n, regime, scans in [(5, "complete_two_old", 15), (10, "mixed_one_old", 20)]:
            p = row("H2", target, n, regime, "macro", "GPA_ADD_LIFT")
            d = row("H2", target, n, regime, "macro", "DIRECT_LR")
            library.append(
                [
                    target.upper(),
                    scans,
                    number(p["reference_auroc"]),
                    number(p["auroc"]),
                    number(d["auroc"]),
                ]
            )
    lines += table(
        [
            "Новый вход",
            "Всего серий",
            "Старые головы на старых входах",
            "После PA-LIFT",
            "Новые LR-головы",
        ],
        library,
    )
    lines += [
        "**Эффект Procrustes:** одна карта технически обслуживает все головы, но сохранение их качества не получено. Ни один из 18 описательных парных CI не подтвердил сохранение AUROC в пределах 0.03 от исходной головы.",
        "",
    ]

    lines += chapter(
        "5. Улучшение системы более информативным обследованием",
        "По validation выбрали T2W как более сильный вход и HBV как исходный, затем проверили замену и добавление T2W с фиксированной головой по 20 парным пациентам. Выбор ролей уже использовал 600 train и 295 validation обследований каждой последовательности; конкатенация на 600 также является контролем с большим бюджетом.",
    )
    methods = [
        ("Только исходный HBV", "WEAK_NATIVE384"),
        ("Заменить на T2W через PA-LIFT", "GPA_ADD_LIFT_REPLACE"),
        ("HBV + T2W через PA-LIFT", "GPA_ADD_LIFT_ADD"),
        ("HBV + T2W без новой карты", "NO_ALIGNMENT_ADD"),
        ("Обычное среднее вероятностей", "EQUAL_ENSEMBLE"),
        ("Конкатенация, обучение на 600", "CONCAT_600"),
    ]
    lines += table(
        ["Система", "AUROC", "AUPRC"],
        [
            [
                label,
                number(row("H3", "t2w", 20, "one_old", "isup_ge2", method)["auroc"]),
                number(row("H3", "t2w", 20, "one_old", "isup_ge2", method)["auprc"]),
            ]
            for label, method in methods
        ],
    )
    add = next(
        r
        for r in effects
        if r["family"] == "H3_native_n20" and r["comparison"] == "GPA_ADD_LIFT_ADD - WEAK_NATIVE384"
    )
    lines += [
        f"**Эффект Procrustes:** улучшение не подтверждено. Добавление T2W: Δ={number(add['delta'])}, CI [{number(add['ci_low'])}; {number(add['ci_high'])}], p Holm={number(add['p_holm'])}; замена входа также не дала выигрыша.",
        "",
    ]
    lines += [
        "[Полные таблицы и абляции](all_experiments_results_full.md) · [Метрики новых опытов](../outputs/practical_experiments/results/summary.csv) · [Парные сравнения](../outputs/practical_experiments/results/paired_effects.csv).",
        "",
    ]
    destination = ROOT / "docs/all_experiments_results.md"
    destination.write_text("\n".join(lines) + "\n")
    sources = [old_path, transfer_path, summary_path, effects_path]
    sources.append(roles_path)
    manifest = {
        "report": str(destination.relative_to(ROOT)),
        "source_sha256": source_manifest(sources),
        "report_sha256": hashlib.sha256(destination.read_bytes()).hexdigest(),
        "scope": "Editorial selection of five main completed experiments; no retraining or metric changes",
    }
    (NEW / "results/all_experiments_report_sources.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n"
    )
    return destination
