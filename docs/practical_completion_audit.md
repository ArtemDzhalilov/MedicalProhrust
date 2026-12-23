# Independent practical campaign completion audit

**PASS — complete=true.** Actual clinical models, predictions, statistical tables and the actual combined human report were inspected. The auditor performed no fitting and changed no estimator, statistics or review-gate code.

## Requirements and evidence

| Requirement | Achieved | Actual evidence |
| --- | --- | --- |
| Three practical hypotheses actually fitted, locked and evaluated | YES | selection.json has1,984 expected records; pretest lock has4,004 verified artifact hashes; predictions have11,630 rows ×296 patients. |
| Source/anchor/validation/test and diagnostic budgets preserved | YES | Source600/anchor285/val295/test296 are verified by original feature and practical identity validators.15 source scalers,1,820 anchor scalers,1,080 direct scalers,780 anchor-CV folds checked; direct fallback counts0/6/21. Frozen production selection code restricts feature/label indexing to registered partitions. |
| Frozen native384 source heads reused | YES | All adapter packets refer to unchanged base checkpoint hashes. Three H1/H2 target native control families share one source-only head per target; H3 uses same native weak head for replacement and addition. All4,004 locked artifacts still match after evaluation/report. |
| Every registered anchor budget/repeat/heldout input/endpoint covered | YES | 1,163 prediction groups each have exactly seeds11..20; all5/10/20/50 budgets and all three heldout spaces covered; H2 three related ISUP threshold heads;240 pairwise selections are complete-only. |
| Actual patient metrics independently checked | YES | All11,630 replicate AUROC/AP/reference AUROC and all1,469 summary point metrics match independent sklearn calculation; maximum error0. H2 macros also match. |
| Paired statistical analysis independently checked | YES | All53 Holm values recomputed; primary family sizes6/6/2 verified. Four comparisons across H1/H2/H3 independently reproduce full2,000-draw hierarchical CIs and2,000 patient-block permutations. |
| Actual final human report exists and all experiments represented | YES | docs/all_experiments_results.md includes24 historical plus3 practical sections.128 old extension groups/36 scenarios,42 transfers,18 old primary methods,551 new curve cells,18 H2 retention rows and25 displayed effect rows numerically checked. |
| Two-sentence descriptions, tables and effect paragraphs | YES | Every experiment has table/effect text. Exact two-sentence descriptions verified for all27 sections. |
| Reporting and original package provenance retained | YES | All original signed code/config and historical artifact hashes match;15 final source-manifest hashes and report hash verify. The only reviewed-snapshot difference is a separately reviewed wording-only summary.py amendment, documented below. |
| Scope and interpretation meet protocol | YES | Actual report discloses exploratory reused-test scope, input-series budget and diffusion-derived ADC, source600 versus old885, H1/H2 shared conditions and explicit larger H3 role/refit budgets.1,650 H1/H2 prediction rows are bit-identical and are not independent confirmations. |

## Numerical checks

Independently recomputed all11,630 per-replicate AUROC/AP/reference AUROC values and all1,469 summary point metrics from saved probabilities; maximum discrepancy was0. Every group has10 distinct registered repeat IDs. All53 Holm-adjusted p-values match. Four full2,000-draw bootstrap/permutation spotchecks cover H1 LIFT−LR, H1 LIFT−pairwise LIFT, H2 three-head macro LIFT−LR and H3 addition−native weak; bootstrap AUC used independent weighted pairwise concordance and AP used threshold precision accumulation.

The actual human report has27 experiment sections. Numerical checks covered128 historical extension groups across36 scenarios,42 historical transfer cells,18 main historical methods,551 practical curve cells,18 H2 per-head reference/retention rows and25 displayed paired-effect rows.15 source-manifest hashes and the actual report hash match.

## Interpretation

H1 has2/6 primary comparisons with both a positive95% paired CI and Holm p<0.05: ADC LIFT versus direct LR/KNN. H2 has1/6 under that same joint criterion; a second comparison has Holm p<0.05 while its hierarchical bootstrap CI crosses zero. H3 has0/2. None of18 descriptive H2 per-head intervals establishes reference retention under the registered −0.03 margin. These are exploratory results on previously inspected test patients.

The1,650 matching H1/H2 rows are bit-identical, so the shared conditions are not independent confirmations. Source600 heads and old train885 heads have distinct training budgets. The15/20 H2 budget counts input series; ADC is diffusion-derived.

## Separately reviewed reporting amendment

The estimator/statistics/config/selection CLI and original signed package remain unchanged. The renderer alone received a wording-only amendment to satisfy exactly two description sentences; its full diff and new digest are recorded in JSON. The final source/report manifest was regenerated and checked.

```diff
--- reviewed/summary.py
+++ actual/summary.py
@@ -74,11 +74,11 @@
     ),
     "trust": (
         "Trust penalty",
-        "Проверили GCPA с ограничением геометрического дрейфа и без него; GPA служит фиксированным ориентиром.",
+        "Проверили GCPA с ограничением геометрического дрейфа и без него. GPA служит фиксированным ориентиром.",
     ),
     "dimension": (
         "Размерность представлений",
-        "PCA обучали только на train и сравнивали размерности 64/128/384 при тех же семи сочетаниях входов.",
+        "PCA обучали только на train. Размерности 64/128/384 сравнивали при тех же семи сочетаниях входов.",
     ),
     "spaces": (
         "Два и три пространства",
@@ -86,7 +86,7 @@
     ),
     "positions": (
         "Позиционные токены",
-        "Сравнили признаки с анатомической позицией и без неё при одинаковом составе пациентов.",
+        "Сравнили признаки с анатомической позицией и без неё. Состав пациентов одинаковый.",
     ),
     "slice_levels": (
         "Число сохранённых уровней",
@@ -94,15 +94,15 @@
     ),
     "slice_pooling": (
         "Объединение срезов",
-        "Сравнили mean и max pooling до обучения карт и голов.",
+        "Сравнили mean и max pooling до обучения карт и голов. Для каждого варианта карты и головы обучали заново.",
     ),
     "capacity": (
         "Контроль ёмкости головы",
-        "На RAW/GPA/GCPA обучили сопоставимую MLP-голову, чтобы отделить эффект alignment от ёмкости классификатора.",
+        "На RAW/GPA/GCPA обучили сопоставимую MLP-голову. Это отделяет эффект alignment от ёмкости классификатора.",
     ),
     "attention_mil": (
         "Attention MIL",
-        "Сравнили обучаемый attention pooling с mean-контролем на тех же замороженных признаках срезов.",
+        "Сравнили обучаемый attention pooling с mean-контролем на тех же замороженных признаках срезов. Метки срезам не присваивались.",
     ),
     "incomplete_train": (
         "Неполные обследования при обучении",
@@ -213,7 +213,7 @@
 
     lines += section(
         "Качество при каждом доступном сочетании",
-        "AUROC рассчитана отдельно для семи наборов входов; это позволяет увидеть, какие добавленные обследования помогают одной и той же системе.",
+        "AUROC рассчитана отдельно для семи наборов входов. Это позволяет увидеть, какие добавленные обследования помогают одной и той же системе.",
     )
     subsets = read_rows(results / "subset_metrics.csv")
     names = list(dict.fromkeys(r["available_set"] for r in subsets))
@@ -595,7 +595,11 @@
         "",
         "Новые методы: GPA_ADD — отдельная заранее обученная малая база d=min(8,n−1); GPA_ADD_FULL — полный 384-D поворот; GPA_ADD_LIFT — малое согласование с восстановлением в 384-D для неизменной полной головы. RIDGE — контроль регрессионного отображения. Метки source уже использованы исходными головами; «0 новых меток» относится только к anchors, а не всему предобучению системы.",
         "",
-        "Головы для новых опытов обучены на source600 до подключения энкодера; это имитация существующей системы, а не изменение старых подписанных моделей train885. H1 и H2 с ISUP ≥2 используют пересекающиеся условия и не являются независимыми подтверждениями одного эффекта.",
+        "Головы для новых опытов обучены на source600 до подключения энкодера; это имитация существующей системы, а не изменение старых подписанных моделей train885. H1 и H2 с ISUP ≥2 используют пересекающиеся условия и не являются независимыми подтверждениями одного эффекта. TARGET_LR_600 — контроль с 600 target-обследованиями, а не конкурент с бюджетом20; он не является гарантированным теоретическим upper bound.",
+        "",
+    ]
+    lines += [
+        "У новых опытов CI учитывают повторный отбор пациентов и anchors; перестановочные p условны на наблюдавшихся десяти наборах anchors. Положительный вывод в отчёте требует одновременно CI выше нуля и p Holm <0.05, поэтому отдельное p<0.05 при CI, включающем ноль, не считается устойчивым выигрышем.",
         "",
     ]
     lines += historical_sections()
```

## Audited files

[Combined report](all_experiments_results.md), locked artifacts (локальный файл `outputs/practical_experiments/pretest_lock.json`), summary (локальный файл `outputs/practical_experiments/results/summary.csv`), paired effects (локальный файл `outputs/practical_experiments/results/paired_effects.csv`), and source manifest (локальный файл `outputs/practical_experiments/results/all_experiments_report_sources.json`). Exact hashes and detailed counts are in the companion JSON.
