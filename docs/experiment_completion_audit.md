# Independent experiment completion audit

Finalized: 2026-10-31T14:55:13.365333+00:00. **PASS — requested execution and results delivery complete, with the documented measurement limits below.**

This audit reopened the frozen prose plan, machine-readable suite, execution configuration, original review gates and actual output files. It independently checked current hashes, array dimensions, exact method/seed/state coverage and selected numerical results. The preparation and experiment scope is PI-CAI patient-level clinically significant prostate-cancer classification using T2W, HBV and diffusion-derived ADC; ADC is not an independent physical imaging modality.

Original pretest lock SHA256: `c3a373af1b71b8d0fdad43eebc1a4cc7cde41e6fd284083e260f1cbbabe9770a`. The original locked source and selected artifacts still match it. No selected checkpoint, decision rule, prediction or original review gate was changed by this audit.

## Requirement-by-requirement evidence

| Requirement | Status | Actual evidence |
|---|---|---|
| dataset | achieved | 1476 unique patients; 15 retained float32 images each; 22140 images; fixed 885/295/296 patient split. Current source bytes/receipts match completed extraction. verification_report.json (локальный файл `data/processed/picai/verification_report.json`) |
| features | achieved | Both positions/no_positions caches recorded as [1476,3,5,384] float32; full-mode hashes verified. All 384 primary training coordinates vary per sequence. final_integrity_audit.json (локальный файл `outputs/features/final_integrity_audit.json`) |
| A_sanity | achieved | Saved train-OOF and validation singleton/ensemble/concat metrics by center; test unimodal and train-prevalence dummy results exist. sanity_metrics.csv (локальный файл `outputs/experiments/A/sanity_metrics.csv`) |
| B_all_subsets | achieved | 30 classical selected bundles and 20 neural final fits yield 18 methods x raw/calibrated summaries, all seven subsets, all 296 test patients and exact registered seeds. summary_metrics.csv (локальный файл `outputs/experiments/results/summary_metrics.csv`) |
| C_transfer | achieved | 66 selected fit/direction/seed pipelines; 42 method/direction summaries; all six directed pairs, source-validation quality and fixed source thresholds. Supervised target reference is separately available in unimodal metrics. transfer_summary.csv (локальный файл `outputs/experiments/results/secondary/transfer_summary.csv`) |
| D_auxiliary | achieved | T2-only RAW/GPA/GCPA heads and cross-fitted teacher distillation have saved single-input results; input-visibility implementation independently reviewed. extension_summary.csv (локальный файл `outputs/experiments/results/secondary/extension_summary.csv`) |
| ablations | achieved | All 36 frozen presets and 356 condition/seed records evaluated; 128 scenario/method summaries; budget, corruption, trust, dimension, positions, levels, pooling, matched MLP and MIL controls. selection_index.json (локальный файл `outputs/experiments/extensions/selection_index.json`) |
| incomplete_training | achieved | Observed-only scaling and complete-bag map fitting recorded; masks/counts and pair availability independently reconstructed. Complete bags 619/354/89. selection_index.json (локальный файл `outputs/experiments/extensions/selection_index.json`) |
| center_holdout | achieved | All three held-out centers; exact disjoint source-center development IDs and center-specific comparator selection. Evaluation N=338/792/346, including held-out-center development rows; this is internal center validation. extension_summary.csv (локальный файл `outputs/experiments/results/secondary/extension_summary.csv`) |
| quality | achieved | Four locked HBV image-noise levels; six fixed methods; 48 raw/calibrated summary rows and 336 subset rows; all 296 patients; no fitting on degraded test inputs. summary.csv (локальный файл `outputs/experiments/quality_stress/summary.csv`) |
| statistics | achieved | 5000 patient label/center-stratified bootstrap draws; seed metrics averaged; eight actual 5000-CI spot checks reproduced. All three 5000 paired permutation p-values and Holm adjustment reproduced. paired_effects_ci.csv (локальный файл `outputs/experiments/results/paired_effects_ci.csv`) |
| negative_transfer | achieved | 252 method/variant/subset comparisons with validation-selected singleton references frozen in the lock. negative_transfer.csv (локальный файл `outputs/experiments/results/negative_transfer.csv`) |
| geometry_diagnostics | achieved | Required trust-ablation geometry drift, effective rank and mean norm exist per seed in selected metadata; trust drift independently inspected. selection.json (локальный файл `outputs/experiments/extensions/with_trust/GCPA/seed_11/selection.json`) |
| fixed_selection_integrity | achieved | All original reviewed package hashes, feature identities and selected artifact digests still match the original pretest lock after evaluation. 116 raw B/source C thresholds independently recomputed from validation. pretest_lock.json (локальный файл `outputs/experiments/pretest_lock.json`) |
| precision_amendment | achieved | Committed separately reviewed post-test arithmetic journal; 96 cells across only Brier/log_loss changed by at most 8.704832543671159e-8; original metrics and probability SHA preserved. amendment.json (локальный файл `outputs/experiments/precision_reconciliation/amendment.json`) |
| figures | achieved | Primary forest, seven-subset heatmap, budget and center figures visually inspected; budget/noise/dimension/center/transfer PNG/PDF artifacts present. mean_missing_auroc.png (локальный файл `outputs/experiments/results/figures/mean_missing_auroc.png`) |
| efficiency | achieved_with_declared_measurement_scope | Actual 472-pipeline parameter ledger and ten representative isolated CPU2 memory replays verified; all original configs/validation probabilities match. Historical missing timings/RSS and unmeasured latency granularity explicitly disclosed. ledger (локальный файл `outputs/experiments/results/secondary/all_pipeline_parameter_counts.json`), RSS (локальный файл `outputs/experiments/results/secondary/memory_benchmark.json`) |
| user_facing_delivery | achieved | Final Russian results document exists; all main, subset, transfer, center, T2-only and representation tables independently match source outputs at published precision. [Results](experiment_results_2026-10-31.md) |
| conditional_Lluna | excluded_before_test | Conditionally eligible comparator excluded on recorded missing repository license; original pretest lock records the decision. lluna_decision.json (локальный файл `outputs/reference_audit/lluna_decision.json`) |
| pretraining_independence | limitation | Checkpoint provenance is pinned but patient-level pretraining lists unavailable; this run supports within-cohort evaluation, without an independent clinical validation claim. pretest_lock.json (локальный файл `outputs/experiments/pretest_lock.json`) |
| retrieval_CKA_UMAP | achieved_diagnostics_optional_UMAP_not_run | Actual frozen label-free covariance/rank/norm/drift, original→aligned within-sequence CKA and six-direction patient retrieval reports hash-verified. UMAP is optional and not run. Protocol (локальный файл `outputs/experiments/results/diagnostics/protocol.json`) |
| balanced_loss | achieved_exploratory_posttest | Seven separately selected/locked balanced heads evaluated; 7 summary, 49 subset and 9 paired-delta rows with 5000 draws. Late exploratory disclosure preserved; original models/comparisons unchanged. report.md (локальный файл `outputs/experiments/balanced_loss/report.md`) |

## Verified output matrix

There are **30 classical selected bundles, 20 final neural fits, 66 transfer pipelines and 356 extension condition/seed records covering all 36 presets**. The 18 main methods have 36 raw/calibrated summary rows, 700 per-seed/subset metric rows and 207,200 primary patient/state/seed/variant prediction rows. Every main probability array has shape `[registered seeds,296,7]`; calibration arrays match. Transfer reporting contains 42 method/direction groups. Extension reporting contains 128 scenario/method groups; combined secondary reporting contains 170 groups. Quality stress has four levels, six methods, 48 summary rows and 336 subset metric rows.

Non-center extension evaluations use the fixed 296 test patients. Center-holdout evaluates all patients of its held-out center: PCNN 338, RUMC 792 and ZGT 346. Its source-center development patients exclude both that center and the original test split. These center results are an internal shift assessment, not an independent external cohort.

All preset records and saved arrays were checked; exact scenario record counts and evaluation sizes are in the JSON audit. Nested 50/100/250/500/885 alignment budgets and identical corruption maps across methods/seeds were verified from actual stored indices. Corruption maps are permutations with the requested moved-row counts and leave the reference sequence unchanged.

## Independent numerical spot recomputation

All 18 raw and calibrated Mean-Missing AUROC point estimates were recomputed from actual saved predictions. The following **5,000-draw** stratified patient confidence intervals were recomputed and matched saved output to 1e-12. Values are mean metrics across separate stochastic fits.

| Block | Method / scenario | N | States | Seeds | AUROC | 95% CI |
|---|---|---:|---:|---:|---:|---|
| B | E | 296 | 7 | 5 | 0.667126933 | [0.610404486, 0.722366100] |
| B | E3 | 296 | 7 | 1 | 0.691954333 | [0.635382506, 0.747617988] |
| B | GCPA | 296 | 7 | 5 | 0.691370011 | [0.635359898, 0.745413520] |
| extension | GCPA / spaces_t2w_adc | 296 | 3 | 5 | 0.693290183 | [0.638845469, 0.747082389] |
| extension | LEARNED / center_RUMC | 792 | 7 | 5 | 0.564405590 | [0.528856384, 0.599122030] |
| extension | DISTILL / t2_teacher_distillation | 296 | 1 | 5 | 0.704153182 | [0.639991370, 0.766032632] |
| extension | MIL / attention_mil | 296 | 7 | 5 | 0.685528587 | [0.627961839, 0.741169184] |
| C | GCCA / t2w→hbv | 296 | 1 | 1 | 0.584412082 | [0.513104099, 0.657122438] |

All three 5,000 paired patient-block permutation p-values were independently reproduced: GPA 0.9062187562, E3 0.9686062787 and validation-selected EmbraceNet 0.0585882823. Holm-adjusted values are 1, 1 and 0.1757648470. The positive GCPA−EmbraceNet percentile bootstrap interval is not a Holm-significant superiority result. GCPA−GPA and GCPA−E3 confidence intervals span zero. These results support honest reporting of the tested effects rather than a blanket improvement claim.

The audit also recomputed 116 raw-B and source-C validation thresholds, checking the registered macro-seven validation sensitivity rule for B. The 252 negative-transfer rows use the exact singleton reference stored in the lock. Four actual GCPA image-noise point estimates were recomputed from saved degraded-image prediction arrays.

## Visibility and geometry evidence

| Incomplete fraction requested | Incomplete / 885 | Complete bags used for alignment | Observed T2W / HBV / ADC | Available T2W-HBV / T2W-ADC / HBV-ADC pairs |
|---|---:|---:|---|---|
| 0.3 | 266 | 619 | 744 / 768 / 747 | 668 / 658 / 667 |
| 0.6 | 531 | 354 | 616 / 618 / 620 | 443 / 442 / 438 |
| 0.9 | 796 | 89 | 481 / 476 / 498 | 214 / 229 / 216 |

Mask SHA256 values were independently regenerated with the fixed data seed and matched saved visibility records. Training labels and center codes do not choose the masks. Actual incomplete fractions are 266/885, 531/885 and 796/885 because bag counts are integers. Alignment uses complete bags; additional observed pairs are reported separately, not claimed as used complete triples.

The required trust diagnostic exists in actual selected metadata: geometry drift across five GCPA seeds ranges from 0.0427998301 to 0.0456461385 with trust, and 0.0497168574 to 0.0548809888 without trust. Effective ranks and mean feature norms are recorded per sequence. The final label-free diagnostics supplement now includes covariance/effective rank, norm/drift, within-sequence original→aligned linear CKA and six-direction patient retrieval. Its output hashes match its protocol; the human report’s three diagnostic-method rows match actual summaries. UMAP was not run and remains an optional illustration.

Two-space experiments have three states and average their two missing singleton states. Three-space experiments have seven states and average six missing states. A difference between those primary averages does not isolate the effect of adding a third sequence. Use common subset rows for that claim. Budget/noise/PCA/center curves retain the same seven-state universe; transfer figures are single-input target AUROC.

## Precision amendment and provenance

The reviewed post-test arithmetic amendment is committed. Its exact original metrics backup and before/after/prediction hashes verify. **96 cells across only Brier/log_loss changed**, with maximum absolute change **8.70483254367e-08**. Every other metric/metadata field in all 66 transfer rows is unchanged; original prediction CSV hash is unchanged. Extension metrics retain their native-array precision. This is a documented arithmetic reporting correction, not new selection or model evaluation.

All original reviewed source hashes and selected artifact digests remain valid after evaluation. The absence of recorded model changes supports the frozen-selection claim for this pipeline. Patient-level public-checkpoint pretraining overlap is unresolved; do not describe this as independent clinical validation.

## Completed supplements and retained measurement limits

The original cost report totals 2,443.1139947 seconds across the records it includes. Original core OOF duration was not recorded and is excluded; it is not inferred retrospectively. The completed supplementary ledger now covers **all 472 selected pipelines**: 30 B-core, 20 B-neural, 66 C and 356 extensions. Every source checkpoint/metadata hash was independently checked; all 20 neural counts match original fit metadata. Direct counts reproduced RAW 385 logistic parameters, GCPA 739,584 stored NN +385 logistic, CCA 129 logistic and O 4,615 logistic. Stored matrices, preprocessing statistics and current gradient flags are distinct from independent learned degrees of freedom.

Ten actual isolated post-test CPU2 replays are complete. Their measured process peaks range from **699,170,816 to 790,216,704 bytes**. Every original selected configuration and validation probability array matches exactly, with maximum probability difference 0, and no test patient was used. These representative seed-11 worker peaks include imports/data-loading baseline; they are not recovered original-run peaks for every condition or seed. Cached head latency measures all seven states together; the encoder microbenchmark uses one T2W five-slice bag. A per-sequence/per-state latency matrix was not measured. These limits are explicit scope disclosures, not pending requests to rerun the experimental suite.

The final user-facing report [experiment_results_2026-10-31.md](experiment_results_2026-10-31.md) is present. Its published numeric tables were independently checked against source CSVs: all 18 main methods, seven available subsets, seven primary transfer methods, three centers, four T2-only approaches and three representation diagnostic methods match at three-decimal precision. CKA is explicitly original→aligned within a sequence, so GPA’s value near 1 is explained by orthogonal invariance. Late balanced-loss execution and the precision amendment are disclosed. Original frozen plan/config retain historical status text; the final report and this audit supersede it without rewriting the locked files.

The balanced-loss prose item was completed under a separate reviewed exploratory supplement: seven new heads, 7 summary rows, 49 subset rows and 9 paired-effect rows with 5,000 draws. Independent point checks matched RAW/GPA/GCPA balanced AUROCs 0.6673858324 /0.6887090974 /0.6858054657. Its unweighted references match original main predictions exactly. Original confirmatory comparisons were not revised. Lluna was conditionally excluded before test on recorded licensing evidence.

Current apparent storage is **7,824,865,102 bytes for data+outputs**, or **8,654,593,509 bytes including the environment**, below 15 decimal GB. The verified preparation report records 1,476 patients ×15 images and no failed patients. Sparse levels do not guarantee lesion inclusion; physical resampling is not motion/distortion correction.

This audit wrote only its own documentation/JSON. It did not retrain, change locked code or alter metric sources. The requested execution and results delivery are verified complete; the retained interpretation and measurement limits above remain explicit. Source hashes, all scenario record counts and detailed check results are preserved in [experiment_completion_audit.json](experiment_completion_audit.json).
