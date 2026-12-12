# Balanced-loss supplemental ablation

**Implemented after the primary test was opened.** Balanced loss was named in
the original experiment plan, section 9, but its implementation was missing from
the completed primary suite. This exploratory supplemental completion does not
modify the original primary methods, comparisons, pretest lock or test results.
It must not be described as globally implemented or locked before primary test access.

`scripts/run_balanced_loss_ablation.py` owns the separate select/evaluate/report
lifecycle. No reviewed package file, encoder, feature cache, alignment or original
head is changed. Only supplemental output under `outputs/experiments/balanced_loss`
is written. Before **any real-cohort stage**, an independent reviewer must issue
`status: PASS` and bind the exact script SHA256 in `reviewed_sha256`.

The ablation fits a shared `LogisticRegression(class_weight="balanced")` head on
the frozen original RAW, GPA and five-seed GCPA representations. Each of the seven
nonempty sequence subsets carries weight 1/7 within its patient. Class weights
are `N_train/(2*N_train_class)` using training diagnoses only; expanding every
patient to seven rows preserves these ratios. The original C grid
0.001/0.01/0.1/1/10 is selected by validation Mean-Missing AUROC, breaking ties
toward smaller C. A single threshold per fit is locked from validation at
macro-seven sensitivity at least 0.90. No alignment is refit or adapted.

Comparison uses the signed frozen original unweighted head for the same method,
representation and seed. The signed original E1 remains an **unweighted contextual
reference**. No balanced E1 is fitted; the shared-head loss change is the defined
supplemental comparison. All original bundles and selection receipts must match
the original lock, and original package/configuration hashes must remain unchanged.

Selection reads training and validation labels only. It writes heads, validation
probabilities, trials, selected C, training class counts/weights and thresholds,
then seals `supplemental_pretest_lock.json`. This new lock contains the original
pretest-lock SHA256, source-plan SHA256, exact script SHA256, independent-review
SHA256 and every supplemental selected-head/receipt/prediction hash. It is a lock
before these **new supplemental predictions**, not a replacement for the primary
lock. Evaluation validates all of this before accessing test-model predictions.

```bash
.venv/bin/python -m scripts.run_balanced_loss_ablation --stage select \
  --review-json <independent-supplemental-review.json>
.venv/bin/python -m scripts.run_balanced_loss_ablation --stage evaluate \
  --review-json <independent-supplemental-review.json>
.venv/bin/python -m scripts.run_balanced_loss_ablation --stage report \
  --review-json <independent-supplemental-review.json>
```

The report uses the canonical existing `binary_metrics`, including the saved
validation thresholds. It shows seed-specific predictions, mean fit-specific
metrics, seed SD, subset AUROC/AUPRC/Brier/log loss/sensitivity/specificity and
95% intervals. It never averages seed probabilities into an extra ensemble.
Paired balanced-minus-unweighted point estimates are observed differences of
mean fit-specific metrics. Their intervals use the same 5000 patient resamples
within label/center strata, preserving each patient's entire seed/subset block.
These exploratory intervals do not alter the original Holm-adjusted comparisons.

Outputs: `selection/`, `supplemental_pretest_lock.json`, `predictions/`,
`summary.json`, `subset_metrics.csv`, `paired_deltas.csv`, and `report.md`.
The implementation tests use synthetic bags and temporary signed fixtures;
passing tests establish no additional clinical result. The real-cohort stages
must be run separately after independent source review.
