# Independent project structure and runtime-contract review, round 3

Date: 2026-10-31. **Implementation gate: PASS.**
`project_structure_max_score: 0` on the 0–10 issue-severity scale (required <=3).
The accompanying JSON hashes, once sealed, define the exact reviewed snapshot.
No clinical test predictions or clinical test metrics were computed by this
reviewer. This gate certifies reviewed code/contracts, not completed clinical
execution or a positive scientific result.

## Scope and closed findings

Freshly reopened the final data, feature, classical, alignment/cache, core,
fusion, neural runner, extensions, primary runner, secondary report and image
quality modules, their execution/quality configurations and exposed CLIs.
The independent mathematical gate is recorded separately in
`docs/paper_review_round3.json`; its hashes must match before being merged.

Round-1 and round-2 mandatory findings are closed in the reviewed code:

- Selected classical models and validation predictions are checked against
  their recorded digests before restart, shared GCPA reuse and transfer reuse.
  OOF reuse checks its parent selection and cached model/fold identity.
- Train/validation rows, labels, splits, aggregation and verified extraction
  provenance participate in fitting identities. Neural preprocessing source is
  hashed with its model implementation. Full-cohort loading validates completed
  extraction, output/index/protocol/source hashes and actual imaging receipts.
- Calibration receipts bind fitted OOF values and files, selected models,
  cohort identity and calibration checkpoint bytes. Lock creation verifies them.
- The lock requires exact primary method/seed and transfer matrices, the full
  registered extension matrix and selected artifact hashes. It binds ordered
  patient metadata and feature modes; validation rejects later changes.
- The numeric independent review gates require current reviewed-file coverage.
  Test outputs have atomic writes and lock/cohort/digest receipts. The primary
  report requires the exact method and seed matrix before computing comparisons.

## Full-suite integration

The runtime covers the registered primary linear and literature fusion methods,
six directed source-head transfers, 36 extension scenarios and 356 selected
extension condition/seed identities. Runtime lock creation verifies completion;
the existence of this code review does not assert those fits have all completed.

Extension normalization excludes censored training inputs before fitting;
alignment uses remaining complete bags. Correspondence corruption affects only
map fitting, retaining true patient/diagnosis pairing for heads. Source-only
auxiliary/distillation inference discards foreign sequences. The teacher is
cross-fitted. Center-holdout comparator family/configuration selection now uses
source-center development patients rather than global validation labels.

Training OOF and validation sanity reports expose singleton/ensemble/concat
performance by center and feature variation. The negative-transfer reference
singleton is selected separately within each available subset on validation and
frozen before test. Reported effects use observed mean-of-seed metric differences
and shared patient bootstrap draws, without test selection of the reference.
The final standalone sanity path invokes the OOF cache validator before reading
its arrays. The actual saved sanity report was reopened: its training matrix is
`[885,3,384]`, all values are finite and all 384 coordinates vary in each sequence.
These are feature/train-validation checks, not clinical test results.

Secondary transfer/extension reports align exact patient IDs, check saved
predictions against evaluator metrics and use patient label/center stratification.
One-, three- and seven-state tasks use their own explicit subset definitions.
Stochastic summaries average individual-fit metrics, never seed predictions.
Primary comparisons use the registered Holm-adjusted patient-block permutation.

The image quality experiment adds prespecified Gaussian noise to valid HBV image
pixels, uses a within-patient scale, preserves other sequences and recomputes
frozen encoder features. Its protocol is bound before test, zero-noise extraction
must match the clean cache and original training calibrators/validation thresholds
are reused. The observed clean-relative point effect is distinct from bootstrap
CI draws. This is an artificial noise test, not new-scanner validation.

## Checks executed independently

- Current provenance, secondary-reporting, extension and quality suites:
  **35 passed**; three optional-xFormers availability warnings.
- Earlier focused classical/core/metrics/features/fusion review: **32 passed**.
- Original cache/metadata failures were reproduced synthetically; remediated
  corrupted-bundle reuse is rejected and changed training labels alter identity.
- Independent quality pixel probes verified alpha-zero identity, deterministic
  seeded noise, exact preservation of invalid support and the registered
  within-patient valid-pixel population-standard-deviation scale.
- The content-addressed unsupervised alignment cache binds input bytes, shape,
  dtype, options, implementation and versions; exclusive locking plus stored
  checkpoint hashes preserve identical-fit reuse without accepting diagnoses.

## Reporting limits

No remaining mandatory fix was identified in the reviewed snapshot. The final
sanity-path OOF validation closes the last low-severity robustness suggestion.

Cost output explicitly distinguishes cached-head inference from encoder work,
process cumulative RSS from isolated model memory, stored fitted state from
parameter degrees of freedom and recorded fit time from omitted core OOF time.
Unknown isolated model peaks are not invented. Public checkpoint patient-level
pretraining lists remain unavailable; this implementation gate does not establish
independent clinical validation or resolve overlap uncertainty.

No implementation source was edited by this reviewer, and running feature
extraction/training jobs were not interrupted.
