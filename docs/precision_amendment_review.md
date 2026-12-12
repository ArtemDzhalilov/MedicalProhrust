# Independent post-test metric precision amendment review

Date: 2026-10-31. **PASS; amendment issue maximum 0/10.**

Reviewed the final `scripts/reconcile_metric_precision.py` and
`tests/test_metric_precision_reconciliation.py`. This approval covers the narrow
arithmetic amendment implemented by that script. It does not retroactively change
the pretest protocol, select a model or authorize changes to predictions.

The transfer reporter reconstructs CSV probabilities as float64. Its source
evaluator can produce float32 losses. The script requires every changed row to
have exactly float32-representable probabilities and reproduce **both** original
stored Brier/log-loss values through the original float32 arithmetic to 1e-12.
It then recomputes those two derived losses in the unchanged CSV consumer's
float64 precision. Each difference must also remain <=1e-6. AUROC, AUPRC,
sensitivity, specificity and the fixed source-validation threshold must agree
to 1e-12; unrelated small loss errors are rejected.

All method/direction/seed/patient rows, diagnoses and thresholds are checked
against the current locked selection. Extension metrics are validated using
their original saved-array dtype and left unchanged; this preserves float32 MIL
producer/consumer agreement. No original probability file or array is rewritten.

Before mutation the script validates the global lock, snapshots input CSV bytes,
validates the whole requested matrix and checks that source hashes still match.
It preserves the exact original transfer metrics in a separate backup and records
original/reconciled/prediction/script/lock hashes in a prepared journal. The
replacement is atomic, the journal is marked committed and reruns verify the
recorded state. Conflicting backups, sources or committed results fail closed.

Executed independently: **4 tests passed**, including genuine float32 loss
reproduction, unchanged ranking/threshold/input values, duplicate/label rejection
and rejection of an artificial unrelated +5e-7 Brier change. Ruff passed. The
initial weaker magnitude-only guard was demonstrated to accept that artificial
error; the final cause-specific guard closes that finding.

Fresh verification confirmed all originally reviewed implementation hashes and
the original review-gate record still match the pretest lock. The locked package,
selected models, original review gates and pretest lock were not edited. This
review did not execute the amendment or recalculate actual clinical outputs;
execution must still pass its complete per-row arithmetic guards.

The exact approved hashes and original lock identity are in
`docs/precision_amendment_review.json`. Any later script change requires review
before use. The resulting amendment journal is a dated **post-test arithmetic
provenance record**, not an extension of the original pretest selection.
