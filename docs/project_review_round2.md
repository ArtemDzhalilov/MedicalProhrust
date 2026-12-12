# Independent project structure and runtime-contract review, round 2

Date: 2026-10-31. **Gate: FAIL pending global lifecycle remediation.**
`project_structure_max_score: 7` (0–10; required maximum <=3).

Freshly reopened current `data.py`, `core.py`, `neural_runner.py`, `runner.py`,
the new `scripts/run_experiments.py`, protocol and tests. The separate extension
module and resolved execution configuration did not exist at this snapshot.
No clinical fits, test predictions or diagnostic test metrics were run.

## Round-1 remediation

R1's classical selected-artifact checks now verify recorded bundle and validation
prediction hashes, including transfers/shared GCPA maps. OOF verifies the parent
selection before cache reuse and persists fold identities and model hashes.
Synthetic reproduction now rejects the corrupted bundle that round 1 accepted.

R2 now binds actual ordered train/validation rows, aggregation, extraction
provenance and source code. A changed training label now changes the fingerprint.
R3 now includes `data.py` in neural implementation identity and provenance/runtime
versions in its selection fingerprint. R4 now verifies extraction completion,
feature/index/protocol/source identities, acquisition receipts and pinned encoder
manifest before full-cohort loading. These substantive fixes close the original
findings for ordinary selection reuse.

## G1 — calibration reuse has no training contract (7/10)

`runner.py:65-84`: an existing `calibration.joblib` is accepted on existence alone.
The core path skips OOF/selection validation entirely; neural OOF is recomputed or
validated, but the calibrator still has no link to it. `create_lock` only requires
the calibration file to exist, then hashes its current bytes. A stale calibrator
can thus be newly frozen under another fit and predictions.

Executed synthetic reproduction: created `selection.json` containing `{}` and a
calibrator containing bytes `BROKEN`; `prepare_calibration(..., neural=False)`
succeeded and preserved the invalid calibrator.

Mandatory fix: persist and validate calibration provenance including selected
model, OOF prediction/manifest, ordered train IDs/labels, calibrator settings and
artifact hashes. Validate that contract at reuse and lock creation.

## G2 — creating a lock blesses unvalidated selection artifacts (7/10)

`runner.py:120-129` hashes core selection metadata without `verify_selected` or
the current `core_fingerprint`. Lines 142-144 require only 66 transfer selection
files; they do not require the exact registered method/direction/seed set or
verify selected artifacts. The broad artifact hashing at lines 164-168 records
whatever exists at lock time. Corruption before locking can therefore be blessed
even when it conflicts with the original selection record.

Mandatory fix: require the exact expected core/neural/transfer identities and
seeds; verify their recorded hashes, current fit provenance and calibrators
before locking. Validate complete finite probability arrays and expected
patient/seed/subset dimensions. Do not use a file count as suite coverage proof.

## G3 — lock validation does not bind patient metadata (7/10)

`runner.py:188-197` compares feature bytes, package code and selected artifact
bytes only. Labels, row order, split assignments, center strata and extraction
receipt identity are absent from the lock contract. Those inputs control test
membership, clinical thresholds and reported statistics.

Executed synthetic reproduction: constructed a lock under one cohort, changed a
patient label while retaining feature identity, and `validate_lock` accepted it.

Mandatory fix: bind the actual ordered cohort/index, split assignments, labels,
centers and verified provenance; validate them at lock reuse, evaluation and
report. Test labels are integrity metadata, never selection outcomes.

## G4 — pretest review gate is existence-only (7/10; author-known pending)

`runner.py:145-148` accepts a review file even when its numeric gate is FAIL.
It does not establish that either review covers the current code. Require both
numeric scores <=3 and a reviewed-file hash mapping matching current applicable
files, and include those review records in lock provenance. This report's
existence must not authorize test evaluation.

## G5 — result resume/report lacks lock provenance (7/10; author-known pending)

`evaluate` skips existing result NPZ files on existence alone. `report` glob-loads
all result NPZ files without checking their embedded lock identity, expected
method/seed set, ordered patient identity or content hashes. Old partial outputs
can be combined with a new lock. Require exact locked result membership and
verified prediction manifests on resume/report; write results atomically.

## Remaining coverage gate

The new lifecycle correctly separates selection, cross-fitted calibration,
pretest locking, evaluation and reporting. It preserves the registered
validation-only learned comparator choice and mean-across-seed metric summaries.
Full-suite coverage, diagnostic/cost reports and secondary/ablation execution
must be reviewed after the separate extension implementation and resolved
execution configuration arrive. At this snapshot `package_hashes` silently skips
the referenced absent `configs/experiment_execution.json`.

No implementation source was edited by this reviewer; feature extraction was
not modified or interrupted. A PASS JSON with reviewed hashes will be issued
only after reopening and verifying the remediated final files.
