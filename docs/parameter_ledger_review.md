# Independent parameter-ledger structure review

**PASS. Maximum severity: 0/10.** Reviewed at 2026-10-31 14:48:14 UTC,
before actual ledger execution. Only `--self-check` was executed by the reviewer.
Its exact NN/LR/map/stat accounting, shared-reference deduplication, frozen flags,
protected filename and symlink checks all passed; it reads no clinical artifacts.

Approved script: `scripts/report_all_parameter_counts.py`, SHA256
`c9c66c2602556768156ba7114e8645568bd60186c94485ef980a5b427cf27783`.

The source enumerates the required 30 B-core, 20 B-neural, 66 transfer and 356
extension selected pipelines, refusing any different section counts. Native
CoreBundle, TransferBundle, ExtensionBundle, MILBundle, Alignment, PairwiseMapping,
probe/head wrappers and neural checkpoint loader were inspected for stored state
placement. NN parameters/buffers and logistic coefficients/intercepts are counted
separately from alignment/PCA/CCA scalar map entries and normalization statistics.
Stored map entries are explicitly not degrees of freedom. Shared object/parameter
references are deduplicated within each pipeline, without treating shared files
across pipelines as independent models. The ledger excludes image encoders and
discarded training teachers, and separates stored inactive parameters from current
`requires_grad` parameters.

Each output row binds its selected metadata and checkpoint hashes. The global
lock validates before object loading and again before writing; checkpoint loading
also verifies the neural metadata binding. There is no fitting, inference or
clinical-metric computation. Output filenames and directory are fixed in the
CLI path, and symlink targets/temporary paths are rejected. No custom destination
is exposed by the CLI. No source, model or lock was changed during review.

This is source approval for a derived stored-state ledger. It does not assert
that the 472-row ledger has already run or that stored entries measure model
complexity, independently identifiable parameters or clinical performance.
