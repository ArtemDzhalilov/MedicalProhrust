# Independent isolated-memory replay review

Date: 2026-10-31. **PASS for the default supplemental invocation; maximum issue
severity 2/10.** Exact source hash and approved output paths are in the JSON.

Reviewed `scripts/benchmark_selected_memory.py` in full. This approval covers
`python -m scripts.benchmark_selected_memory` using its default report path and
internally generated worker paths. Custom `--output` or direct hidden-worker
destinations outside those paths are outside this review's approved scope.

The replay starts a fresh CPU worker for each of ten declared model families,
uses two Torch/BLAS threads, original seed 11, the fixed train/validation patients
and original selected settings. RAW/GPA/GCPA/F1 outer alignment is freshly fit;
E3 recomputes its probe OOF folds without disk cache. Neural families replay only
their selected configuration with original validation early stopping. Original
classical C-grid replay must recover the original selected C. No test feature
slice, test label or clinical prediction is used for fitting or comparison.

Original source and selected artifacts are hash-validated before and after the
parent run. Validation prediction agreement is separately reported with explicit
tolerances. No clinical checkpoint, selection or result is replaced. A failed
configuration comparison cannot be reported as a measured successful replay.

Darwin/Linux `ru_maxrss` units are handled explicitly. Worker high-water RSS,
baseline current/high-water RSS, additional high-water above baseline and elapsed
fit/validation time are distinguished. The parent additionally samples worker
RSS every 0.25 seconds and terminates on the declared 25-decimal-GB budget or
timeout. This is a watchdog, not a hard address-space allocation limit.

The script explicitly identifies measurements as **post-test isolated replays**,
not recovered original-run peaks. Imported libraries and feature-loading baseline
can dominate small heads. The ten-family seed-11 replay is not memory telemetry
for every original C/extension condition or all five stochastic seeds.

Executed the source self-check: Darwin/Linux RSS conversions and the unique
ten-family matrix passed; no model fit or clinical artifact was accessed by that
check. The replay itself remains pending at review time.

Residual 2/10: arbitrary custom output arguments are not constrained by the
script. The approved default report and its sibling `memory_benchmark_runs`
directory are supplemental locations and do not coincide with any original
locked artifact. This review therefore approves only those concrete paths;
generic custom-output use requires a path guard or a separately scoped review.
The original pretest lock and review gates remain unchanged.
