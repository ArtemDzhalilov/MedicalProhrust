# Independent project structure and runtime-contract review, round 1

Date: 2026-10-31. **Gate: FAIL / changes required before diagnostic test access.**
`project_structure_max_score: 7` (0–10 issue severity; required maximum <=3).

Reopened `AGENTS.md`, the plan, machine-readable suite and round-2 paper review.
The paper mechanism gate remains PASS; this review concerns execution contracts.
Reviewed current feature, data, alignment, classical, core, fusion, neural-runner,
metrics and extraction/neural CLI code and their relevant tests. No patient test
predictions or clinical test metrics were computed. The new global main runner
and extensions were still under construction and require a subsequent review.

## R1 — stale or corrupt classical artifacts are accepted on restart (7/10)

`medicalprohrust/experiments/core.py:212-221` accepts a core result when its
fingerprint matches and two files exist. It does not verify the recorded
`bundle_sha256`; validation predictions have no recorded checksum. Related
GCPA variants load a shared alignment at lines 226-228 without validating the
source selection and artifact identity. Transfer restart at lines 367-370 only
checks the fingerprint, and accepts missing/corrupt model or prediction files.

`compute_core_oof`, lines 259-261, returns any existing OOF array before even
opening the selection record or checking its fingerprint. Fold models at lines
273-275 are reused without a source/fold/patient-membership fingerprint or digest.
This can silently supply invalid calibration inputs or falsely report a complete
selection. The global lock must not bless newly hashed stale artifacts.

Synthetic reproduction executed in a temporary directory: trained a small RAW
bundle; replaced `bundle.joblib` with the bytes `BROKEN` and the validation array
with constant predictions; restart printed `Resume RAW/11` and succeeded. Then
saved an OOF array `[[-99.0]]` and replaced selection metadata with `{}`;
`compute_core_oof` returned `[[-99.0]]` successfully.

Mandatory fix: validate bundle and prediction hashes on every reuse; persist and
validate OOF shape, finiteness, probabilities, ordered held-out patient IDs, fold
membership, parent selection hash and fold model hashes. Reject missing or
changed artifacts before reuse, including shared GCPA alignments and transfers.

## R2 — classical fingerprint omits fitted cohort identity (7/10)

`core.py:191-196` fingerprints feature bytes, implementation and suite only.
The separately stored patient index controls row membership and diagnoses, but
its ordered IDs, train/validation assignments and labels are absent. Changing a
training label or split while retaining identical feature bytes yields the same
fingerprint, so `run_core_selection` and transfer selection reuse models fitted
under different training contracts. Ordered IDs and split labels also matter for
OOF calibration. The full-cohort loader checks against the current manifest, but
does not prevent both current metadata files from changing since selection.

Synthetic reproduction: two `Cohort` instances with identical feature identity
and one changed training label produced equal `core_fingerprint` values.

Mandatory fix: fingerprint the actual ordered fitted train and validation row
IDs, assignments and labels, plus pooling/levels and resolved alignment/head
settings. Include current manifest/index provenance. Test metadata should be
bound separately at lock/evaluation, without using test outcomes for selection.

## R3 — neural implementation identity excludes executed preprocessing (5/10)

`neural_runner.py:29-31` hashes only itself and `fusion.py`. However selection,
OOF and evaluation call `Cohort.patient_features` from `data.py` (e.g. line 169).
Changing that aggregation changes inference inputs while retaining the neural
implementation hash. Neither `predict_neural_bundle` nor the standalone neural
evaluation CLI binds that executed module to the selection artifact. A future
global lock may bind more code, but standalone exposed lifecycle needs the same
contract or an explicit shared validated contract.

Mandatory fix: bind all executed feature aggregation/loading/preprocessing code
and the resolved protocol to the neural selection and verify those identities
before inference and OOF reuse. Record runtime library versions for reproducibility.

## R4 — feature consumer does not verify extraction provenance (5/10)

`data.py:72-93` checks feature shape, finiteness and IDs against the manifest,
then hashes whatever feature file it just read. It does not validate the
`verification_report.json` output digest, index digest, protocol/source digests
or full-cohort completion flag emitted by `features.py`. Consequently a finite
modified cache or another extraction protocol with matching IDs is accepted as
the intended frozen representation. The extraction writer itself has extensive
source/checkpoint provenance; the gap is the consuming contract.

Mandatory fix: validate the completed extraction receipt and its linked output,
index, protocol and source hashes before full-cohort selection. Include that
verified identity in the run fingerprint and pretest lock. Keep a deliberately
separate lightweight synthetic-cohort path for tests.

## Positive findings and scope

- Classical E3 refits alignment and probe scaling per training fold. Source-head
  transfer selects its logistic regularization and threshold from source
  validation only. No target-validation metric is computed there.
- Per-patient subset loss weights sum to one. Learned fusion preprocessing fits
  train rows; neural fixed-epoch OOF fits train subsets and refits their scalers.
- `locked_threshold` pools equally sized positive-patient subset predictions,
  implementing the registered macro-seven sensitivity rule. Patient-stratified
  bootstrap retains all subsets and seeds, averaging seed metrics. Paired
  permutation swaps complete patient prediction blocks and Holm is implemented.
- Current suite coverage and final immutable selection/lock/evaluate/report
  boundary remain pending review of the new main runner and extensions.

No implementation source was edited by this reviewer, and the running encoder
feature extraction was not interrupted or modified.

Executed existing synthetic/unit suites: `test_classical_experiments.py`,
`test_core_pipelines.py`, `test_experiment_metrics.py`, `test_features.py` and
`test_fusion.py`: **32 passed**, 3 optional-xFormers warnings. These passing
tests do not cover the restart/provenance failures reproduced above.
