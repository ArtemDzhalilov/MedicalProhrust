# Experiment execution and implementation mapping

Status: implementation in progress, no diagnostic test results yet.
The controlling specification is `docs/experiment_plan.md` and
`configs/experiment_suite.json`; preparation reports establish the actual cohort.

## Contracts and placement

| Concept | Evidence/reference | Owner/action | Verification |
|---|---|---|---|
| frozen per-sequence extraction | existing ProViCNet wrappers | reuse wrappers; `experiments/features.py`, extraction CLI | exact wrapper parity, source/checkpoint hashes, no labels in feature arrays |
| train-only linear preprocessing and universe maps | paper 2602.06205v2, official source audit | new `experiments/alignment.py` | rotated synthetic spaces, held-out transform, orthogonality, noncollapse |
| shared residual consensus correction and trust hinge | paper Appendix D; author config audit | adapt in alignment module with disclosed cohort optimizer budget | initialization, trust activation, no labels, fixed consensus, shared corrector |
| multiset shared-basis GCCA | paper Appendix E | feature-side out-of-sample maps | inverse singular values, finite retained rank, held-out projections |
| mean/probability/stacking/concat baselines | locked project plan | new `experiments/classical.py` | no in-sample stacking, patient folds, missing-feature invariance |
| HeMIS/EmbraceNet/SFusion and modality dropout | primary papers, separate baseline audit | new `experiments/fusion.py` | unavailable-input sentinel tests, native mechanism coverage, training step |
| patient-block evaluation | locked project plan | new `experiments/metrics.py` | tie-aware AUROC, bootstrap blocks, fixed threshold, seed metric averaging |
| selection and execution | project train/val/test manifests | runner module plus thin scripts | separate select/evaluate stages; config+source lock, no test tuning |

No diagnostic labels, masks, identifiers or center codes enter the alignment API.
Same-patient multi-subset observations retain total patient weight one.
GCPA is a shared nonlinear correction; orthogonal inverse claims apply to GPA only.
Core feature extraction and scientific methods belong in the package, not CLI.
Reviewer gates must pass (paper semantics first, project/runtime second) before
claiming final validation/completion. The user explicitly permits subagents.

## Mandatory coverage still open at start

Full-cohort extraction, classical and literature baseline training, all seven
subsets, source-only head transfer, train-only auxiliary sequences, predeclared
ablations, calibration, patient confidence intervals, efficiency reports and
independent reviewer gates remain to be executed. Conditional Lluna inclusion
requires license audit before any test evaluation. No unknown result is marked
successful by intent or by a passing synthetic test.
