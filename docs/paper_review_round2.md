# Independent paper-content remediation review, round 2

Date: 2026-10-31. **Gate: PASS for the reviewed paper mechanisms.**
`paper_content_max_score: 0` on the 0–10 issue-severity scale.

Current files were reopened for this review; the decision is not based on a
prior implementation snapshot. No clinical test metrics were computed.

## P1 closed

`medicalprohrust/experiments/fusion.py`, `_moments`, now divides squared
deviations by `(count - 1).clamp_min(1)`. The singleton numerator is exactly zero.
This implements the sample variance and singleton convention specified in
[HeMIS Section 2.1](https://arxiv.org/html/1607.05194).

`tests/test_fusion.py` now expects pair variance `(2, 4.5)` for vectors `(1,2)`
and `(3,5)`, while preserving zero singleton variance. Current
`docs/fusion_implementation.md` describes sample variance and the explicit
singleton convention. Current `docs/experiment_plan.md:135` records the corrected
divisor and the correction before diagnostic runs. The round-1 mechanism finding
is closed.

## New core transformation semantics

Reviewed current `medicalprohrust/experiments/core.py` and patient aggregation in
`data.py`, without expanding this into a general runner/provenance review:

- `CoreBundle.representation` actually calls the fitted alignment. The shared
  head receives arithmetic means over available aligned patient vectors through
  `LinearViews`; concatenation and subset-specific controls remain distinct.
- Patient aggregation averages the selected slice axis, yielding one vector per
  patient and sequence. The same geometry-only levels are shared across views.
- `TransferBundle` source and target methods use the corresponding fitted
  alignment output. For pairwise maps, target maps to source standardized
  coordinates. CCA uses the source/target canonical pair with consistent
  orientation, rather than using a reconstructed coordinate surrogate.
- `fit_transfer` trains and selects a logistic head using only source features
  and source-validation predictions. It does not compute target-validation AUROC.
  The runner fits alignment afresh in C instead of reusing B-selected heads.
- Hidden sequences are discarded before alignment transform. The review's
  synthetic NaN-sentinel probes confirmed prediction invariance to both hidden
  source and third sequence when predicting from the target, and confirmed
  source-feature invariance to both other sequences. This held for RAW,
  Procrustes, ridge, CCA, GCCA, GPA and GCPA. Alignment-backed source and target
  outputs also matched direct fitted-transform coordinates.
- Current OOF code refits alignment and probe scaling inside each training fold.
  Patient-level loss weights in classical shared heads remain one per patient.

These checks preserve the intended source-head transfer interpretation:
patient diagnoses are shared across sequences, so this is transfer of a head
trained on source representations, not savings in independent target labels.

## Executed checks

Added `tests/test_alignment_anisotropic.py`, which distinguishes the
[paper Appendix E inverse-singular-value GCCA map](https://arxiv.org/html/2602.06205v2)
from the exposed no-inverse author-code variant on anisotropically scaled,
held-out views. The paper variant aligns held-out views; the no-inverse control
does not. Only this new test file was added to implementation-related scope.

Executed current alignment, anisotropic GCCA and fusion tests: **30 passed**.
Ruff check of the new regression test passed. The additional transfer probes
used synthetic data and exercised actual source/target transformation and
availability behavior; their successful execution is not a clinical result.

## Scope retained

Round-1 verified alignment/fusion mechanisms and the explicitly disclosed
patient-level task and GCPA optimizer-budget adaptations remain the basis of this
gate. A separate execution review must still verify final resolved configuration,
artifact integrity, split/censoring behavior, complete planned analysis coverage
and freezing before test access. This review makes no clinical-performance or
pretraining-independence claim.
