# Independent paper-content review, round 1

Date: 2026-10-31. Scope: existing alignment, fusion, classical heads, feature-cache
and metric modules; no runner implementation or clinical test evaluation reviewed.
Core implementations were not modified by this review.

**Gate: changes required. `paper_content_max_score: 7` (severity scale 0–10).**

## Finding P1 — HeMIS uses the wrong variance estimator (7/10)

Locations: `medicalprohrust/experiments/fusion.py:112`,
`tests/test_fusion.py:54–57`, `docs/fusion_implementation.md:14,23`,
`docs/experiment_plan.md` HeMIS singleton/correction statement.

[HeMIS, Section 2.1](https://arxiv.org/html/1607.05194) explicitly divides the
sum of squared deviations by **|K|−1**, defining the variance to be zero for
one available modality. The implementation divides by |K|. The test and
documentation preserve this population estimator rather than detecting the
paper discrepancy. For projected values (1,2) and (3,5), the implemented variance
is (1,2.25), while the paper variance is (2,4.5).

This changes scaling with availability: the correction factor is 2 for pairs
and 1.5 for triples, so a single global head rescaling cannot remove it across
subsets. Frozen-vector classification and a smaller head are documented task
adaptations; this estimator change is a separate mechanism deviation.

Remediation: divide by `(count - 1).clamp_min(1)` with singleton zero retained;
test pair, triple and singleton cases; replace population/correction=0 wording
with the paper estimator and its explicit singleton convention. If population
variance is deliberately retained, identify it as an extra local adaptation and
include the paper estimator as the primary HeMIS comparator before test access.

## Verified alignment scope

Compared against [Multi-way Representation Alignment v2, Sections 3.2–3.4 and
Appendices D/E](https://arxiv.org/html/2602.06205v2) and the pinned local MIT
reference snapshots:

- Standardization/PCA/maps fit only rows passed to `fit`; held-out transform
  reuses those states. APIs accept no diagnosis labels.
- GPA alternates orthogonal Procrustes maps and their arithmetic consensus.
  Orthogonality preserves distances in preprocessed coordinates. Initialization
  differs from the author code and is disclosed.
- GCPA uses a shared, gated, near-identity residual MLP, fixed normalized GPA
  consensus targets, cosine agreement and the hinged cosine-drift trust penalty.
  Training-view sharing, fixed-target construction and inference correction match.
- GCCA implements the Appendix E block matrix, smallest eigenvectors and
  `V Sigma^-1 Phi` feature maps. The author-code `V Phi` omission is exposed as
  an explicit alternative. Numerical rank truncation/rejection is sound.
- The 200 patient epochs/256 batch schedule is a disclosed cohort adaptation;
  it is not an original benchmark optimizer-budget reproduction. Internal
  correction validation belongs to training patients. GCPA is not isometric.

The three local reference SHA256 values match those printed in
`docs/alignment_implementation.md`.

## Verified fusion scope

[EmbraceNet, Sections 3.1–4.2](https://arxiv.org/html/1904.09078): local docking
uses ReLU; each coordinate independently selects a categorical modality; observed
branches receive renormalized probabilities. Averaging probabilities across 32
inference draws is a disclosed local evaluation choice.

[SFusion, Sections 2.2–2.3](https://arxiv.org/html/2208.12776v2): eight pre-LN
attention/FFN blocks extract correlations, coordinatewise modal softmax generates
weights, and those weights multiply original projected vectors. The patient-token
adaptation retains these mechanisms. Padding keys and modal scores are masked;
singleton fusion is the original projected vector. One token per sequence and
the absence of spatial processing are disclosed task adaptations.

Whole-sequence removal in concat-MLP is present through enumeration of nonempty
subsets. This is an explicitly adapted ModDrop-style control, not a claim to
reproduce the original curriculum or gesture model. Fusion loss weights each
patient equally over its feasible subsets. Missing-input prediction and gradient
invariance are tested for every neural kind. No weaker mean-only surrogate is
silently named HeMIS, EmbraceNet or SFusion.

## Independent numerical and test evidence

- Executed `pytest -q tests/test_alignment.py tests/test_fusion.py`: **28 passed**.
  These passes do not resolve P1: the HeMIS test encodes the discrepancy.
- Executed `pytest -q tests/test_experiment_metrics.py
  tests/test_classical_experiments.py tests/test_features.py`: **13 passed**,
  including local checkpoint/image extraction parity; three optional xFormers
  availability warnings. Total focused tests: **41 passed**.
- Additional synthetic full-rank, anisotropically scaled views: held-out GCCA
  paper-formula cross-view maximum error **0.0** after float32 output; exposed
  no-inverse author-code variant error **7.973243713378906**. The existing
  rotation-only GCCA fixture does not itself distinguish these formulas because
  its views share singular values. Add this anisotropic regression fixture.
- SFusion two observed tokens with a masked third versus physically removing
  that token before every attention layer: maximum fused-feature error
  **1.1920928955078125e-07**, consistent with float32 arithmetic.
- Inspected classical heads: masked means/concatenation, probability ensembles,
  and stacking exclude unavailable values from their final prediction features;
  OOF probe fitting refits normalization and heads per training fold.
- Inspected metrics: tie-aware rank metrics, patient-block resampling,
  averaging metrics across seeds, a global validation threshold, block swaps
  and Holm adjustment follow the registered suite. Feature extraction passes
  images, geometric validity and positions to frozen encoders; labels remain
  separate metadata.

## Limits of this gate

The runner must independently establish that supplied fit rows are training-only,
OOF transformations are refitted, incomplete bags are censored before fitting,
source-only transfer selection never uses target AUROC, resolved settings are
persisted, and the test matrix is frozen before opening test results. These are
caller responsibilities and cannot be established from the reviewed module APIs.
This review establishes no clinical performance, pretraining independence or
data-preparation verification beyond the code inspection stated above.
