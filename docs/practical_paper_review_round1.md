# Independent practical paper-content review, round 1

Date: 2026-11-11. Status: **PASS for onboarding only; full campaign pending**.
Maximum issue severity: **0/10**. Full campaign execution is not approved by this
partial review. Exact reviewed SHA256 values are in the companion JSON.

The original paper [Section 4.2.2 and Appendix A.2](https://arxiv.org/html/2602.06205v2#A2)
adds a new model with one fitted orthogonal map while keeping the previous maps
fixed. This review checks that transferable mechanism, not reproduction of the
paper's CIFAR experiment or its directed-transfer aggregate.

`fit_new` computes an observed-old consensus in the existing coordinates and fits
`SVD(new.T @ reference)` with the correct row-vector orientation
(`onboarding.py:239-268`, original `_orthogonal`, `alignment.py:36-38`). Because the
reference is fixed, fitting to its mean is equivalent to fitting the sum of squared
distances to each available old space, up to a constant for equal observed counts.
Mixed-one-old anchors use each actual observed old coordinate; they do not require
an unavailable complete consensus (`onboarding.py:190-224`). Every anchor is equally
weighted. Complete versus mixed acquisition has one versus two old scans per anchor.

The original scaler, PCA and rotations are source-only and immutable under addition
(`onboarding.py:136-186`); target preprocessing only receives the passed anchors
(`onboarding.py:229-268`). The module accepts no labels or heads. Thus label-free
fitting is established for this numerical API, while correct patient/label/head
wiring remains the runner's separate responsibility.

Reduced PCA, anchor-only target standardization, mixed-old availability and ridge
are explicitly identified as project adaptations (`onboarding_mapping.md:29-40`).
The reduced target rank restriction K<=n-1 is enforced (`onboarding.py:237-238`),
and full-dimensional covariance rank/nullity is exposed (`onboarding.py:269-305`).
Orthogonality preserves distances in the chosen standardized coordinate space;
PCA reduction and per-coordinate scaling do not imply an isometry of raw encoder
features. Different predeclared K conditions legitimately have different source
universes and heads (`onboarding_mapping.md:35-36`); this must remain explicit in
results comparing n=5 to n>=10. The single-old-space case is a native reference,
not a fabricated multiway construction (`onboarding_mapping.md:53-55`).

The ridge dual solve implements average squared error plus alpha times squared
Frobenius norm, with anchor-only intercept (`onboarding.py:246-255`). It is a
nonorthogonal control and must not be presented as the paper's GPA-ADD.

Independent execution: `.venv/bin/python -m pytest -q tests/test_onboarding.py`
returned **12 passed**. These are synthetic mechanism tests, including held-out
orthogonal recovery, missing-value masking and frozen-state checks. No classifier
training or clinical evaluation was performed by this reviewer.

At review time `practical/runner.py` and
`docs/practical_experiments_protocol.md` were absent. In addition, secondary K=16
registration is explicitly unresolved (`configs/practical_experiments.json:13-18`).
The full gate requires runner/protocol review of unchanged old heads, adapter reuse
across endpoint heads, all fit-set and comparator budgets, H3 fixed/refit semantics,
uncertainty, and a complete signed source freeze before new test evaluation.
