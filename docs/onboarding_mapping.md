# Frozen-universe onboarding: mapping and invariants

Status: implementation and local numerical tests complete; independent paper-content
review remains pending. No diagnostic campaign has been run by this module. The
reviewed original experiment modules are reused without edits.

## Method and placement

Source mechanism: incremental model addition in [Multi-way Representation
Alignment, v2, Section 4.2.2 and Appendix A.2](https://arxiv.org/html/2602.06205v2).
A pre-existing orthogonal universe is frozen. Only the new space's map is fitted
to reference coordinates of paired anchors; previous maps and classification
heads are not refitted. `medicalprohrust/practical/onboarding.py` owns this feature-only
operation; the campaign runner owns patient partitions, labels and frozen heads.

| Concept / invariant | Local owner and action | Required check |
|---|---|---|
| Fit old spaces on source patients | Existing `Alignment('GPA')`, reused for M>=2 | No new-space features in `fit_base` |
| Freeze original universe | `FrozenUniverse` immutable state digest | Same scaler/PCA/rotations before/after addition |
| Anchor reference in that universe | Mean of available old-view coordinates | Each anchor has >=1 observed old view |
| Add only new orthogonal map | Existing `_orthogonal`, reused | All target fitting sees only passed anchor rows |
| Small-anchor preprocessing | Anchor-only target scaler/PCA | No target pool/validation/test statistics |
| Reduced-rank onboarding | Source-only base PCA and anchor-only new PCA | K fixed before fitting base; K <= anchors-1 |
| Ridge onboarding | New standardized target to frozen K common coordinates | Fixed alpha=1, no target-label tuning |
| Existing predictive heads | Runner-owned, outside fitting API | No labels accepted by onboarding methods |
| Missing old-view anchor observations | Mask before transformation/reference | Hidden values never affect fit/output |
| Held-out inference/checkpoints | New feature transform, pickle/joblib | Serialization preserves parameters/digests |

Few-shot budgets (5/10/20/50), K=min(8,n-1), anchor-only target preprocessing,
mixed-old-view anchors, and ridge are **project adaptations** of frozen-universe
addition, not claimed paper experiments. Full 384-D GPA_ADD_FULL retains the paper's
orthogonal family but has underdetermined null-space rotations for few anchors;
report covariance rank/nullity rather than pretending 10 anchors identify 384 axes.

The base and heads may differ across explicitly predeclared K conditions. For each
condition they are fitted first on the same source patients and remain frozen.
Old-space scaling/PCA never uses the separate anchor pool. New-space scaling/PCA
uses only the selected n new-space anchor vectors. Source/anchor patient disjointness
is checked by `practical.data`/the runner; a feature-only numerical API cannot infer
patient identity from arbitrary arrays.

The numerical implementation is complete in `medicalprohrust/practical/onboarding.py`.
`tests/test_onboarding.py`: **23 tests passed**; Ruff check/format passed. Tests cover
held-out orthogonal recovery, source-state immutability including mutation detection,
anchor-only target statistics/PCA, exact ridge objective, mixed-view hidden-value
invariance, explicit n=5 rank policy, one-space native reference, label-free API and
pickle serialization. Remaining gates: independent paper-content review, campaign
wiring, signed source freeze and clinical metrics. These belong to the parent task;
this document does not claim them complete.

## One-old-space case and API

For M=1, source scaling and optional PCA define the native reference directly,
with an identity orientation. The weak model is **not duplicated** to manufacture
multiple spaces. For M>=2, fit the existing GPA implementation on source rows.

```python
base = FrozenUniverse("GPA_ADD", dimension=min(8, n_anchors - 1))
base.fit_base(old_source_features)                 # [N_source,M,D]
source_reference = base.common_old_mean(old_source_features)  # [N_source,K]
# Classification heads are fitted externally and frozen here.
base.fit_new(new_anchor_features, old_anchor_features, old_available)
prediction_inputs = base.transform_new(new_test_features)    # [N_test,K]
assert base.assert_base_unchanged()
```

`transform_old` returns `[N,M,K]` (zeros for explicitly unavailable old views).
`common_old_mean` returns the average of observed old coordinates. Both are pure
transformations. `fit_base` and `fit_new` each run once per object; to share an
unfitted-target base across repeat budgets, deepcopy it before `fit_new`.
`diagnostics` includes source/anchor counts, total observed scans, scaler/PCA/map
hashes, rank/nullity and source-immutability assertions. `base_state_digest_` and
`adapter_state_digest_` survive local pickle/joblib checkpointing.

Reduced GPA_ADD intentionally raises if K>n-1 or anchor PCA has fewer varying
directions than K. Under the min-policy, n=5 uses K=4, n>=10 uses K=8. Nothing is
silently padded using unobserved target data. Full-dimensional GPA_ADD_FULL remains
a separately labelled underidentified reference when n << D. RIDGE_ADD uses no
new-space PCA: the anchor-standardized D-vector maps into source-defined K with
an anchor-fitted intercept and fixed alpha=1. This is average squared error plus
alpha times coefficient Frobenius norm squared, implemented via the dual solve.

The frozen-state assertion hashes original scaling, PCA, rotations and predictive
settings. Arrays are also made read-only; replacing arrays or changing predictive
settings is detected before inference. Labels and classification heads never enter
the onboarding module. These checks do not assert that a caller supplied disjoint
patient identities; that is the separately checked runner/data contract.

## Native full-dimensional frozen-head extension (implemented and tested)

`GPA_ADD_LIFT` preserves the exact full-dimensional old GPA universe and its
existing classification heads. A PCA basis of the SOURCE patients' old-common
coordinates is fitted before onboarding. Only the new anchor scaler/PCA and its
K-dimensional orthogonal map are fitted to new anchors; new outputs are lifted
back through the source PCA basis and source mean into the native D coordinates.
This changes the new adapter only, not old scalers/maps/heads. K=min(8,n-1).

`clone_for_adapter` clones an already-frozen, target-unfitted full-dimensional
base for FULL/LIFT/RIDGE policies. Source-only common PCA is computed once in the
base; policy changes cannot refit it from anchor/test data. The same original
base/head checkpoints and their hashes must be reused across these comparisons.
The low-rank lifted adapter and ridge are explicit project adaptations of the
paper's frozen-universe addition, not claimed to be its original algorithm.


The primary native-head API is:

```python
native = FrozenUniverse("GPA_ADD_FULL").fit_base(old_source_features)
frozen_head_inputs = native.common_old_mean(old_source_features)  # [600,384]
# Fit each source classification head once here; reuse the same checkpoint/hash.
for method in ["GPA_ADD_FULL", "GPA_ADD_LIFT", "RIDGE_ADD"]:
    model = native.clone_for_adapter(method, anchor_dimension=min(8, n - 1))
    model.fit_new(new_anchors, old_anchors, old_available)
    inputs_to_same_frozen_head = model.transform_new(new_test)  # always [N,384]
    assert model.base_state_digest_ == native.base_state_digest_
```

The source common PCA stores full thin source singular vectors/mean. A LIFT clone
selects its fixed first K columns and never recomputes them using anchors. Target
PCA uses only new anchors. The learned orthogonal map acts in K dimensions;
`z_native = z_reduced @ source_components.T + source_mean` restores the native
head input dimension. No claim is made that discarded source-private dimensions
are recovered. Full source/old reference vectors and existing heads are unchanged.

Additional tests prove native full-base equality across clone policies, exact
source-only common PCA, anchor-only target PCA, explicit projection/lifting math,
held-out rotated-data recovery with a complete retained basis, and source/lift
mutation detection. An actual 384-dimensional numerical test applies one unchanged
fixed head vector to both native old vectors and lifted new vectors, including
pickle restoration. These are implementation tests, not diagnostic performance.

## Required pairwise controls (implemented; fresh review pending)

Two additional native-head controls isolate pairwise correspondence from the
multi-old-view anchor consensus. `PAIRWISE_ADD_FULL` fits the direct orthogonal
new-to-old0 map using anchor-standardized new vectors and SOURCE-standardized old0
vectors, then composes it with the already frozen old0-to-universe rotation:
`R_new = Procrustes(Z_new, Z_old0) @ R_old0`. This order is explicit because
underdetermined null-space completion can differ from a fresh SVD against the
rotated old0 vectors. All other old anchor views are ignored before finiteness
checks and old0 must be observed for every anchor.

`PAIRWISE_ADD_LIFT` shares exactly the source-common PCA basis/native head of
`GPA_ADD_LIFT`, but uses only old0 anchor coordinates as its target before
projection. It is a matched-dimensionality project adaptation, not the pure
full-dimensional pairwise algorithm. Both controls retain the same native base
and head checkpoint. Reduced bases may separately be cloned only between
`GPA_ADD` and `RIDGE_ADD` while preserving their existing K; native-only policies
remain unavailable on a reduced base.


Pairwise remediation tests verify the exact direct-standardized-map composition,
including n=5 underdetermined full-dimensional fits; non-old0 hidden/NaN values
have zero influence; missing old0 is rejected. The LIFT pairwise and consensus
variants share identical source PCA/native bases, and match exactly when only
one old model exists. Existing native-head inputs remain unchanged. Reduced
cloning tests cover official GPA_ADD/RIDGE_ADD policy changes at the same K and
reject attempts to use native-only policies on a reduced base.
