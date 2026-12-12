# Independent paper-content review, round 3

Date: 2026-10-31. Status: **PASS for the reviewed mathematical and visibility mechanisms**.
`paper_content_max_score: 0` (0–10 issue severity).
The final source hashes are bound in `docs/paper_review_round3.json`.

## Center-holdout item closed after fresh reopening

Current `select_center_comparator` constructs source-only development splits,
marks every held-out-center and original-test row unused, and selects among all
four neural-family eight-config grids plus the F1 C grid on source inner
validation only. `select_extensions` explicitly replaces the global main-B
binding with this per-center selection. The chosen configuration is refit across
five model seeds. Current tests verify construction of these source-only pools;
code inspection verifies the family/configuration selection itself uses them.
No global held-out-center-informed family is accepted in that path.

## Verified mathematical/visibility mechanisms

- Correspondence corruption uses deterministic derangements in non-reference
  training views. Only alignment fitting receives corrupted pairings; head
  training receives the original patient's true observed feature rows and label.
- Pair budgets 50/100/250/500/885 select nested label-free subsets of complete
  training bags. Sequence scaling may use all observed training vectors: this is
  an alignment-pair budget, not an overall unlabeled-data budget. PCA/alignment
  fit their passed pair subset. No held-out statistics are fitted.
- Two-space scenarios enumerate exactly three nonempty subsets. Canonical neural
  inputs retain the actual sequence slots and mask absent channels. Optional
  validation masks select on the two singleton states and evaluate the full pair
  separately. The default primary path retains seven states and mean-missing
  AUROC over six nonfull states.
- Incomplete training masks are independent of labels/center. Statistics use
  observed rows only; hidden values are replaced before normalization. Alignment
  uses complete bags only. Heads train on feasible subsets with total patient
  weight one. Learned projections cannot recover hidden inputs through padded
  values. Validation remains complete and separately transformed.
- Distillation fits a full-vector teacher, refits its scaler/model per patient
  fold and obtains OOF teacher probabilities. A fixed 50/50 hard-label/OOF-target
  mixture is represented exactly by two binary rows with complementary sample
  weights. The student uses T2 features only; source-only inference overwrites
  foreign values before any transform and provides a T2-only entry point.
- Matched mean-MLP heads use the same architecture/search budget on RAW/GPA/GCPA
  representations. Later seeds reuse the first-seed selected configuration.
- The cache key includes exact unlabeled array bytes, shape/dtype, alignment
  options, alignment/cache code hashes and NumPy/Torch versions. Checkpoint bytes
  are verified. Rescaling is a post-fit GCPA output option; cache reuse does not
  change the alignment algorithm or consume labels.

## Executed evidence

Current extension, fusion and anisotropic GCCA tests: **35 passed**. These include
observed-only sentinel normalization, derangements, true head-patient pairing,
nested budgets, two-space unique states, complete-case alignment, cross-fitted
teacher inference, source-only visibility, center-family source-pool construction
and real MIL optimization. They are synthetic implementation evidence.
Final re-run including the original alignment tests: **47 passed**.

Independent extra probes confirmed exact hidden-training-NaN invariance for both
GCPA and learned HeMIS incomplete-training fits. For attention and mean MIL,
hidden-sequence NaNs cannot affect outputs or gradients, and slice permutations
preserve output to float32 tolerance. An independent temporary-cache numerical
probe confirmed exact equality of GPA held-out output between a direct fit,
cache miss and repeated cache hit.

## Coverage and explicit remaining scope

Current `docs/extensions_implementation.md` was reopened and matches the final
36-preset implementation. Attention MIL is now implemented, using the gated
`tanh(Vh)*sigmoid(Uh)` scoring mechanism and a softmax over slice instances from
[Ilse et al., Section 2.4](https://arxiv.org/html/1802.04712). The trainable
sequence-specific instance projections and available-sequence mean/head are an
explicit frozen-feature task adaptation. The matched mean-MIL control shares
instance projections and classifier architecture. Slice statistics fit training
patients only, patient bags carry equal loss, and no slice cancer labels are
created. Attention weights are not claimed to locate lesions.

The original mandatory plan includes primary B, separate C transfer, capacity
controls, all registered mandatory ablations, calibration/cost/statistics and
explicitly secondary D/incomplete-training/center-holdout analyses. This review
does not certify their execution merely because scenario constructors exist.

Lluna remains a conditional comparator excluded before test according to
`outputs/reference_audit/lluna_decision.json`: its license endpoint returned 404
and no license was declared in recorded repository metadata. This evidence
supports that recorded exclusion; it does not prove the repository or method
cannot exist or possess another licensing path.

No clinical test evaluation was performed by this review. Final resolved
configuration, output completeness, statistics/cost artifacts, frozen lock and
execution provenance remain separate runtime gates.
