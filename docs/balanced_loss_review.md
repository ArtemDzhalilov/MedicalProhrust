# Independent balanced-loss supplement review

Date: 2026-10-31. **PASS; maximum issue severity 0/10.**

Reviewed the exact supplemental script and its five synthetic lifecycle tests.
This is a late implementation of the balanced-loss item mentioned in original
plan section 9. The script explicitly labels every stage/report exploratory
because the primary test was already opened; it does not extend the original
confirmatory comparisons.

The new shared logistic heads use train-count class weights and patient/subset
weights of 1/7 before class weighting. A direct regression test matches an
explicitly weighted reference optimizer. The unchanged original C grid is selected
using validation Mean-Missing AUROC, with fixed validation thresholds. RAW/GPA
and all five GCPA maps are loaded from hash-verified original bundles; no encoder,
map, original head or primary comparison is refitted or replaced. E1 remains an
unweighted contextual reference.

Selection, evaluation and reporting are separate. The script requires an
independent PASS record matching its exact SHA, validates the original lock,
source identities and maps, and writes seven new selected heads plus a complete
supplemental lock before new test inference. Selection tests forbid test-label
access. Evaluation verifies the complete supplemental matrix and artifact hashes;
reports use observed mean-of-seed metric differences and 5,000 shared patient
label/center-stratified bootstrap draws. Supplemental output paths cannot replace
the original experiment directory or its other artifact subtrees.

Independently executed: **5 tests passed**. Tests check train-only class weighting,
validation selection, review refusal, source/supplement tampering, primary-file
preservation, seed-metric averaging and observed paired effects. Original primary
files, package hashes, pretest lock and original review gates were not edited.

This approval establishes implementation and lifecycle integrity, not completed
supplemental execution or any improvement in diagnostic performance. The exact
approved source/test hashes are in `balanced_loss_review.json`.
