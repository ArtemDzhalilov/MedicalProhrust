# Frozen representation diagnostics

This label-free report implements the geometry/rank/norm controls named in the
experiment plan, plus patient retrieval and linear CKA. It does not fit a model,
change a representation map, choose a hyperparameter or alter any classification
result. Diagnostic calculations use no diagnosis values; existing global-lock verification
still checks the unchanged manifest, including its labels. Patient IDs
are used only to verify the matched rows for retrieval and record provenance.

## Definitions

For each frozen representation and each sequence, independently on train and test:

- Norm: mean/minimum/maximum Euclidean norm of patient vectors.
- Covariance entropy effective rank: center the matrix over patients, obtain singular
  values `sigma`, set `p = sigma² / sum(sigma²)`, and report `exp(-sum(p log p))`.
  This is the entropy rank of the **covariance spectrum**, not entropy of unsquared
  singular values. An exactly constant representation has effective rank zero.
- Numerical rank: number of centered singular values exceeding `1e-6 * sigma_max`.
  The report includes the maximum centered rank `min(N-1,D)` and the effective-rank
  fraction, preventing an impossible full-D rank claim on fewer than D+1 patients.
- Linear CKA: squared Frobenius norm of centered `XᵀY`, divided by the product of
  Frobenius norms of centered `XᵀX` and `YᵀY`. Original X is standardized by the
  existing training-fitted scaler. Y is the selected map's output. A zero denominator
  is explicitly undefined, never reported as successful agreement.
- Geometry drift: `1-cos(corrected, uncorrected_GPA_scaffold)` using the **same frozen
  model's existing rotations and preprocessing**, before its GCPA corrector. The
  report does not substitute an independently fitted GPA solution. Zero-vector cases
  are counted as undefined. Ordinary GPA supplies the isometry control.

Centering for covariance/CKA is only part of computing descriptive statistics; these
split statistics never enter any model or prediction pipeline.

## Patient retrieval

Evaluate all six ordered sequence pairs on each split, using cosine similarity and
all patients of that split as target candidates. Report R@1, R@5, MRR and mean rank.
For N candidates, random ranking has R@1 `1/N`, R@5 `min(5/N,1)` and MRR `H_N/N`.

Ties within absolute tolerance `1e-12` are handled as uniformly random placements
inside the tied rank group. This avoids falsely assigning perfect retrieval to a
collapsed space. Zero vectors have zero similarity, yielding ties rather than an
invented discriminative signal. Retrieval measures patient correspondence, not cancer
recognition; identity recovery may reflect anatomy or acquisition characteristics.

## Scope, execution and artifacts

```bash
.venv/bin/python -m scripts.report_representation_diagnostics --threads 2
```

Execute only after independent review. The script first validates the existing
global pretest lock, loads only its unchanged RAW/GPA/GCPA main bundles and both
with-trust/without-trust GCPA conditions, then transforms original cached vectors.
RAW/GPA have one deterministic fit; the GCPA conditions each retain five model seeds.
Training and test patients are analyzed separately; no classifier or alignment is refit.

Outputs under `outputs/experiments/results/diagnostics/`:

- `representation_stats.csv`: per-condition, seed, split and sequence measurements.
- `retrieval.csv`: per-condition, seed, split and ordered pair measurements.
- Separate summary CSVs: mean and sample SD across model seeds, with defined-seed counts.
- `protocol.json`: script/documentation/imported-function hashes, original encoder
  checkpoint checksums, selected-bundle hashes, feature/lock hashes, split IDs and
  output checksums.

No bootstrap confidence intervals or independence of model seeds are claimed here.
These diagnostics supplement the separately reported patient-bootstrap classification
results. Optional UMAP visualization is not run; no dependency or scientific conclusion
requires it. Numerical test invariants cover rotations, rank-one collapse, isotropic
unit vectors, perfect matched retrieval and chance-level fully tied retrieval.
