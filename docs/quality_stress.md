# Prespecified HBV image-quality stress test

This secondary experiment adds **actual Gaussian noise to stored MRI image pixels**,
then re-extracts frozen HBV embeddings. It does not add noise to embeddings and does
not claim validation on a new scanner or realistic MRI acquisition artifacts.
The design is fixed in `configs/quality_stress.json` before test evaluation.

## Perturbation

Only HBV is changed. For each patient's five retained HBV planes, compute the
population standard deviation over valid geometric-support pixels. Add independent
zero-mean Gaussian noise with standard deviation **0, 0.1, 0.25 or 0.5** times that
within-bag value. Invalid pixels remain exactly unchanged. A NumPy PCG64 seed is
derived from SHA256 of the source NPZ checksum, exact noise level and fixed seed
20261031. There is one reproducible noise realization per patient/level; no diagnosis,
cohort statistics or test outcome determines its scale or random seed.

Noise is applied **before** the existing ProViCNet `repeat_2d` normalization. The
same geometric mask, original T2-grid axial indices/depth and five-slice batching
are used. T2W/ADC slice features are copied exactly from the original cache.
MPS is preferred; CPU is the explicit fallback when MPS is unavailable.
At noise level zero, every re-extracted HBV vector must match its original cached
vector within absolute tolerance `2e-5`, relative tolerance zero. Failure stops the
experiment; it is not resolved by silently widening tolerances or changing inputs.

## Execution and provenance

```bash
.venv/bin/python -m scripts.run_quality_stress --stage prespec
# After independent review and the global experiment lock:
.venv/bin/python -m scripts.run_quality_stress --stage run --device auto --threads 2
```

`prespec` writes `outputs/experiments/quality_stress/protocol.json` with configuration,
source NPZ/receipt hashes, feature-cache hash, encoder checksum and implementation
hashes. It does not generate quality features or calculate diagnostic metrics.
The global lock anchors both this fixture and `configs/quality_stress.json`.
`run` first validates that lock and the unchanged fixture; generation itself also
checks the global lock. Source images and geometry are verified before inference.
Per-patient HBV caches support resume; generated archives contain feature vectors
and patient IDs for indexing, **no diagnosis labels**. No perturbed MRI volumes or
new dataset copies are retained.

Artifacts under `outputs/experiments/quality_stress/`:

- `features_<level>.npz`: `[296,3,5,384]`, patient IDs and source receipts.
- `predictions_<level>_<method>.npz`: individual-seed raw/calibrated probabilities.
- `metrics.csv`: seven subsets, AUROC/AUPRC, fixed-threshold operating points and calibration metrics.
- `summary.csv`: Mean-Missing/full AUROC, intervals, seed variation and change from clean inputs.
- `evaluation_report.json`: protocol/lock hashes and actual evaluation scope.

## Frozen comparison and uncertainty

Evaluate the selected GPA, GCPA, GPA-unit, ordinary mean ensemble, stacking and
validation-selected strongest learned fusion. Reuse each original classifier,
training-OOF calibrator and clean-validation threshold. No fitting, threshold
adjustment or noisy-test-based model selection is performed. Subsets without HBV
must retain their clean predictions within `1e-7`.

Use 5000 common patient bootstrap draws within original diagnosis/center strata,
carrying all subsets, levels, methods and model seeds together. Average **metrics**
over individual model fits; do not turn seeds into a new probability ensemble.
The point change is observed AUROC(noisy) minus observed AUROC(clean); bootstrap
differences supply confidence limits only. Intervals describe patient-sampling
uncertainty conditional on these trained fits, represented centers and fixed noise
realizations. Gaussian pixel corruption is a controlled stress test, not a substitute
for independent clinical or scanner-shift validation.

Implementation tests check exact zero-noise preprocessing, valid-pixel-only changes,
source/level-seeded reproducibility, expected noise scale, invalid-source rejection,
lock refusal before generation, and the distinction between observed effects and
bootstrap-distribution means. Full-cohort clinical metrics require the separate
locked run and are not established by those tests.
