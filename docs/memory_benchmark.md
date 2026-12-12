# Isolated RSS benchmark of selected configurations

This is a **post-test efficiency replay**, not a reconstruction of missing
original-run RAM measurements. It never replaces clinical selections, weights,
predictions, thresholds or metrics. Original unrecorded memory remains unknown.

After independent code review:

```bash
.venv/bin/python -m scripts.benchmark_selected_memory
```

The command validates the existing global pretest lock before and after execution.
Each of ten families runs in a fresh CPU subprocess with two Torch/BLAS threads:
RAW, GPA, GCPA, F1, E1, E3, concat-MLP, HeMIS, EmbraceNet and SFusion. Every worker
also validates the lock. Only the original **885 training / 295 validation** patients
are supplied to fitting and inference. No test outcomes or test predictions are
consulted; the cohort loader still verifies the complete frozen feature cache.

Core models replay the original predeclared regularization search through the
existing `fit_core_bundle` API and must recover the selected seed-11 settings.
RAW/F1/GPA/GCPA receive a freshly fitted outer `Alignment`, bypassing its disk
cache. E3 refits its five probe OOF folds in RAM and has no alignment cache.
Neural models replay only their single pretest-selected config, seed 11, with the
original validation early-stopping rule; no neural hyperparameter grid is rerun.
These different fit scopes are explicit in every result row.

Workers record RSS before fitting and process peak RSS after fitting plus
validation inference. `resource.ru_maxrss` is converted from bytes on Darwin and
KiB on Linux. The peak includes imports and feature loading; baseline high-water
memory can dominate small models. An incremental high-water value of zero does
not mean training allocated no memory. Image encoders are excluded.

The parent samples worker RSS every 0.25 seconds and terminates a worker above
25,000,000,000 bytes or its timeout (900 seconds by default). This is an RSS
watchdog, not an OS virtual-memory limit. OS page caches are not cleared, so this
is not claimed as cold end-to-end system performance.

Validation probabilities are compared with the saved pretest-selected seed-11
probabilities at `atol=rtol=1e-5`; configuration equality and any prediction drift
are reported explicitly. Newly fitted replay models are discarded.

Outputs:

- `outputs/experiments/results/secondary/memory_benchmark.json` and `.csv`;
- `memory_benchmark_runs/{family}.json` and subprocess logs in the same directory.

Every row binds the feature, lock, script, selected metadata and original
validation-prediction SHA256. An identical completed replay can be resumed;
changed provenance is rejected unless `--overwrite` explicitly replaces only
these supplemental measurement files. `--self-check` validates RSS unit
conversion and the ten-family registration without loading or fitting models.
