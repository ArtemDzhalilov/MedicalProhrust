# Frozen-feature fusion implementations

These baselines adapt published fusion mechanisms to **patient-level binary
classification of frozen ProViCNet features**, not to their original raw-input
backbones or segmentation tasks. All implementation code is new; no upstream
source has been copied. Source inspection records and SHA256 checksums are in
`outputs/reference_audit/fusion_sources.json`.

## Mapping and scope

| Mechanism | Local owner | Preserved mechanism | Explicit adaptation |
|---|---|---|---|
| [ModDrop](https://arxiv.org/abs/1501.00102) | `FusionClassifier("concat_mlp")` | Whole sequence removal, joint classifier | Enumerate seven subsets rather than the original gesture system/curriculum |
| [HeMIS](https://arxiv.org/abs/1607.05194) | `FusionClassifier("hemis")` | Separate projections, mean and sample variance over available branches | Frozen patient vectors and MLP classification head replace voxel features/segmentation decoder |
| [EmbraceNet](https://arxiv.org/abs/1904.09078) | `FusionClassifier("embracenet")` | ReLU docking, independent categorical modality choice per coordinate, probability renormalization among observed branches | 64/128-dimensional patient projections; average probabilities over 32 embracement draws at inference |
| [SFusion](https://arxiv.org/html/2208.12776v2) | `FusionClassifier("sfusion")` | Eight pre-LN attention/FFN CE blocks; per-coordinate softmax across available modalities; weight original projected vectors, not CE outputs | One token per patient/sequence, learned projection to 64/128 dimensions, binary head; no voxel upsampling |

SFusion uses four attention heads and FFN width `4*hidden_size`. The paper's pre-LN
form is used. The inspected official 3D implementation uses post-LN and spatial
position encoding/upsampling; those repository details are not silently copied
into this patient-vector adaptation. With one observed sequence, SFusion's modal
weights are exactly one and its fused output equals that projected sequence.
HeMIS uses denominator `|K|-1`, with singleton variance explicitly zero (HeMIS Sec. 2.1). No absent value enters
learned layers; SFusion's padded keys are excluded from attention and from the
modal softmax, not treated as synthetic evidence.

Inspected revisions:

- EmbraceNet: `idearibosome/embracenet@c61b63dadc6fc8d719bb77475f4734f62697144e`, MIT.
- SFusion: `scut-cszcl/SFusion@dae6d59bab980945b0f78763d2f7f76698e88b56`.
  No root license was observed, so no source was copied.

## API and training contracts

`medicalprohrust.experiments.fusion` provides:

```python
FusionClassifier(kind, input_dim=384, hidden_size=64, dropout=0.2)
fit_fusion(kind, x_train, y_train, x_val, y_val, config=None, seed=11,
           observed_masks=None)
predict_fusion(model, x, embrace_samples=32, batch_size=256, seed=1729)
predict_available(model, x, available, embrace_samples=32, batch_size=256, seed=1729)
```

`x` is float `[N,3,D]`; `available` and optional `observed_masks` are bool `[N,3]`.
Standardization is **owned by the caller and must be fit on training patients**.
IDs, centers, diagnoses, and geometry are not features of these modules.
`forward` returns logits `[N]`; prediction functions return NumPy probabilities.
`predict_fusion` evaluates all seven subsets in the fixed order T2W, HBV, ADC,
T2W+HBV, T2W+ADC, HBV+ADC, all. `predict_available` returns `[N]` for one mask per row.
All empty input subsets are rejected. `mean_mlp` supports matched-head capacity controls.

Training enumerates feasible nonempty submasks inside each patient's observed bag.
The unweighted BCE is averaged over subsets **within each patient**, then over
patients; patients with more available views do not receive larger weight.
AdamW is applied only to fusion/head parameters. `fit_fusion` returns model,
history, best epoch, validation mean-missing AUROC, timing, resolved settings,
seed and parameter count. Validation AUROC is the mean of the first six subsets;
no test inputs are accepted. Early stopping uses validation only, maximum 200
epochs and patience 20 by default. Setting `config["fixed_epochs"]` to a positive
integer trains exactly that many epochs, permits `x_val=y_val=None`, and does not
inspect validation or choose an epoch. This path is intended for OOF refits with
a previously selected epoch count. Other keys: `hidden_size`, `dropout`,
`learning_rate` (or `lr`), `weight_decay`, `batch_size`, `max_epochs`, `patience`,
`embrace_samples`, `device`, `selection_every`.

Inference uses a fixed CPU RNG within a restoring RNG context; EmbraceNet averages
probabilities rather than applying sigmoid to mean logits. These modules never
fit normalization internally or import additional encoders. The caller persists
`model.config` plus `state_dict()` for exact reconstruction.

## Executed validation

`tests/test_fusion.py` covers all five kinds' unavailable-value/gradient invariance,
NaN sentinels, singleton mechanics, eight SFusion blocks, coordinatewise EmbraceNet
selection, tie-correct AUROC, actual optimization, exact state reload, partial-bag
fixed-epoch training without validation, RNG restoration, and subset shapes.

A synthetic size benchmark used CPU, two PyTorch threads, 885/295 patients,
384-dimensional vectors and hidden size 64. Three training epochs took about
0.10s for HeMIS, 0.15s for EmbraceNet, and 1.46s for SFusion on this machine.
These are implementation timing checks, **not diagnostic performance results**.
Peak performance depends on concurrent extraction and chosen configuration.

## Reproducible neural experiment lifecycle

`medicalprohrust.experiments.neural_runner` and the thin
`scripts/run_neural_experiments.py` entrypoint implement selection, OOF refitting,
and explicitly locked prediction. Example from repository root:

```bash
.venv/bin/python -m scripts.run_neural_experiments --kind hemis --stage select --threads 2
.venv/bin/python -m scripts.run_neural_experiments --kind hemis --stage oof --threads 2
.venv/bin/python -m scripts.run_neural_experiments --kind hemis --stage evaluate \
  --lock outputs/experiments/pretest_lock.json --threads 2
```

`select` fits only train-patient scalers and heads, evaluates eight configurations
(lr × decay × width) on validation with seed 11, then fits the five registered
seeds for the chosen configuration. It stores complete trials, scalar history,
per-seed checkpoints and validation predictions under
`outputs/experiments/B/neural/<kind>/`. No test predictions or diagnostic test
metrics are generated at this stage. Complete matching selections are verified
and reused without rewriting the selection hash. Changed code/inputs require an
explicit new directory or `--overwrite`.

`oof` creates five disjoint class-stratified train-patient folds and refits a new
scaler and head inside each fold. Epoch counts come from the selected full-train
fit; held-out fold predictions never influence early stopping. Every held-out
patient is excluded from that fold's head/scaler fit. The saved OOF probabilities
are suitable as training inputs for subsequent calibration, not an independent
validation estimate after global validation-based model selection.

`evaluate` requires the selected bundle's SHA256 and feature-cache hash in the
global pretest lock, and additionally verifies code/checkpoint identity. It only
writes fixed test probabilities; the central evaluator owns metrics, confidence
intervals, calibration and comparisons. `predict_neural_bundle(directory, x)` is
the feature-only API for that central evaluator and returns `[seeds,N,7]`.
