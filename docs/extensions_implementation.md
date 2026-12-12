# Ablations and secondary experiment implementation

`medicalprohrust.experiments.extensions` owns method wrappers and selection/prediction
artifacts; `scripts/run_experiment_extensions.py` only dispatches CLI arguments.
No new encoders or images are downloaded. Inputs are the two validated position/no-position
frozen-feature caches. Clinical results are not asserted by this implementation document.

## Covered conditions

There are **36 preset scenarios**, each with its own declared source-feature choice,
patient splits, available subset names, transformations and selection artifacts:

- Paired alignment budgets 50/100/250/500/885; normalization uses all observed
  training patients independently per sequence before selecting correspondence pairs.
- Training correspondence corruption 0/10/25/50/100%; exact derangements with the
  reference sequence unchanged. Random data seed is fixed across methods/model seeds.
- GPA versus GCPA with trust coefficient 0.7 and without trust (coefficient zero).
- No PCA (384), or independently train-fitted per-sequence PCA 64/128.
- T2W+HBV, T2W+ADC, or all three spaces. Two-space systems report **three** unique
  available subsets, not seven duplicated or fictitious inputs.
- Position tokens on/off; mean/max slice pooling; 1/3/5 fixed retained geometric levels.
- Raw/GPA/GCPA followed by the same trainable mean-MLP head family.
- Learned gated attention-MIL over all five retained slice vectors, plus a mean-MIL
  control with the same instance projections and classification head.
- Training bags with 30/60/90% incomplete cases, drawn independently of diagnosis/center.
- Held-out PCNN/RUMC/ZGT centers with fresh source-center-only selection.
- Training-only auxiliary-sequence T2W evaluation and cross-fitted full-teacher distillation.

These are individual controlled changes, not an unplanned Cartesian product of all factors.
Model seeds are 11/23/47/71/101 for GCPA and trainable heads, and one fit for deterministic
GPA/linear references. Per-patient subset losses carry total sample weight one.

## Exact mechanism and visibility contracts

`ObservedStandardizer` estimates means/scales using only each sequence's observed
training rows. In incomplete training, hidden values are replaced before normalization;
only remaining fully observed bags fit GPA/GCPA, while the classifier can train on all
feasible nonempty observed submasks. Complete-bag counts and per-sequence observed
counts are recorded. No hidden full-data alignment is fit before introducing missingness.

For corrupted correspondence experiments, only the rows supplied to alignment are
permuted. Classifier fitting always returns to the **true patient row** and diagnosis.
Budgets use nested, label-independent subsets. Geometry diagnostics (norm, effective
rank, GCPA drift) are computed on observed training representations.

For PCA/budget scenarios, all preprocessing is training-only; the paired map is fit on
the requested rows. Small alignment budgets may leave high-dimensional rotations weakly
identified: this is the intended sample-efficiency experiment, not a claim of identifiability.

### Strong learned-fusion comparator

`select_extensions(..., learned_comparator=binding)` accepts an actual validation-selected
main-B family/config with `source_selection_sha256`. Supported families are F1,
concat-MLP/ModDrop, HeMIS, EmbraceNet, and SFusion. For example:

```json
{"family":"hemis","config":{"hidden_size":64,"learning_rate":0.001,"weight_decay":0.0001},"source_selection_sha256":"<actual selection.json SHA256>"}
```

F1 requires its selected `C`. The neural comparator is refit with fixed selected
hyperparameters and validation-only early stopping, five seeds. Two-space inputs occupy
only their real slots in a three-slot architecture; the third slot is permanently absent.
The validation/prediction code enumerates exactly the three feasible subsets and averages
the two non-full AUROCs for selection. No hidden value can enter the learned projection.
Budget/noise/trust do not alter the ordinary fusion baseline, so their comparator is an
explicit reference to the unchanged main-B selected model, not a synthetic retraining.
If no global binding was supplied, the index explicitly records the remaining binding gap.

### Center-holdout selection

A global main-B choice is **not reused** to claim source-center-only selection: its
validation patients include the subsequently held-out center. Instead each center runs
fresh F1 C-grid selection and all four neural-family eight-config grids with seed 11 on
that center's source-only inner development split, chooses its strongest family there,
and then refits the five selected-family model seeds. All source-split IDs, configurations,
selection hashes and chosen family are preserved.

To preserve the original primary-test firewall, the source development pool consists of
original **train+validation** patients from the other two centers, split 80/20 internally.
Original test patients in the source centers are unused. Evaluation later uses the whole
held-out center. This is an explicitly scoped internal center-holdout stress test, not
an external dataset and not a full-cohort retraining using original test labels.

### Training-only auxiliary sequences and distillation

The T2-only raw/GPA/GCPA heads train on source representations only and expose
`predict_t2([N,D])`. They do not inspect any actual HBV/ADC test feature. The teacher
uses a full-sequence concatenation logistic model with validation-selected C; five
patient folds create teacher probabilities for training patients, refitting scalers and
teacher on each fold's fit patients. A logistic student minimizes BCE against the fixed
mixture `0.5*patient_label + 0.5*OOF_teacher_probability`, implemented exactly by weighted
binary-label expansion. Student C is selected on T2-only validation. Teacher predictions,
fold membership and hashes are saved; no test teacher is invoked.

### Attention-MIL

The secondary MIL model is a fresh adaptation of [Ilse et al., ICML 2018](https://arxiv.org/abs/1802.04712):
sequence-specific frozen-slice projections feed gated `tanh(Vh)*sigmoid(Uh)` attention,
softmax-normalized **over the five slice instances**, then a weighted instance sum.
Available sequence bags are averaged into one classification head. Only patient labels
are used. A matched control uses uniform slice weights with the same projections/head.
The original image/clinical geometry inside frozen vectors is unchanged; attention is
not interpreted as lesion localization or as a per-slice cancer annotation.

Feature statistics are fit on training patient/slice vectors per sequence; each patient
has the same five instances and contributes equal total classification loss. Eight
lr/decay/width settings are selected with seed 11, then the selected hyperparameters
are fixed for the remaining seeds. The MIL trainer never accepts test labels.

## Artifact workflow

```bash
.venv/bin/python -m scripts.run_experiment_extensions --stage list
.venv/bin/python -m scripts.run_experiment_extensions --stage select \
  --learned-comparator outputs/experiments/learned_comparator.json --threads 2
.venv/bin/python -m scripts.run_experiment_extensions --stage evaluate \
  --lock outputs/experiments/pretest_lock.json --threads 2
```

`--preset` can name scenario IDs or groups and may be repeated. Each selected condition
stores `bundle.joblib`, validation predictions and `selection.json` with source/code
hashes, exact fit/validation/evaluation IDs, observations, selected hyperparameters,
threshold and timing. Resume validates fingerprints and artifact hashes; differing
code/inputs require a new run directory. Incremental selection merges completed records
into the index rather than discarding earlier groups.

`evaluate` requires the global lock's feature hash and every `extension_bundles[id]`
selection SHA256; it validates the complete requested bundle list before reading
any evaluation labels. It then writes patient probabilities and per-subset diagnostic
metrics. The central evaluator owns paired uncertainty and comparisons; this module's
raw metric CSV alone is not a bootstrap confidence interval.

## Validation evidence

Tests execute real optimization on small synthetic bags and verify: observed-only
normalization with NaN hidden sentinels; exact derangements; true patient/label pairing
for the classification head after corrupted alignment; nested budgets; three unique
subsets for two-space systems; partial-bag censoring; center-source-only development
splits and family-selection construction; OOF teacher disjointness; T2-only inference;
attention-MIL slice permutation/absence invariance and real training; atomic lock refusal,
checkpoint resume, prediction shapes and the explicit learned-comparator binding.

The independent paper reviewer additionally executed hidden-input and gradient probes.
These implementation tests do not establish clinical performance: actual full-cohort
selection and locked evaluation are separately recorded under `outputs/experiments/`.
