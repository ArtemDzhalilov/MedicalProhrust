"""Locked, train-only ablations and secondary experiments over frozen features.

Each scenario has explicit training/validation/evaluation patient indices, feature
visibility, available subsets and model-seed budget. Selection never reads labels
from the original test split. Clinical test prediction requires a pretest lock.
"""

import hashlib
import itertools
import json
import time
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split

from .alignment import Alignment
from .classical import C_GRID, logistic
from .data import ROOT, Cohort, load_cohort, sha256, write_csv, write_json
from .fusion import fit_fusion, predict_fusion, predict_subset_fusion
from .metrics import binary_metrics, locked_threshold

SEEDS = (11, 23, 47, 71, 101)
NAMES = ("t2w", "hbv", "adc")
DATA_SEED = 20261031


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def extension_code_hashes():
    files = [
        Path(__file__).with_name(name)
        for name in (
            "extensions.py",
            "alignment.py",
            "classical.py",
            "fusion.py",
            "data.py",
            "metrics.py",
            "neural_runner.py",
        )
    ]
    return {p.name: sha256(p) for p in files}


def view_subsets(spaces):
    return tuple(
        s for size in range(1, spaces + 1) for s in itertools.combinations(range(spaces), size)
    )


def subset_names(sequence_indices):
    return [
        "+".join(NAMES[sequence_indices[i]] for i in s) for s in view_subsets(len(sequence_indices))
    ]


class ObservedStandardizer:
    """Fit each sequence only on its observed training patients, never hidden x."""

    def fit(self, x, observed=None):
        x = np.asarray(x, dtype=np.float64)
        if x.ndim != 3:
            raise ValueError("Expected patient/sequence/coordinate features")
        observed = np.ones(x.shape[:2], dtype=bool) if observed is None else np.asarray(observed)
        if observed.dtype != bool or observed.shape != x.shape[:2] or not observed.any(1).all():
            raise ValueError("Expected nonempty boolean observed masks")
        self.means, self.scales, self.observed_counts = [], [], []
        for m in range(x.shape[1]):
            values = x[observed[:, m], m]
            if len(values) < 2 or not np.isfinite(values).all():
                raise ValueError(
                    "Each sequence requires at least two finite observed train patients"
                )
            mean, scale = values.mean(0), values.std(0)
            self.means.append(mean)
            self.scales.append(np.where(scale < 1e-8, 1, scale))
            self.observed_counts.append(len(values))
        self.means, self.scales = np.stack(self.means), np.stack(self.scales)
        return self

    def transform(self, x, observed=None):
        x = np.asarray(x, dtype=np.float64)
        if x.ndim != 3 or x.shape[1:] != self.means.shape:
            raise ValueError("Feature shape differs from observed-only training scaler")
        observed = np.ones(x.shape[:2], dtype=bool) if observed is None else np.asarray(observed)
        if observed.dtype != bool or observed.shape != x.shape[:2]:
            raise ValueError("Expected boolean observed masks matching features")
        if not np.isfinite(x[observed]).all():
            raise ValueError("Observed features must be finite")
        # Hidden data are replaced BEFORE subtraction/normalization. Their
        # values cannot affect either fitted statistics or transformed evidence.
        safe = np.where(observed[:, :, None], x, self.means[None])
        return (safe - self.means) / self.scales


class SubsetLinearHead:
    """Patient-weighted shared logistic head supporting two or three spaces."""

    def __init__(self, c=1.0, source_only=False, kind="shared"):
        if kind not in {"shared", "concat"}:
            raise ValueError("Head kind must be shared or concat")
        self.c, self.source_only, self.kind = c, source_only, kind

    def _views(self, x):
        x = np.asarray(x)
        self.subsets = ((0,),) if self.source_only else view_subsets(x.shape[1])
        if self.kind == "shared":
            return np.stack([x[:, s].mean(1) for s in self.subsets], 1)
        views = []
        for subset in self.subsets:
            mask = np.array([m in subset for m in range(x.shape[1])])
            masked = np.where(mask[None, :, None], x, 0)
            views.append(
                np.concatenate(
                    (masked.reshape(len(x), -1), np.broadcast_to(mask, x.shape[:2])), axis=1
                )
            )
        return np.stack(views, axis=1)

    def fit(self, x, y, observed=None):
        views = self._views(x)
        n, k, d = views.shape
        observed = np.ones(x.shape[:2], dtype=bool) if observed is None else observed
        feasible = np.stack([observed[:, s].all(1) for s in self.subsets], 1)
        if not feasible.any(1).all():
            raise ValueError("Every training patient must have a feasible classifier input")
        weights = feasible / feasible.sum(1, keepdims=True)
        self.model = logistic(self.c).fit(
            views.reshape(n * k, d), np.repeat(y, k), sample_weight=weights.ravel()
        )
        return self

    def predict(self, x):
        views = self._views(x)
        return self.model.predict_proba(views.reshape(-1, views.shape[-1]))[:, 1].reshape(
            len(x), -1
        )


class SubsetProbabilityEnsemble:
    """Separate probes trained only where their sequence is observed."""

    def fit(self, x, y, val, vy, observed):
        self.models, self.trials, self.c_values = [], [], []
        for m in range(x.shape[1]):
            best, best_score = None, -np.inf
            for c in C_GRID:
                model = logistic(c).fit(x[observed[:, m], m], y[observed[:, m]])
                score = float(roc_auc_score(vy, model.predict_proba(val[:, m])[:, 1]))
                self.trials.append(dict(sequence=m, C=c, validation_auroc=score))
                if score > best_score + 1e-12:
                    best, best_score = model, score
            self.models.append(best)
            self.c_values.append(best.C)
        return self

    def predict(self, x):
        probabilities = np.stack(
            [model.predict_proba(x[:, m])[:, 1] for m, model in enumerate(self.models)], axis=1
        )
        return np.stack(
            [probabilities[:, subset].mean(1) for subset in view_subsets(x.shape[1])], axis=1
        )


@dataclass
class ExtensionBundle:
    scenario: dict
    scaler: object
    alignment: object
    head: object

    def representation(self, x, observed=None):
        x = np.asarray(x)
        if self.scenario.get("source_only"):
            # Operational T2-only inference: do not inspect foreign test values.
            safe = np.broadcast_to(self.scaler.means, (len(x), *self.scaler.means.shape)).copy()
            safe[:, 0] = x[:, 0]
            x = safe
        z = self.scaler.transform(x, observed)
        return self.alignment.transform(z) if self.alignment is not None else z

    def predict(self, x):
        z = self.representation(x)
        if self.scenario.get("learner_family") not in {None, "F1"}:
            expanded, _, masks = _canonical_learned_inputs(z, self.scenario["sequence_indices"])
            return (
                predict_fusion(self.head, expanded)
                if z.shape[1] == 3
                else predict_subset_fusion(self.head, expanded, masks)
            )
        if self.scenario.get("head") == "mean_mlp":
            return predict_fusion(self.head, z)
        return self.head.predict(z)

    def predict_t2(self, t2_features):
        if not self.scenario.get("source_only"):
            raise ValueError("Only source-only secondary D accepts T2-only input")
        t2 = np.asarray(t2_features)
        x = np.broadcast_to(self.scaler.means, (len(t2), *self.scaler.means.shape)).copy()
        x[:, 0] = t2
        return self.predict(x)


def _scenario(name, group, **kwargs):
    result = dict(
        id=name,
        group=group,
        positions=True,
        pooling="mean",
        levels=5,
        sequence_indices=[0, 1, 2],
        alignment_pairs=None,
        corruption=0.0,
        pca_dim=None,
        gcpa_lambda=0.7,
        gcpa_epochs=200,
        source_only=False,
        head="linear",
        incomplete_fraction=0.0,
        heldout_center=None,
    )
    result.update(kwargs)
    return result


def presets():
    """All predeclared required ablations and explicitly secondary experiments."""
    scenarios = []
    for n in (50, 100, 250, 500, 885):
        scenarios.append(_scenario(f"budget_{n}", "budget", alignment_pairs=n))
    for fraction in (0, 0.1, 0.25, 0.5, 1.0):
        scenarios.append(_scenario(f"noise_{fraction:g}", "correspondence", corruption=fraction))
    scenarios.append(_scenario("without_trust", "trust", gcpa_lambda=0.0))
    scenarios.append(_scenario("with_trust", "trust"))
    for dimension in (64, 128, 384):
        scenarios.append(
            _scenario(
                f"pca_{dimension}", "dimension", pca_dim=None if dimension == 384 else dimension
            )
        )
    for seq in ([0, 1], [0, 2], [0, 1, 2]):
        name = "_".join(NAMES[i] for i in seq)
        scenarios.append(_scenario(f"spaces_{name}", "spaces", sequence_indices=seq))
    scenarios.append(_scenario("no_positions", "positions", positions=False))
    scenarios.append(_scenario("with_positions", "positions"))
    scenarios.append(_scenario("mean_pooling", "slice_pooling"))
    scenarios.append(_scenario("max_pooling", "slice_pooling", pooling="max"))
    for levels in (1, 3, 5):
        scenarios.append(_scenario(f"levels_{levels}", "slice_levels", levels=levels))
    scenarios.append(_scenario("matched_mean_mlp", "capacity", head="mean_mlp"))
    scenarios.append(_scenario("attention_mil", "attention_mil", head="attention_mil"))
    scenarios.append(_scenario("mean_mil_control", "attention_mil", head="mean_mil"))
    for fraction in (0.3, 0.6, 0.9):
        scenarios.append(
            _scenario(f"incomplete_{fraction:g}", "incomplete_train", incomplete_fraction=fraction)
        )
    for center in ("PCNN", "RUMC", "ZGT"):
        scenarios.append(_scenario(f"center_{center}", "center_holdout", heldout_center=center))
    scenarios.append(_scenario("t2_training_only_auxiliary", "training_only", source_only=True))
    scenarios.append(_scenario("t2_teacher_distillation", "distillation", source_only=True))
    return scenarios


def apply_overrides(scenario, **kwargs):
    return dict(scenario, **kwargs)


def derange_correspondences(x, fraction, seed=DATA_SEED):
    """Uniform rejection-sampled derangements of chosen rows in non-reference views."""
    x = np.asarray(x)
    if not 0 <= fraction <= 1:
        raise ValueError("corruption fraction must lie in [0,1]")
    count = round(len(x) * fraction)
    if count == 1:
        raise ValueError("Cannot derange exactly one patient")
    mapping = np.broadcast_to(np.arange(len(x)), x.shape[:2][::-1]).copy()
    # mapping shape [M,N], reference space remains unchanged.
    rng = np.random.default_rng(seed)
    rows = rng.permutation(len(x))[:count]
    result = x.copy()
    if count:
        for m in range(1, x.shape[1]):
            for _ in range(10000):
                shuffled = rng.permutation(rows)
                if not (shuffled == rows).any():
                    break
            else:
                raise RuntimeError("Failed to sample a correspondence derangement")
            mapping[m, rows] = shuffled
            result[rows, m] = x[shuffled, m]
    return result, dict(
        corruption_fraction_requested=fraction,
        corrupt_rows=count,
        corruption_fraction_actual=count / len(x),
        mapping_sha256=hashlib.sha256(mapping.tobytes()).hexdigest(),
        mapping=mapping.tolist(),
        data_seed=seed,
    )


def training_observed_masks(n, fraction, seed=DATA_SEED):
    if not 0 <= fraction <= 1:
        raise ValueError("Incomplete training fraction must lie in [0,1]")
    rng = np.random.default_rng(seed)
    available = np.ones((n, 3), dtype=bool)
    chosen = rng.permutation(n)[: round(n * fraction)]
    masks = np.array([[m in s for m in range(3)] for s in view_subsets(3)[:-1]], dtype=bool)
    if len(chosen):
        available[chosen] = masks[rng.integers(0, len(masks), len(chosen))]
    return available


def scenario_split(cohort, scenario):
    if scenario["heldout_center"] is None:
        return cohort.indices("train"), cohort.indices("val"), cohort.indices("test")
    heldout = scenario["heldout_center"]
    # Original test labels remain untouched during every selection stage. Source
    # development patients are original train+val from the other two centers.
    source = np.array(
        [
            i
            for i, row in enumerate(cohort.rows)
            if row["center"] != heldout and row["split"] != "test"
        ]
    )
    train, val = train_test_split(
        source, test_size=0.2, stratify=cohort.labels(source), random_state=DATA_SEED
    )
    evaluate = np.array([i for i, row in enumerate(cohort.rows) if row["center"] == heldout])
    return np.sort(train), np.sort(val), evaluate


def _select_head(a, y, b, vy, observed, source_only=False):
    best_score, trials, best_model, best_prediction = -np.inf, [], None, None
    for c in C_GRID:
        model = SubsetLinearHead(c, source_only).fit(a, y, observed)
        pred = model.predict(b)
        count = pred.shape[1] - 1 if pred.shape[1] > 1 else 1
        score = float(np.mean([roc_auc_score(vy, pred[:, j]) for j in range(count)]))
        trials.append(dict(C=c, validation_selection_auroc=score))
        if score > best_score + 1e-12:
            best_score, best_model, best_prediction = score, model, pred
    return best_model, best_prediction, trials, best_score


def _teacher_distillation(x, y, val, vy, seed):
    """Cross-fitted full-vector teacher, hard/soft mixed-target T2 logistic student."""
    teacher_trials = []
    full_scaler = ObservedStandardizer().fit(x)
    full_train = full_scaler.transform(x).reshape(len(x), -1)
    full_val = full_scaler.transform(val).reshape(len(val), -1)
    best_score = -np.inf
    for c in C_GRID:
        model = logistic(c).fit(full_train, y)
        score = float(roc_auc_score(vy, model.predict_proba(full_val)[:, 1]))
        teacher_trials.append(dict(C=c, validation_full_teacher_auroc=score))
        if score > best_score + 1e-12:
            teacher_c, best_score = c, score
    oof = np.full(len(x), np.nan)
    folds = []
    for fold, (fit_idx, heldout) in enumerate(
        StratifiedKFold(5, shuffle=True, random_state=seed).split(x, y)
    ):
        scaler = ObservedStandardizer().fit(x[fit_idx])
        model = logistic(teacher_c).fit(
            scaler.transform(x[fit_idx]).reshape(len(fit_idx), -1), y[fit_idx]
        )
        oof[heldout] = model.predict_proba(scaler.transform(x[heldout]).reshape(len(heldout), -1))[
            :, 1
        ]
        folds.append(
            dict(fold=fold, fit_indices=fit_idx.tolist(), holdout_indices=heldout.tolist())
        )
    mixed_target = 0.5 * y + 0.5 * oof
    student_a, student_b = full_scaler.transform(x)[:, 0], full_scaler.transform(val)[:, 0]
    best_score, trials = -np.inf, []
    for c in C_GRID:
        model = logistic(c).fit(
            np.repeat(student_a, 2, axis=0),
            np.tile([0, 1], len(x)),
            sample_weight=np.column_stack((1 - mixed_target, mixed_target)).ravel(),
        )
        prediction = model.predict_proba(student_b)[:, 1, None]
        score = float(roc_auc_score(vy, prediction[:, 0]))
        trials.append(dict(C=c, validation_t2_student_auroc=score))
        if score > best_score + 1e-12:
            best_score, best_model, best_pred = score, model, prediction
    head = SubsetLinearHead(c=best_model.C, source_only=True)
    head.model = best_model
    return (
        ExtensionBundle(dict(source_only=True, head="linear"), full_scaler, None, head),
        best_pred,
        dict(
            teacher_C=teacher_c,
            teacher_trials=teacher_trials,
            student_trials=trials,
            teacher_oof_sha256=hashlib.sha256(oof.tobytes()).hexdigest(),
            teacher_oof_predictions=oof.tolist(),
            teacher_folds=folds,
            student_soft_target_alpha=0.5,
            validation_selection_auroc=best_score,
        ),
    )


def _canonical_learned_inputs(x, sequence_indices, observed=None):
    """Map M real spaces into fixed three-channel family, never invent evidence."""
    x = np.asarray(x)
    expanded = np.zeros((len(x), 3, x.shape[-1]), dtype=np.float32)
    expanded[:, sequence_indices] = x
    if observed is None:
        observed = np.ones(x.shape[:2], dtype=bool)
    availability = np.zeros((len(x), 3), dtype=bool)
    availability[:, sequence_indices] = observed
    masks = [
        [global_m in [sequence_indices[i] for i in subset] for global_m in range(3)]
        for subset in view_subsets(len(sequence_indices))
    ]
    return expanded, availability, masks


def fit_extension(
    scenario, method, x, y, val, vy, seed=11, head_config=None, learned_comparator=None
):
    """Fit one map condition on training rows, then train heads on true row pairs."""
    scenario = dict(scenario)
    source_only = scenario["source_only"]
    if scenario["head"] in {"attention_mil", "mean_mil"}:
        return fit_mil_scenario(scenario, x, y, val, vy, seed, head_config)
    if scenario["group"] == "distillation":
        bundle, pred, metadata = _teacher_distillation(x, y, val, vy, seed)
        bundle.scenario = scenario
        return bundle, pred, metadata
    observed = training_observed_masks(len(x), scenario["incomplete_fraction"])
    observed = observed[:, scenario["sequence_indices"]]
    x = np.asarray(x)[:, scenario["sequence_indices"]]
    val = np.asarray(val)[:, scenario["sequence_indices"]]
    scaler = ObservedStandardizer().fit(x, observed)
    standardized_train, standardized_val = scaler.transform(x, observed), scaler.transform(val)
    complete = np.flatnonzero(observed.all(1))
    rng = np.random.default_rng(DATA_SEED)
    paired_indices = complete[rng.permutation(len(complete))]
    if scenario["alignment_pairs"] is not None:
        if scenario["alignment_pairs"] > len(paired_indices):
            raise ValueError("Requested more complete train pairs than available")
        paired_indices = paired_indices[: scenario["alignment_pairs"]]
    if len(paired_indices) < 3 and method not in {"RAW", "E1"}:
        raise ValueError("Need at least three complete training bags for alignment")
    fitted_pairs, correspondence = derange_correspondences(
        standardized_train[paired_indices], scenario["corruption"]
    )
    options = dict(
        method="RAW" if method in {"E1", "LEARNED"} else method,
        seed=seed,
        standardize=False,
        pca_dim=scenario["pca_dim"],
        gcpa_lambda=scenario["gcpa_lambda"],
        gcpa_epochs=scenario["gcpa_epochs"],
    )
    alignment = Alignment(**options).fit(fitted_pairs)
    # Crucial: corrupted rows are used ONLY to fit alignment; labels always
    # correspond to TRUE patient's original observed sequence representations.
    a, b = alignment.transform(standardized_train), alignment.transform(standardized_val)
    geometry = []
    for m in range(a.shape[1]):
        values = a[observed[:, m], m]
        singular = np.linalg.svd(values - values.mean(0), compute_uv=False)
        energy = singular**2
        probabilities = energy / max(energy.sum(), 1e-20)
        positive = probabilities > 0
        effective_rank = (
            float(np.exp(-(probabilities[positive] * np.log(probabilities[positive])).sum()))
            if energy.sum() > 1e-20
            else 0.0
        )
        geometry.append(
            dict(
                sequence=NAMES[scenario["sequence_indices"][m]],
                mean_norm=float(np.linalg.norm(values, axis=1).mean()),
                effective_rank=effective_rank,
            )
        )
    if method == "LEARNED":
        if learned_comparator is None:
            raise ValueError("LEARNED requires a validation-selected comparator binding")
        family = learned_comparator["family"]
        scenario["learner_family"] = family
        settings = dict(learned_comparator["config"])
        if family == "F1":
            if "C" not in settings:
                raise ValueError("F1 comparator requires its validation-selected C")
            head = SubsetLinearHead(c=settings["C"], kind="concat").fit(a, y, observed)
            pred = head.predict(b)
            best_score = float(
                np.mean([roc_auc_score(vy, pred[:, j]) for j in range(pred.shape[1] - 1)])
            )
            head_meta = dict(config=settings, selected_C=settings["C"])
        elif family in {"concat_mlp", "hemis", "embracenet", "sfusion"}:
            neural_a, neural_observed, masks = _canonical_learned_inputs(
                a, scenario["sequence_indices"], observed
            )
            neural_b, _, _ = _canonical_learned_inputs(b, scenario["sequence_indices"])
            settings["validation_masks"] = masks if a.shape[1] == 2 else None
            result = fit_fusion(
                family, neural_a, y, neural_b, vy, settings, seed, observed_masks=neural_observed
            )
            head = result["model"]
            pred = (
                predict_fusion(head, neural_b)
                if a.shape[1] == 3
                else predict_subset_fusion(head, neural_b, masks)
            )
            best_score = result["val_mean_missing_auc"]
            head_meta = dict(
                config=result["config"],
                best_epoch=result["best_epoch"],
                parameter_count=result["parameter_count"],
            )
        else:
            raise ValueError(f"Unsupported selected fusion family: {family}")
        head_meta["selection_provenance"] = learned_comparator
    elif method == "E1":
        head = SubsetProbabilityEnsemble().fit(a, y, b, vy, observed)
        pred = head.predict(b)
        best_score = float(
            np.mean([roc_auc_score(vy, pred[:, j]) for j in range(pred.shape[1] - 1)])
        )
        head_meta = dict(trials=head.trials, selected_C=head.c_values)
    elif scenario["head"] == "mean_mlp":
        if a.shape[1] != 3 or source_only:
            raise ValueError("Matched MLP control requires three-space all-subset task")
        best_score, best_result, trials = -np.inf, None, []
        candidates = (
            [head_config]
            if head_config is not None
            else [
                dict(learning_rate=lr, weight_decay=wd, hidden_size=hidden)
                for lr, wd, hidden in itertools.product((1e-4, 1e-3), (1e-4, 1e-2), (64, 128))
            ]
        )
        for candidate in candidates:
            result = fit_fusion(
                "mean_mlp",
                a,
                y,
                b,
                vy,
                candidate,
                seed,
                observed_masks=observed,
            )
            trials.append(
                dict(config=result["config"], val_mean_missing_auc=result["val_mean_missing_auc"])
            )
            if result["val_mean_missing_auc"] > best_score + 1e-12:
                best_score, best_result = result["val_mean_missing_auc"], result
        head, pred = best_result["model"], predict_fusion(best_result["model"], b)
        head_meta = dict(
            trials=trials,
            head_config=best_result["config"],
            best_epoch=best_result["best_epoch"],
            parameter_count=best_result["parameter_count"],
        )
    else:
        head, pred, trials, best_score = _select_head(a, y, b, vy, observed, source_only)
        head_meta = dict(trials=trials, selected_C=head.c)
    bundle = ExtensionBundle(scenario, scaler, alignment, head)
    return (
        bundle,
        pred,
        dict(
            validation_selection_auroc=best_score,
            observed_sequence_counts=scaler.observed_counts,
            complete_bags=len(complete),
            alignment_pair_indices=paired_indices.tolist(),
            correspondence=correspondence,
            alignment_options=options,
            alignment_diagnostics=alignment.diagnostics,
            observed_training_geometry=geometry,
            head=head_meta,
            hidden_training_inputs_used=False,
            train_visibility_sha256=hashlib.sha256(observed.tobytes()).hexdigest(),
        ),
    )


def scenario_features(cohort, scenario):
    if scenario["head"] in {"attention_mil", "mean_mil"}:
        return cohort.features
    return cohort.patient_features(pooling=scenario["pooling"], levels=scenario["levels"])


def _methods(scenario):
    if scenario["head"] in {"attention_mil", "mean_mil"}:
        return ("MIL",)
    if scenario["group"] == "distillation":
        return ("DISTILL",)
    if scenario["source_only"] or scenario["head"] == "mean_mlp":
        return ("RAW", "GPA", "GCPA")
    if scenario["group"] in {
        "dimension",
        "spaces",
        "positions",
        "slice_pooling",
        "slice_levels",
        "incomplete_train",
        "center_holdout",
    }:
        return ("RAW", "E1", "GPA", "GCPA")
    return ("GPA", "GCPA")


def _selection_fingerprint(cohort, scenario, method, seed, train_idx, val_idx):
    return dict(
        features=cohort.source_hash,
        code=extension_code_hashes(),
        scenario=scenario,
        method=method,
        seed=seed,
        train_patient_ids=[cohort.rows[i]["patient_id"] for i in train_idx],
        validation_patient_ids=[cohort.rows[i]["patient_id"] for i in val_idx],
        training_labels=cohort.labels(train_idx).tolist(),
        validation_labels=cohort.labels(val_idx).tolist(),
    )


def select_center_comparator(cohort, scenario, directory):
    """Choose family/config exclusively within the two source centers.

    Global main-B selection is intentionally inadmissible: its validation pool
    contains patients from the center that is held out in this experiment.
    """
    from .neural_runner import select_cohort

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    train_idx, val_idx, _ = scenario_split(cohort, scenario)
    fingerprint = _selection_fingerprint(
        cohort, scenario, "CENTER_FAMILY_SELECTION", 11, train_idx, val_idx
    )
    choice_path = directory / "choice.json"
    if choice_path.exists():
        choice = json.loads(choice_path.read_text())
        if choice["fingerprint"] != fingerprint:
            raise ValueError("Center-specific comparator selection became stale")
        for kind, expected in choice["neural_selection_hashes"].items():
            if sha256(directory / kind / "selection.json") != expected:
                raise ValueError("Center-specific neural family artifact changed")
        return dict(choice["binding"], source_selection_sha256=sha256(choice_path))
    train_set, val_set = set(train_idx.tolist()), set(val_idx.tolist())
    rows = []
    for i, row in enumerate(cohort.rows):
        # Held-out center and original test rows cannot enter either development split.
        rows.append(
            dict(row, split="train" if i in train_set else "val" if i in val_set else "unused")
        )
    source_cohort = Cohort(cohort.features, rows, cohort.source_hash, cohort.feature_path)
    candidates, selection_hashes = [], {}
    for family in ("concat_mlp", "hemis", "embracenet", "sfusion"):
        selected = select_cohort(family, source_cohort, directory / family, seeds=(11,))
        selected_trial = selected["trials"][selected["selected_trial"]]
        candidates.append(
            dict(
                family=family,
                config=selected["selected_config"],
                validation_mean_missing_auroc=selected_trial["val_mean_missing_auc"],
                parameter_count=selected_trial["parameter_count"],
            )
        )
        selection_hashes[family] = sha256(directory / family / "selection.json")
    x = scenario_features(cohort, scenario)
    train, y, val, vy = x[train_idx], cohort.labels(train_idx), x[val_idx], cohort.labels(val_idx)
    f1_trials = []
    for c in C_GRID:
        internal = dict(family="F1", config={"C": c}, source_selection_sha256=_digest(fingerprint))
        bundle, prediction, info = fit_extension(
            scenario, "LEARNED", train, y, val, vy, learned_comparator=internal
        )
        f1_trials.append(
            dict(C=c, validation_mean_missing_auroc=info["validation_selection_auroc"])
        )
    f1 = max(f1_trials, key=lambda row: (row["validation_mean_missing_auroc"], -row["C"]))
    candidates.append(
        dict(
            family="F1",
            config={"C": f1["C"]},
            validation_mean_missing_auroc=f1["validation_mean_missing_auroc"],
            parameter_count=train.shape[-1] * 3 + 4,
        )
    )
    best = max(
        candidates, key=lambda row: (row["validation_mean_missing_auroc"], -row["parameter_count"])
    )
    binding = dict(
        family=best["family"],
        config=best["config"],
        selected_using="source_center_inner_validation_only",
        heldout_center=scenario["heldout_center"],
    )
    write_json(
        choice_path,
        dict(
            fingerprint=fingerprint,
            binding=binding,
            candidates=candidates,
            f1_trials=f1_trials,
            neural_selection_hashes=selection_hashes,
            original_test_labels_used=False,
            heldout_center_labels_used=False,
            source_train_patient_ids=[cohort.rows[i]["patient_id"] for i in train_idx],
            source_validation_patient_ids=[cohort.rows[i]["patient_id"] for i in val_idx],
        ),
    )
    return dict(binding, source_selection_sha256=sha256(choice_path))


def select_extensions(
    cohort,
    output_dir=None,
    preset_names=None,
    seeds=SEEDS,
    no_positions_cohort=None,
    learned_comparator=None,
):
    directory = Path(output_dir or ROOT / "outputs/experiments/extensions")
    records = []
    center_bindings = {}
    chosen = presets()
    if preset_names:
        requested = set(preset_names)
        chosen = [s for s in chosen if s["id"] in requested or s["group"] in requested]
        matched = {s["id"] for s in chosen} | {s["group"] for s in chosen}
        if requested - matched:
            raise ValueError(f"Unknown scenario/group: {requested - matched}")
    for scenario in chosen:
        active = cohort
        if not scenario["positions"]:
            active = no_positions_cohort or load_cohort(cohort.feature_path.parent, positions=False)
            keys = ("patient_id", "split", "label")
            if [tuple(r[k] for k in keys) for r in active.rows] != [
                tuple(r[k] for k in keys) for r in cohort.rows
            ]:
                raise ValueError("No-position patient order differs")
        train_idx, val_idx, eval_idx = scenario_split(active, scenario)
        features = scenario_features(active, scenario)
        x, y = features[train_idx], active.labels(train_idx)
        val, vy = features[val_idx], active.labels(val_idx)
        methods = list(_methods(scenario))
        scenario_comparator = learned_comparator
        if scenario["heldout_center"] is not None:
            scenario_comparator = select_center_comparator(
                active, scenario, directory / scenario["id"] / "_comparator_selection"
            )
            center_bindings[scenario["heldout_center"]] = scenario_comparator
        supports_learned = scenario["group"] in {
            "dimension",
            "spaces",
            "positions",
            "slice_pooling",
            "slice_levels",
            "incomplete_train",
            "center_holdout",
        }
        if scenario_comparator is not None and supports_learned:
            if not scenario_comparator.get("source_selection_sha256"):
                raise ValueError(
                    "Strongest fusion binding requires its validation-selection SHA256"
                )
            methods.append("LEARNED")
        for method in methods:
            method_seeds = (
                seeds
                if method in {"GCPA", "DISTILL", "LEARNED", "MIL"} or scenario["head"] == "mean_mlp"
                else seeds[:1]
            )
            for seed in method_seeds:
                folder = directory / scenario["id"] / method / f"seed_{seed}"
                fingerprint = _selection_fingerprint(
                    active, scenario, method, seed, train_idx, val_idx
                )
                resolved_head_config = None
                if (
                    scenario["head"] in {"mean_mlp", "attention_mil", "mean_mil"}
                    and seed != seeds[0]
                ):
                    first_seed_file = (
                        directory / scenario["id"] / method / f"seed_{seeds[0]}" / "selection.json"
                    )
                    first = json.loads(first_seed_file.read_text())
                    resolved_head_config = first["details"]["head"]["head_config"]
                fingerprint["resolved_head_config"] = resolved_head_config
                fingerprint["learned_comparator"] = (
                    scenario_comparator if method == "LEARNED" else None
                )
                path = folder / "selection.json"
                if path.exists():
                    record = json.loads(path.read_text())
                    if record["fingerprint"] != fingerprint:
                        raise ValueError(
                            f"Stale extension selection in {folder}; use a new directory"
                        )
                    if (
                        sha256(folder / "bundle.joblib") != record["bundle_sha256"]
                        or sha256(folder / "val_pred.npy") != record["val_prediction_sha256"]
                    ):
                        raise ValueError("Extension checkpoint/prediction hash mismatch")
                    records.append(record)
                    continue
                start = time.monotonic()
                print(f"Select extension {scenario['id']}/{method}/{seed}", flush=True)
                bundle, pred, info = fit_extension(
                    scenario,
                    method,
                    x,
                    y,
                    val,
                    vy,
                    seed,
                    resolved_head_config,
                    scenario_comparator if method == "LEARNED" else None,
                )
                folder.mkdir(parents=True, exist_ok=True)
                joblib.dump(bundle, folder / "bundle.joblib", compress=3)
                np.save(folder / "val_pred.npy", pred)
                names = (
                    ["t2w"]
                    if scenario["source_only"]
                    else subset_names(scenario["sequence_indices"])
                )
                threshold = locked_threshold(vy, pred)
                metadata = dict(
                    id=f"{scenario['id']}/{method}/seed_{seed}",
                    scenario=scenario,
                    method=method,
                    seed=seed,
                    directory=str(folder),
                    fingerprint=fingerprint,
                    train_patient_ids=[active.rows[i]["patient_id"] for i in train_idx],
                    val_patient_ids=[active.rows[i]["patient_id"] for i in val_idx],
                    evaluation_patient_ids=[active.rows[i]["patient_id"] for i in eval_idx],
                    subset_names=names,
                    threshold=threshold,
                    validation_metrics=[
                        dict(available_set=names[j], **binary_metrics(vy, pred[:, j], threshold))
                        for j in range(len(names))
                    ],
                    source_center_original_test_patients_used=False,
                    test_labels_used_for_selection=False,
                    feature_sha256=active.source_hash,
                    primary_feature_sha256=cohort.source_hash,
                    bundle_sha256=sha256(folder / "bundle.joblib"),
                    val_prediction_sha256=sha256(folder / "val_pred.npy"),
                    training_seconds=time.monotonic() - start,
                    details=info,
                )
                write_json(path, metadata)
                records.append(metadata)
    index_path = directory / "selection_index.json"
    if index_path.exists():
        old_index = json.loads(index_path.read_text())
        if old_index["primary_feature_sha256"] != cohort.source_hash:
            raise ValueError("Existing extension index belongs to another feature cache")
        existing = {r["id"]: r for r in old_index["records"]}
        existing.update({r["id"]: r for r in records})
        index_records = [existing[key] for key in sorted(existing)]
    else:
        index_records = records
    write_json(
        index_path,
        dict(
            status="selected_without_test_predictions",
            records=index_records,
            primary_feature_sha256=cohort.source_hash,
            learned_comparator=learned_comparator,
            center_specific_comparator_bindings=center_bindings,
            unchanged_baseline_groups=["budget", "correspondence", "trust"],
            unchanged_baseline_reference=learned_comparator,
            strongest_fusion_binding_complete=learned_comparator is not None,
        ),
    )
    return records


def predict_extension_bundle(folder, x):
    folder = Path(folder)
    info = json.loads((folder / "selection.json").read_text())
    if info["fingerprint"]["code"] != extension_code_hashes():
        raise ValueError("Extension implementation changed after selection")
    if sha256(folder / "bundle.joblib") != info["bundle_sha256"]:
        raise ValueError("Extension checkpoint differs from selection")
    bundle = joblib.load(folder / "bundle.joblib")
    sequence_indices = info["scenario"]["sequence_indices"]
    # source-only bundle never inspects non-T2 values, even if caller caches all.
    if info["scenario"]["source_only"]:
        return bundle.predict_t2(np.asarray(x)[:, 0])
    return bundle.predict(np.asarray(x)[:, sequence_indices])


def evaluate_extensions(cohort, lock_path, output_dir=None, no_positions_cohort=None):
    """Predict/evaluate every locked extension, without fitting or selecting."""
    directory = Path(output_dir or ROOT / "outputs/experiments/extensions")
    index = json.loads((directory / "selection_index.json").read_text())
    lock = json.loads(Path(lock_path).read_text())
    if lock.get("feature_sha256") != cohort.source_hash:
        raise ValueError("Feature cache differs from global pretest lock")
    metrics = []
    predictions = []
    # Validate the whole requested suite before reading any evaluation labels.
    for item in index["records"]:
        folder = Path(item["directory"])
        if lock.get("extension_bundles", {}).get(item["id"]) != sha256(folder / "selection.json"):
            raise ValueError(f"Extension not included in pretest lock: {item['id']}")
        if json.loads((folder / "selection.json").read_text()) != item:
            raise ValueError("Extension index differs from the locked selection")
        if item["fingerprint"]["code"] != extension_code_hashes():
            raise ValueError("Extension implementation changed after selection")
        if sha256(folder / "bundle.joblib") != item["bundle_sha256"]:
            raise ValueError("Extension checkpoint differs from locked selection")
    for item in index["records"]:
        folder = Path(item["directory"])
        scenario = item["scenario"]
        active = cohort
        if not scenario["positions"]:
            active = no_positions_cohort or load_cohort(cohort.feature_path.parent, positions=False)
        if active.source_hash != item["feature_sha256"]:
            raise ValueError("Extension feature cache changed")
        lookup = {row["patient_id"]: i for i, row in enumerate(active.rows)}
        indices = np.array([lookup[patient] for patient in item["evaluation_patient_ids"]])
        x = scenario_features(active, scenario)[indices]
        y = active.labels(indices)
        p = predict_extension_bundle(folder, x)
        np.save(folder / "test_pred.npy", p)
        for j, name in enumerate(item["subset_names"]):
            metrics.append(
                dict(
                    experiment=item["id"],
                    group=scenario["group"],
                    method=item["method"],
                    seed=item["seed"],
                    available_set=name,
                    evaluation_patients=len(indices),
                    **binary_metrics(y, p[:, j], item["threshold"]),
                )
            )
            for i, row_index in enumerate(indices):
                predictions.append(
                    dict(
                        patient_id=active.rows[row_index]["patient_id"],
                        experiment=item["id"],
                        method=item["method"],
                        seed=item["seed"],
                        available_set=name,
                        y_true=int(y[i]),
                        p=float(p[i, j]),
                    )
                )
    write_csv(directory / "metrics.csv", metrics)
    write_csv(directory / "predictions.csv", predictions)
    write_json(
        directory / "evaluation_report.json",
        dict(
            status="locked_test_evaluation",
            pretest_lock_sha256=sha256(lock_path),
            conditions=len(index["records"]),
            metric_rows=len(metrics),
        ),
    )
    return metrics


class AttentionMILClassifier(torch.nn.Module):
    """Sequence-specific gated attention over frozen slices, bag diagnosis only.

    Attention pooling follows Ilse et al., ICML 2018 (arXiv:1802.04712).
    Three trainable projections and a shared available-sequence mean/head adapt
    that mechanism to the patient-level missing-sequence classification task.
    """

    def __init__(self, input_dim=384, hidden_size=64, dropout=0.2, pooling="attention"):
        super().__init__()
        if pooling not in {"attention", "mean"}:
            raise ValueError("MIL pooling must be attention or mean")
        self.pooling = pooling
        self.projections = torch.nn.ModuleList(
            [
                torch.nn.Sequential(torch.nn.Linear(input_dim, hidden_size), torch.nn.ReLU())
                for _ in range(3)
            ]
        )
        self.attention_v = torch.nn.ModuleList(
            [torch.nn.Linear(hidden_size, hidden_size) for _ in range(3)]
        )
        self.attention_u = torch.nn.ModuleList(
            [torch.nn.Linear(hidden_size, hidden_size) for _ in range(3)]
        )
        self.attention_w = torch.nn.ModuleList([torch.nn.Linear(hidden_size, 1) for _ in range(3)])
        if pooling == "mean":
            self.attention_v.requires_grad_(False)
            self.attention_u.requires_grad_(False)
            self.attention_w.requires_grad_(False)
        self.head = torch.nn.Sequential(
            torch.nn.Linear(hidden_size, hidden_size),
            torch.nn.ReLU(),
            torch.nn.Dropout(dropout),
            torch.nn.Linear(hidden_size, 1),
        )

    def forward(self, x, available):
        if x.ndim != 4 or x.shape[1] != 3:
            raise ValueError("MIL expects [patients,3,slices,dimension]")
        if (
            available.shape != x.shape[:2]
            or available.dtype != torch.bool
            or not available.any(1).all()
        ):
            raise ValueError("MIL requires nonempty boolean available [patients,3]")
        if not torch.isfinite(x[available]).all():
            raise ValueError("Observed slice features must be finite")
        x = torch.where(available[:, :, None, None], x, 0.0)
        pooled = []
        for m in range(3):
            h = self.projections[m](x[:, m])
            if self.pooling == "attention":
                score = self.attention_w[m](
                    torch.tanh(self.attention_v[m](h)) * torch.sigmoid(self.attention_u[m](h))
                )
                pooled.append((h * score.softmax(1)).sum(1))
            else:
                pooled.append(h.mean(1))
        branches = torch.stack(pooled, 1)
        branches = torch.where(available[:, :, None], branches, 0.0)
        fused = branches.sum(1) / available.sum(1, keepdim=True)
        return self.head(fused).squeeze(-1)


@torch.inference_mode()
def predict_mil(model, x, batch_size=128):
    model.eval()
    x = torch.as_tensor(x, dtype=torch.float32)
    masks = torch.tensor([[m in s for m in range(3)] for s in view_subsets(3)], dtype=torch.bool)
    result = []
    for start in range(0, len(x), batch_size):
        batch = x[start : start + batch_size]
        expanded = batch[:, None].expand(-1, 7, -1, -1, -1).reshape(-1, *x.shape[1:])
        available = masks[None].expand(len(batch), -1, -1).reshape(-1, 3)
        result.append(model(expanded, available).sigmoid().reshape(len(batch), 7).numpy())
    return np.concatenate(result)


@dataclass
class MILBundle:
    scenario: dict
    scaler: ObservedStandardizer
    head: AttentionMILClassifier

    def representation(self, x):
        x = np.asarray(x)
        n, m, s, d = x.shape
        normalized = self.scaler.transform(x.transpose(0, 2, 1, 3).reshape(n * s, m, d))
        return normalized.reshape(n, s, m, d).transpose(0, 2, 1, 3).astype(np.float32)

    def predict(self, x):
        return predict_mil(self.head, self.representation(x))


def fit_mil_scenario(scenario, x, y, val, vy, seed=11, head_config=None):
    from copy import deepcopy

    from .fusion import subset_masks

    x = np.asarray(x)
    n, m, s, d = x.shape
    scaler = ObservedStandardizer().fit(x.transpose(0, 2, 1, 3).reshape(n * s, m, d))

    def normalize_slices(values):
        n, m, s, d = values.shape
        return (
            scaler.transform(values.transpose(0, 2, 1, 3).reshape(n * s, m, d))
            .reshape(n, s, m, d)
            .transpose(0, 2, 1, 3)
            .astype(np.float32)
        )

    a, b = normalize_slices(x), normalize_slices(np.asarray(val))
    train = torch.from_numpy(a)
    y_tensor = torch.as_tensor(y, dtype=torch.float32)
    masks = subset_masks()
    pooling = "attention" if scenario["head"] == "attention_mil" else "mean"
    candidates = (
        [head_config]
        if head_config is not None
        else [
            dict(
                learning_rate=lr,
                weight_decay=wd,
                hidden_size=hidden,
                max_epochs=200,
                patience=20,
                batch_size=128,
            )
            for lr, wd, hidden in itertools.product((1e-4, 1e-3), (1e-4, 1e-2), (64, 128))
        ]
    )
    selected = None
    selected_score = -np.inf
    trials = []
    for config in candidates:
        torch.manual_seed(seed)
        model = AttentionMILClassifier(d, config["hidden_size"], 0.2, pooling)
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=config["learning_rate"], weight_decay=config["weight_decay"]
        )
        best_score, best_state, best_epoch, stale = -np.inf, None, 0, 0
        history = []
        for epoch in range(1, config.get("max_epochs", 200) + 1):
            model.train()
            order = torch.randperm(n)
            loss_sum = 0.0
            for start in range(0, n, config.get("batch_size", 128)):
                indices = order[start : start + config.get("batch_size", 128)]
                batch = train[indices]
                expanded = batch[:, None].expand(-1, 7, -1, -1, -1).reshape(-1, *train.shape[1:])
                available = masks[None].expand(len(batch), -1, -1).reshape(-1, 3)
                labels = y_tensor[indices, None].expand(-1, 7)
                optimizer.zero_grad(set_to_none=True)
                logits = model(expanded, available).reshape(len(batch), 7)
                loss = (
                    torch.nn.functional.binary_cross_entropy_with_logits(
                        logits, labels, reduction="none"
                    )
                    .mean(1)
                    .mean()
                )
                if not torch.isfinite(loss):
                    raise RuntimeError("Nonfinite MIL optimization loss")
                loss.backward()
                optimizer.step()
                loss_sum += float(loss.detach()) * len(batch)
            prediction = predict_mil(model, b)
            score = float(np.mean([roc_auc_score(vy, prediction[:, j]) for j in range(6)]))
            history.append(dict(epoch=epoch, train_bce=loss_sum / n, val_mean_missing_auroc=score))
            if score > best_score + 1e-12:
                best_score, best_state, best_epoch, stale = (
                    score,
                    deepcopy(model.state_dict()),
                    epoch,
                    0,
                )
            else:
                stale += 1
            if stale >= config.get("patience", 20):
                break
        model.load_state_dict(best_state)
        model.eval()
        trials.append(
            dict(
                config=config,
                validation_mean_missing_auroc=best_score,
                best_epoch=best_epoch,
                history=history,
            )
        )
        if best_score > selected_score + 1e-12:
            selected, selected_score = (model, config, best_epoch), best_score
    model, config, epoch = selected
    bundle = MILBundle(scenario, scaler, model)
    return (
        bundle,
        predict_mil(model, b),
        dict(
            validation_selection_auroc=selected_score,
            head=dict(
                head_config=config,
                best_epoch=epoch,
                trials=trials,
                parameter_count=sum(p.numel() for p in model.parameters() if p.requires_grad),
            ),
            frozen_encoder_features=True,
            slice_labels_used=False,
            scaler_fitted_patients=len(x),
            pooling=pooling,
            attention_source="https://arxiv.org/abs/1802.04712",
        ),
    )
