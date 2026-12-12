"""Train/validation selection and cross-fitted predictions for fusion baselines.

Test evaluation is a separate explicit action requiring the global pretest lock.
Scientific model logic remains in fusion.py; this module owns checkpoint/resume
and patient-level train/validation/OOF lifecycle, never encoder extraction.
"""

import hashlib
import itertools
import json
from datetime import datetime, timezone
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from .data import ROOT, load_cohort, sha256, write_json
from .fusion import FusionClassifier, fit_fusion, predict_fusion

SEEDS = (11, 23, 47, 71, 101)
KINDS = ("concat_mlp", "hemis", "embracenet", "sfusion")


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def implementation_hash():
    files = [
        Path(__file__),
        Path(__file__).with_name("fusion.py"),
        Path(__file__).with_name("data.py"),
    ]
    return _digest({path.name: sha256(path) for path in files})


def fit_standardizer(x):
    """Fit independent sequence-coordinate means/scales on supplied train rows."""
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 3 or x.shape[1] != 3 or not len(x) or not np.isfinite(x).all():
        raise ValueError("Expected finite nonempty train features [N,3,D]")
    mean = x.mean(0)
    scale = x.std(0)
    scale = np.where(scale < 1e-6, 1.0, scale)
    return mean, scale


def standardize(x, mean, scale):
    return ((np.asarray(x, dtype=np.float64) - mean) / scale).astype(np.float32)


def default_grid():
    return [
        dict(
            learning_rate=lr,
            weight_decay=wd,
            hidden_size=hidden,
            dropout=0.2,
            max_epochs=200,
            patience=20,
            batch_size=128,
            embrace_samples=32,
            device="cpu",
            selection_every=1,
        )
        for lr, wd, hidden in itertools.product((1e-4, 1e-3), (1e-4, 1e-2), (64, 128))
    ]


def _array_atomic(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as stream:
        np.save(stream, value, allow_pickle=False)
    temporary.replace(path)


def _checkpoint_atomic(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(value, temporary)
    temporary.replace(path)


def _save_fit(directory, result, mean, scale, val_prediction, fingerprint, fit_patient_ids):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        "model_config": result["model"].config,
        "model_state": {
            key: value.detach().cpu() for key, value in result["model"].state_dict().items()
        },
        "scaler_mean": torch.tensor(mean),
        "scaler_scale": torch.tensor(scale),
        "fit_settings": result["config"],
        "seed": result["seed"],
        "selected_epochs": result["best_epoch"],
        "fingerprint": fingerprint,
    }
    _checkpoint_atomic(directory / "checkpoint.pt", checkpoint)
    if val_prediction is not None:
        _array_atomic(directory / "val_pred.npy", val_prediction)
    metadata = {
        "fingerprint": fingerprint,
        "model_config": result["model"].config,
        "config": result["config"],
        "seed": result["seed"],
        "best_epoch": result["best_epoch"],
        "val_mean_missing_auc": result["val_mean_missing_auc"],
        "history": result["history"],
        "training_seconds": result["training_seconds"],
        "parameter_count": result["parameter_count"],
        "fit_patient_ids": list(fit_patient_ids),
        "checkpoint_sha256": sha256(directory / "checkpoint.pt"),
    }
    if val_prediction is not None:
        metadata["val_prediction_sha256"] = sha256(directory / "val_pred.npy")
    write_json(directory / "fit.json", metadata)
    return metadata


def _load_completed_fit(directory, fingerprint, overwrite=False):
    directory = Path(directory)
    metadata_path = directory / "fit.json"
    if not metadata_path.exists():
        return None
    metadata = json.loads(metadata_path.read_text())
    if metadata.get("fingerprint") != fingerprint:
        if overwrite:
            return None
        raise ValueError(
            f"Stale fit in {directory}; explicitly request --overwrite or a new output path"
        )
    if sha256(directory / "checkpoint.pt") != metadata["checkpoint_sha256"]:
        raise ValueError(f"Checkpoint hash mismatch: {directory}")
    if "val_prediction_sha256" in metadata:
        if sha256(directory / "val_pred.npy") != metadata["val_prediction_sha256"]:
            raise ValueError(f"Prediction hash mismatch: {directory}")
    return metadata


def _load_model(directory):
    directory = Path(directory)
    metadata = json.loads((directory / "fit.json").read_text())
    if sha256(directory / "checkpoint.pt") != metadata["checkpoint_sha256"]:
        raise ValueError(f"Checkpoint hash mismatch in {directory}")
    checkpoint = torch.load(directory / "checkpoint.pt", weights_only=True, map_location="cpu")
    if checkpoint["fingerprint"] != metadata["fingerprint"]:
        raise ValueError("Checkpoint/metadata fingerprint mismatch")
    model = FusionClassifier(**checkpoint["model_config"])
    model.load_state_dict(checkpoint["model_state"], strict=True)
    model.eval()
    return model, checkpoint["scaler_mean"].numpy(), checkpoint["scaler_scale"].numpy()


def run_neural_selection(kind, features_dir=None, output_dir=None, seeds=SEEDS, overwrite=False):
    """Resolve all hyperparameters from train+validation only; no test predictions."""
    cohort = load_cohort(features_dir)
    return select_cohort(kind, cohort, output_dir, seeds, overwrite)


def select_cohort(kind, cohort, output_dir=None, seeds=SEEDS, overwrite=False, grid=None):
    """Explicit cohort variant supports narrow integration tests; CLI uses full cohort."""
    if kind not in KINDS:
        raise ValueError(f"Expected one of {KINDS}")
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Require nonempty unique seeds")
    directory = Path(output_dir or ROOT / "outputs/experiments/B/neural" / kind)
    directory.mkdir(parents=True, exist_ok=True)
    x = cohort.patient_features()
    train_idx, val_idx = cohort.indices("train"), cohort.indices("val")
    y_train, y_val = cohort.labels(train_idx), cohort.labels(val_idx)
    mean, scale = fit_standardizer(x[train_idx])
    x_train = standardize(x[train_idx], mean, scale)
    x_val = standardize(x[val_idx], mean, scale)
    train_ids = [cohort.rows[i]["patient_id"] for i in train_idx]
    val_ids = [cohort.rows[i]["patient_id"] for i in val_idx]
    grid = grid if grid is not None else default_grid()
    source_audit_path = ROOT / "outputs/reference_audit/fusion_sources.json"
    common = {
        "kind": kind,
        "feature_sha256": cohort.source_hash,
        "implementation_sha256": implementation_hash(),
        "train_patients": train_ids,
        "val_patients": val_ids,
        "train_labels": y_train.tolist(),
        "val_labels": y_val.tolist(),
        "selection_metric": "validation_mean_missing_AUROC",
        "seeds": list(seeds),
        "sources_sha256": sha256(source_audit_path) if source_audit_path.exists() else None,
        "extraction_provenance": cohort.provenance,
        "runtime_versions": {"numpy": np.__version__, "torch": torch.__version__},
    }
    run_fingerprint = _digest(dict(common=common, grid=grid))
    selection_path = directory / "selection.json"
    if selection_path.exists():
        previous = json.loads(selection_path.read_text())
        if previous.get("run_fingerprint") == run_fingerprint:
            for entry in [*previous["trials"], *previous["seeds"]]:
                entry_dir = Path(entry["directory"])
                metadata = _load_completed_fit(entry_dir, entry["fingerprint"])
                if metadata is None or metadata["checkpoint_sha256"] != entry["checkpoint_sha256"]:
                    raise ValueError("Previously selected checkpoint changed")
            print(f"{kind}: verified complete train/validation selection, reusing", flush=True)
            return previous
        if not overwrite:
            raise ValueError(
                "Selection inputs/code changed; choose a new output path or --overwrite"
            )
    trials = []
    start = monotonic()
    for index, config in enumerate(grid):
        trial_dir = directory / "trials" / f"trial_{index:02d}"
        fingerprint = _digest(dict(common=common, config=config, seed=seeds[0], phase="selection"))
        metadata = _load_completed_fit(trial_dir, fingerprint, overwrite)
        if metadata is None:
            result = fit_fusion(kind, x_train, y_train, x_val, y_val, config, seed=seeds[0])
            prediction = predict_fusion(result["model"], x_val)
            metadata = _save_fit(trial_dir, result, mean, scale, prediction, fingerprint, train_ids)
        trials.append(dict(index=index, directory=str(trial_dir), **metadata))
        print(
            f"{kind} trial {index + 1}/{len(grid)} "
            f"val={metadata['val_mean_missing_auc']:.4f} epoch={metadata['best_epoch']}",
            flush=True,
        )
    selected = min(
        trials,
        key=lambda row: (-row["val_mean_missing_auc"], row["parameter_count"], row["index"]),
    )
    selected_config = grid[selected["index"]]
    seed_results = []
    for seed in seeds:
        seed_dir = directory / f"seed_{seed}"
        fingerprint = _digest(dict(common=common, config=selected_config, seed=seed, phase="final"))
        metadata = _load_completed_fit(seed_dir, fingerprint, overwrite)
        if metadata is None:
            if seed == seeds[0]:
                # Reuse the selected first-seed fit, preserving exact selection outputs.
                trial = json.loads((Path(selected["directory"]) / "fit.json").read_text())
                model, _, _ = _load_model(selected["directory"])
                result = dict(
                    model=model,
                    config=trial["config"],
                    seed=seed,
                    best_epoch=trial["best_epoch"],
                    val_mean_missing_auc=trial["val_mean_missing_auc"],
                    history=trial["history"],
                    training_seconds=0.0,
                    parameter_count=trial["parameter_count"],
                )
                prediction = np.load(
                    Path(selected["directory"]) / "val_pred.npy", allow_pickle=False
                )
            else:
                result = fit_fusion(
                    kind, x_train, y_train, x_val, y_val, selected_config, seed=seed
                )
                prediction = predict_fusion(result["model"], x_val)
            metadata = _save_fit(seed_dir, result, mean, scale, prediction, fingerprint, train_ids)
        seed_results.append(dict(directory=str(seed_dir), **metadata))
        print(f"{kind} final seed={seed} val={metadata['val_mean_missing_auc']:.4f}", flush=True)
    selection = {
        "status": "selected_without_test_predictions",
        "kind": kind,
        "selected_at_utc": datetime.now(timezone.utc).isoformat(),
        "feature_sha256": cohort.source_hash,
        "implementation_sha256": implementation_hash(),
        "run_fingerprint": run_fingerprint,
        "fit_cohort": common,
        "sources_sha256": sha256(source_audit_path) if source_audit_path.exists() else None,
        "train_patient_ids": train_ids,
        "val_patient_ids": val_ids,
        "selection_metric": common["selection_metric"],
        "selection_seed": seeds[0],
        "selected_trial": selected["index"],
        "selected_config": selected_config,
        "trials": trials,
        "seeds": seed_results,
        "selection_seconds": monotonic() - start,
    }
    write_json(directory / "selection.json", selection)
    return selection


def predict_neural_bundle(directory, x_test):
    """Predict [seeds,N,7] using stored training scalers and frozen selected fits.

    The caller owns evaluation authorization/lock. This helper accepts features
    only, never labels and never selects a model based on the supplied inputs.
    """
    directory = Path(directory)
    selection = json.loads((directory / "selection.json").read_text())
    if selection["implementation_sha256"] != implementation_hash():
        raise ValueError("Implementation changed after neural selection; rerun selection")
    predictions = []
    for entry in selection["seeds"]:
        seed_dir = directory / f"seed_{entry['seed']}"
        if sha256(seed_dir / "checkpoint.pt") != entry["checkpoint_sha256"]:
            raise ValueError("Selected neural checkpoint changed after selection")
        model, mean, scale = _load_model(seed_dir)
        predictions.append(predict_fusion(model, standardize(x_test, mean, scale)))
    return np.stack(predictions)


def stratified_folds(y, n_splits=5, seed=11):
    """Return disjoint validation index arrays without requiring sklearn."""
    y = np.asarray(y)
    if n_splits < 2 or any((y == label).sum() < n_splits for label in (0, 1)):
        raise ValueError("Each binary class needs at least n_splits patients")
    rng = np.random.default_rng(seed)
    parts = []
    for label in (0, 1):
        indices = np.flatnonzero(y == label)
        rng.shuffle(indices)
        parts.append(np.array_split(indices, n_splits))
    return [np.sort(np.concatenate([parts[0][i], parts[1][i]])) for i in range(n_splits)]


def validate_selected_cohort(selection, cohort):
    common = selection["fit_cohort"]
    for split in ("train", "val"):
        indices = cohort.indices(split)
        if common[f"{split}_patients"] != [cohort.rows[i]["patient_id"] for i in indices]:
            raise ValueError("Neural selection patient/split identity changed")
        if common[f"{split}_labels"] != cohort.labels(indices).tolist():
            raise ValueError("Neural selection labels changed")
    if common["extraction_provenance"] != cohort.provenance:
        raise ValueError("Neural extraction provenance changed")
    if selection["implementation_sha256"] != implementation_hash():
        raise ValueError("Neural implementation changed")
    if selection["feature_sha256"] != cohort.source_hash:
        raise ValueError("Neural feature bytes changed")


def compute_neural_oof(directory, cohort=None, features_dir=None, overwrite=False):
    """Cross-fit training predictions for calibration, never in-sample outputs."""
    directory = Path(directory)
    cohort = cohort if cohort is not None else load_cohort(features_dir)
    selection = json.loads((directory / "selection.json").read_text())
    if selection["feature_sha256"] != cohort.source_hash:
        raise ValueError("OOF feature cache differs from selected cohort")
    if selection["implementation_sha256"] != implementation_hash():
        raise ValueError("Implementation changed after neural selection")
    validate_selected_cohort(selection, cohort)
    train_idx = cohort.indices("train")
    x, y = cohort.patient_features()[train_idx], cohort.labels(train_idx)
    ids = [cohort.rows[i]["patient_id"] for i in train_idx]
    if ids != selection["train_patient_ids"]:
        raise ValueError("OOF training order differs from selection")
    folds = stratified_folds(y)
    results = []
    fold_records = []
    for entry in selection["seeds"]:
        prediction = np.full((len(x), 7), np.nan)
        for fold_index, held_out in enumerate(folds):
            fit_idx = np.setdiff1d(np.arange(len(x)), held_out)
            fold_dir = directory / "oof" / f"seed_{entry['seed']}" / f"fold_{fold_index}"
            config = dict(selection["selected_config"], fixed_epochs=entry["best_epoch"])
            fingerprint = _digest(
                dict(
                    selection_sha256=sha256(directory / "selection.json"),
                    seed=entry["seed"],
                    fold=fold_index,
                    fit_indices=fit_idx.tolist(),
                    config=config,
                    phase="oof",
                )
            )
            metadata = _load_completed_fit(fold_dir, fingerprint, overwrite)
            if metadata is None:
                mean, scale = fit_standardizer(x[fit_idx])
                result = fit_fusion(
                    selection["kind"],
                    standardize(x[fit_idx], mean, scale),
                    y[fit_idx],
                    None,
                    None,
                    config,
                    seed=entry["seed"],
                )
                held_prediction = predict_fusion(
                    result["model"], standardize(x[held_out], mean, scale)
                )
                metadata = _save_fit(
                    fold_dir,
                    result,
                    mean,
                    scale,
                    held_prediction,
                    fingerprint,
                    [ids[i] for i in fit_idx],
                )
            prediction[held_out] = np.load(fold_dir / "val_pred.npy", allow_pickle=False)
            fold_records.append(
                dict(
                    seed=entry["seed"],
                    fold=fold_index,
                    held_out_patient_ids=[ids[i] for i in held_out],
                    fit_patient_ids=metadata["fit_patient_ids"],
                    checkpoint_sha256=metadata["checkpoint_sha256"],
                )
            )
            print(
                f"{selection['kind']} OOF seed={entry['seed']} fold={fold_index + 1}/5", flush=True
            )
        if not np.isfinite(prediction).all():
            raise RuntimeError("Incomplete/nonfinite OOF predictions")
        results.append(prediction)
    result = np.stack(results)
    _array_atomic(directory / "oof_pred.npy", result)
    write_json(
        directory / "oof_report.json",
        dict(
            status="verified_cross_fitted_training_predictions",
            patient_ids=ids,
            shape=list(result.shape),
            selection_sha256=sha256(directory / "selection.json"),
            feature_sha256=cohort.source_hash,
            folds=fold_records,
            predictions_sha256=sha256(directory / "oof_pred.npy"),
        ),
    )
    return result


def evaluate_neural_bundle(directory, lock_path, cohort=None, features_dir=None):
    """Explicit locked test prediction; no fitting, model selection, or metrics."""
    directory = Path(directory)
    lock = json.loads(Path(lock_path).read_text())
    selection = json.loads((directory / "selection.json").read_text())
    if lock.get("neural_bundles", {}).get(selection["kind"]) != sha256(
        directory / "selection.json"
    ):
        raise ValueError("Neural bundle was not included in the fixed pretest lock")
    cohort = cohort if cohort is not None else load_cohort(features_dir)
    if cohort.source_hash != lock.get("feature_sha256"):
        raise ValueError("Feature cache differs from pretest lock")
    if selection["feature_sha256"] != cohort.source_hash:
        raise ValueError("Feature cache differs from neural selection")
    indices = cohort.indices("test")
    prediction = predict_neural_bundle(directory, cohort.patient_features()[indices])
    _array_atomic(directory / "test_pred.npy", prediction)
    write_json(
        directory / "test_prediction_report.json",
        dict(
            status="locked_prediction_only",
            kind=selection["kind"],
            patient_ids=[cohort.rows[i]["patient_id"] for i in indices],
            shape=list(prediction.shape),
            lock_sha256=sha256(lock_path),
            selection_sha256=sha256(directory / "selection.json"),
            predictions_sha256=sha256(directory / "test_pred.npy"),
        ),
    )
    return prediction
