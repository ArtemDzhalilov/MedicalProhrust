"""Resumable train/validation selection for linear alignment and ensemble pipelines."""

import json
import resource
import time
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from .alignment import PairwiseMapping
from .alignment_cache import cached_alignment
from .classical import (
    C_GRID,
    LinearViews,
    Stacking,
    SubsetHeads,
    UnimodalProbes,
    logistic,
    oof_probe_logits,
    probability_ensemble,
    select_ensemble_weights,
    select_linear,
    select_stacking,
)
from .data import ROOT, sha256, write_json
from .metrics import SUBSETS, locked_threshold, mean_missing_auc

SEEDS = (11, 23, 47, 71, 101)
CORE_METHODS = (
    "RAW",
    "PW",
    "GPA",
    "GPA_UNIT",
    "GCCA",
    "GCPA",
    "GCPA_RESCALE",
    "F1",
    "O",
    "E1",
    "E2",
    "E3",
    "GCPA_E1",
    "GCPA_E3",
)


def normalize(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-8)


def code_hashes():
    files = [
        Path(__file__),
        Path(__file__).with_name("alignment.py"),
        Path(__file__).with_name("alignment_cache.py"),
        Path(__file__).with_name("classical.py"),
        Path(__file__).with_name("metrics.py"),
        Path(__file__).with_name("data.py"),
    ]
    return {str(p.relative_to(ROOT)): sha256(p) for p in files}


@dataclass
class CoreBundle:
    method: str
    alignment: object = None
    head: object = None
    probes: object = None
    weights: object = None
    stack: object = None
    unit: bool = False
    alignment_options: dict = None

    def representation(self, x):
        z = self.alignment.transform(x) if self.alignment is not None else x
        return normalize(z) if self.unit else z

    def predict(self, x):
        z = self.representation(x)
        if self.head is not None:
            return self.head.predict(z)
        if self.stack is not None:
            return self.stack.predict(self.probes.logits(z))
        return probability_ensemble(self.probes.probabilities(z), self.weights)


def fit_core_bundle(method, x_train, y_train, x_val, y_val, seed=11, shared_alignment=None):
    started = time.monotonic()
    if method in {"E1", "E2", "E3"}:
        bundle = CoreBundle(method)
    else:
        alignment_method = {
            "F1": "RAW",
            "O": "RAW",
            "GPA_UNIT": "GPA",
            "GCPA_RESCALE": "GCPA",
            "GCPA_E1": "GCPA",
            "GCPA_E3": "GCPA",
        }.get(method, method)
        options = {"method": alignment_method, "seed": seed}
        if method == "GCPA_RESCALE":
            options["gcpa_rescale"] = True
        alignment = shared_alignment or cached_alignment(x_train, options)
        bundle = CoreBundle(
            method, alignment=alignment, unit=method == "GPA_UNIT", alignment_options=options
        )
    a, b = bundle.representation(x_train), bundle.representation(x_val)
    metadata = {"method": method, "seed": seed}
    if method.endswith(("E1", "E2", "E3")) or method in {"E1", "E2", "E3"}:
        bundle.probes = UnimodalProbes().fit(a, y_train, b, y_val)
        metadata["probe_C"] = bundle.probes.c_values
        metadata["trials"] = bundle.probes.trials
        if method == "E2":
            bundle.weights, trials = select_ensemble_weights(y_val, bundle.probes.probabilities(b))
            metadata["ensemble_trials"] = trials
            metadata["ensemble_weights"] = bundle.weights.tolist()
        if method.endswith("E3"):
            # Refit EVERYTHING in each patient fold, including any alignment.
            oof, folds = bundle_oof_logits(bundle, x_train, y_train, seed)
            bundle.stack, p, trials = select_stacking(oof, y_train, bundle.probes.logits(b), y_val)
            metadata["stacking_trials"] = trials
            metadata["stacking_C"] = bundle.stack.c
            metadata["oof_folds"] = folds.tolist()
            metadata["oof_logit_sha256"] = __import__("hashlib").sha256(oof.tobytes()).hexdigest()
    elif method == "O":
        bundle.head = SubsetHeads().fit(a, y_train, b, y_val)
        metadata.update(selected_C=bundle.head.c_values, trials=bundle.head.trials)
    else:
        selected = select_linear(
            a, y_train, b, y_val, kind="concat" if method == "F1" else "shared"
        )
        bundle.head = selected["model"]
        metadata.update(selected_C=selected["selected_C"], trials=selected["trials"])
    prediction = bundle.predict(x_val)
    metadata.update(
        validation_mean_missing_auroc=mean_missing_auc(y_val, prediction),
        threshold=locked_threshold(y_val, prediction),
        training_seconds=time.monotonic() - started,
        process_peak_rss_bytes=int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
        alignment=bundle.alignment.diagnostics if bundle.alignment is not None else None,
    )
    return bundle, prediction, metadata


def bundle_oof_logits(bundle, x, y, seed=11):
    if bundle.alignment is None:
        return oof_probe_logits(x, y, bundle.probes.c_values, seed)
    result, fold_ids = np.empty((len(x), 3)), np.full(len(x), -1)
    for fold, (train, holdout) in enumerate(
        StratifiedKFold(5, shuffle=True, random_state=seed).split(x, y)
    ):
        alignment = cached_alignment(x[train], bundle.alignment_options)
        a, b = alignment.transform(x[train]), alignment.transform(x[holdout])
        if bundle.unit:
            a, b = normalize(a), normalize(b)
        probes = UnimodalProbes().fit_fixed(a, y[train], bundle.probes.c_values)
        result[holdout] = probes.logits(b)
        fold_ids[holdout] = fold
    return result, fold_ids


def refit_bundle(selected, x, y, seed=11):
    """Fixed hyperparameters, no validation labels in a calibration fold."""
    result = CoreBundle(
        selected.method, unit=selected.unit, alignment_options=selected.alignment_options
    )
    if selected.alignment is not None:
        result.alignment = cached_alignment(x, selected.alignment_options)
    z = result.representation(x)
    if selected.head is not None:
        if isinstance(selected.head, LinearViews):
            result.head = LinearViews(selected.head.kind, selected.head.c).fit(z, y)
        else:
            result.head = SubsetHeads()
            result.head.c_values = selected.head.c_values
            result.head.models = [
                logistic(c).fit(z[:, s].reshape(len(z), -1), y)
                for c, s in zip(selected.head.c_values, SUBSETS, strict=True)
            ]
    else:
        result.probes = UnimodalProbes().fit_fixed(z, y, selected.probes.c_values)
        result.weights = selected.weights
        if selected.stack is not None:
            oof, _ = bundle_oof_logits(result, x, y, seed)
            result.stack = Stacking(selected.stack.c).fit(oof, y)
    return result


def core_fingerprint(cohort):
    return {
        "feature_sha256": cohort.source_hash,
        "train_validation_rows": [r for r in cohort.rows if r["split"] in {"train", "val"}],
        "extraction_provenance": cohort.provenance,
        "aggregation": {"levels": 5, "pooling": "mean"},
        "code_sha256": code_hashes(),
        "spec_sha256": sha256(ROOT / "configs/experiment_suite.json"),
    }


def verify_selected(folder, info, fingerprint, prediction_name="val_pred.npy"):
    if info.get("fingerprint") != fingerprint:
        raise ValueError(f"Stale result fingerprint at {folder}")
    for name, key in [
        ("bundle.joblib", "bundle_sha256"),
        (prediction_name, "validation_prediction_sha256"),
    ]:
        path = folder / name
        if not path.exists() or info.get(key) != sha256(path):
            raise ValueError(f"Selected artifact missing or changed: {path}")


def run_core_selection(cohort, output_dir=None, methods=CORE_METHODS, seeds=SEEDS):
    directory = Path(output_dir or ROOT / "outputs/experiments/B/core")
    indices, validation = cohort.indices("train"), cohort.indices("val")
    features = cohort.patient_features()
    x, y = features[indices], cohort.labels(indices)
    v, vy = features[validation], cohort.labels(validation)
    fingerprint = core_fingerprint(cohort)
    records = []
    for method in methods:
        method_seeds = seeds if method.startswith("GCPA") else seeds[:1]
        for seed in method_seeds:
            folder = directory / method / f"seed_{seed}"
            selection = folder / "selection.json"
            if selection.exists():
                info = json.loads(selection.read_text())
                verify_selected(folder, info, fingerprint)
                print(f"Resume {method}/{seed}", flush=True)
                records.append(info)
                continue
            folder.mkdir(parents=True, exist_ok=True)
            print(f"Select {method}/{seed}: train={len(x)}, val={len(v)}", flush=True)
            shared = None
            shared_path = directory / "GCPA" / f"seed_{seed}" / "bundle.joblib"
            if method.startswith("GCPA_") and shared_path.exists():
                shared_info = json.loads((shared_path.parent / "selection.json").read_text())
                verify_selected(shared_path.parent, shared_info, fingerprint)
                shared = joblib.load(shared_path).alignment
                if method == "GCPA_RESCALE":
                    import copy

                    shared = copy.deepcopy(shared)
                    shared.gcpa_rescale = True
                    shared.diagnostics["gcpa_rescale"] = True
            bundle, prediction, info = fit_core_bundle(method, x, y, v, vy, seed, shared)
            info.update(
                fingerprint=fingerprint,
                validation_patients=len(v),
                training_patients=len(x),
                test_used_for_selection=False,
            )
            joblib.dump(bundle, folder / "bundle.joblib", compress=3)
            np.save(folder / "val_pred.npy", prediction)
            info["bundle_sha256"] = sha256(folder / "bundle.joblib")
            info["validation_prediction_sha256"] = sha256(folder / "val_pred.npy")
            write_json(selection, info)
            records.append(info)
            print(
                f"Selected {method}/{seed}: val={info['validation_mean_missing_auroc']:.4f}",
                flush=True,
            )
    write_json(
        directory / "selection_index.json",
        {"fingerprint": fingerprint, "records": records, "test_evaluated": False},
    )
    return records


def compute_core_oof(cohort, folder):
    folder = Path(folder)
    path = folder / "oof_pred.npy"
    selection = json.loads((folder / "selection.json").read_text())
    verify_selected(folder, selection, core_fingerprint(cohort))
    source_sha = sha256(folder / "selection.json")
    manifest = folder / "oof_manifest.json"
    if manifest.exists():
        record = json.loads(manifest.read_text())
        if record["selection_sha256"] != source_sha or record["prediction_sha256"] != sha256(path):
            raise ValueError("OOF cache fingerprint/hash mismatch")
        if record["fold_ids_sha256"] != sha256(folder / "oof_fold_ids.npy"):
            raise ValueError("OOF fold assignments changed")
        cached = np.load(path, allow_pickle=False)
        if (
            cached.shape != (len(cohort.indices("train")), 7)
            or not np.isfinite(cached).all()
            or ((cached < 0) | (cached > 1)).any()
        ):
            raise ValueError("Invalid OOF probability matrix")
        return cached
    selected = joblib.load(folder / "bundle.joblib")
    ids = cohort.indices("train")
    x, y = cohort.patient_features()[ids], cohort.labels(ids)
    result = np.empty((len(x), 7))
    fold_ids = np.full(len(x), -1)
    for fold, (train, holdout) in enumerate(
        StratifiedKFold(5, shuffle=True, random_state=selection["seed"]).split(x, y)
    ):
        fold_path = folder / f"oof_fold_{fold}.joblib"
        fold_meta = folder / f"oof_fold_{fold}.json"
        expected = dict(
            selection_sha256=source_sha,
            train_indices=train.tolist(),
            holdout_indices=holdout.tolist(),
        )
        if fold_meta.exists():
            record = json.loads(fold_meta.read_text())
            if record["source"] != expected or record["bundle_sha256"] != sha256(fold_path):
                raise ValueError("OOF fold identity or checkpoint changed")
            bundle = joblib.load(fold_path)
        else:
            bundle = refit_bundle(selected, x[train], y[train], selection["seed"])
            joblib.dump(bundle, fold_path, compress=3)
            write_json(fold_meta, {"source": expected, "bundle_sha256": sha256(fold_path)})
        result[holdout] = bundle.predict(x[holdout])
        fold_ids[holdout] = fold
    np.save(path, result)
    np.save(folder / "oof_fold_ids.npy", fold_ids)
    write_json(
        manifest,
        {
            "selection_sha256": source_sha,
            "prediction_sha256": sha256(path),
            "fold_ids_sha256": sha256(folder / "oof_fold_ids.npy"),
        },
    )
    return result


@dataclass
class TransferBundle:
    method: str
    source: int
    target: int
    head: object
    alignment: object = None
    pairwise: object = None

    def source_features(self, x):
        if self.pairwise is not None:
            source = x[:, self.source]
            z = (source - self.pairwise.mean_to_) / self.pairwise.scale_to_
            return z @ self.pairwise.canonical_to_ if self.method == "cca" else z
        # Only selected input reaches the transform; other sequences are discarded.
        observed = np.zeros_like(x)
        observed[:, self.source] = x[:, self.source]
        return self.alignment.transform(observed)[:, self.source]

    def target_features(self, x):
        if self.pairwise is not None:
            if self.method == "cca":
                return (
                    (x[:, self.target] - self.pairwise.mean_from_) / self.pairwise.scale_from_
                ) @ self.pairwise.canonical_from_
            return self.pairwise.transform(x[:, self.target])
        observed = np.zeros_like(x)
        observed[:, self.target] = x[:, self.target]
        return self.alignment.transform(observed)[:, self.target]

    def predict(self, x):
        return self.head.predict_proba(self.target_features(x))[:, 1]


def fit_transfer(method, source, target, x, y, v, vy, seed=11, shared_alignment=None):
    if method in {"procrustes", "ridge", "cca"}:
        pair = PairwiseMapping(
            method, regularization=0.001, rank=min(128, x.shape[-1]) if method == "cca" else None
        ).fit(x[:, target], x[:, source])
        bundle = TransferBundle(method, source, target, None, pairwise=pair)
    else:
        alignment = shared_alignment or cached_alignment(x, {"method": method, "seed": seed})
        bundle = TransferBundle(method, source, target, None, alignment=alignment)
    a, b = bundle.source_features(x), bundle.source_features(v)
    candidates = []
    for c in C_GRID:
        head = logistic(c).fit(a, y)
        score = float(roc_auc_score(vy, head.predict_proba(b)[:, 1]))
        candidates.append((score, -c, head))
    best = max(candidates, key=lambda item: (item[0], item[1]))
    bundle.head = best[2]
    threshold = locked_threshold(vy, bundle.head.predict_proba(b)[:, 1])
    return bundle, {
        "selected_C": -best[1],
        "validation_source_auroc": best[0],
        "source_threshold": threshold,
        "target_diagnoses_used_for_selection": False,
        "method": method,
        "source": source,
        "target": target,
        "seed": seed,
        "fixed_regularization": 0.001,
        "cca_rank": 128 if method == "cca" else None,
    }


def run_transfer_selection(cohort, output_dir=None, seeds=SEEDS):
    directory = Path(output_dir or ROOT / "outputs/experiments/C")
    tr, va = cohort.indices("train"), cohort.indices("val")
    features = cohort.patient_features()
    x, y, v, vy = features[tr], cohort.labels(tr), features[va], cohort.labels(va)
    fp = core_fingerprint(cohort)
    for method in ["RAW", "procrustes", "ridge", "cca", "GCCA", "GPA", "GCPA"]:
        for seed in seeds if method == "GCPA" else seeds[:1]:
            alignment = None
            for source in range(3):
                for target in range(3):
                    if source == target:
                        continue
                    folder = directory / method / f"{source}_to_{target}" / f"seed_{seed}"
                    path = folder / "selection.json"
                    if path.exists():
                        verify_selected(
                            folder, json.loads(path.read_text()), fp, "source_val_pred.npy"
                        )
                        continue
                    started = time.monotonic()
                    bundle, info = fit_transfer(
                        method, source, target, x, y, v, vy, seed, alignment
                    )
                    alignment = bundle.alignment
                    folder.mkdir(parents=True, exist_ok=True)
                    joblib.dump(bundle, folder / "bundle.joblib", compress=3)
                    # ONLY source validation predictions, never target-val performance.
                    np.save(
                        folder / "source_val_pred.npy",
                        bundle.head.predict_proba(bundle.source_features(v))[:, 1],
                    )
                    info.update(
                        fingerprint=fp,
                        training_seconds=time.monotonic() - started,
                        bundle_sha256=sha256(folder / "bundle.joblib"),
                        validation_prediction_sha256=sha256(folder / "source_val_pred.npy"),
                    )
                    write_json(path, info)
                    print(
                        f"Transfer selected {method}/{seed}/{source}->{target}: source val={info['validation_source_auroc']:.4f}",
                        flush=True,
                    )
