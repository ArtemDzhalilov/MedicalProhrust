"""Canonical selection -> calibration -> pretest lock -> evaluation/report lifecycle."""

import hashlib
import json
import platform
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
from scipy.special import logit
from sklearn.linear_model import LogisticRegression

from .core import (
    CORE_METHODS,
    SEEDS,
    compute_core_oof,
    core_fingerprint,
    run_core_selection,
    run_transfer_selection,
    verify_selected,
)
from .data import ROOT, sha256, write_csv, write_json
from .metrics import (
    SUBSET_NAMES,
    SUBSETS,
    binary_metrics,
    bootstrap_counts,
    bootstrap_predictions,
    confidence_interval,
    holm_adjust,
    locked_threshold,
    mean_missing_auc,
    paired_permutation,
    subset_metrics,
    weighted_rank_metrics,
)
from .neural_runner import (
    KINDS,
    compute_neural_oof,
    predict_neural_bundle,
    run_neural_selection,
    validate_selected_cohort,
)

OUTPUT = ROOT / "outputs/experiments"
NEURAL_IDS = {"concat_mlp": "F2", "hemis": "H", "embracenet": "E", "sfusion": "S"}


def package_hashes():
    paths = sorted((ROOT / "medicalprohrust/experiments").glob("*.py"))
    paths += [ROOT / "configs/experiment_suite.json", ROOT / "configs/experiment_execution.json"]
    paths += [ROOT / "configs/quality_stress.json"]
    return {str(p.relative_to(ROOT)): sha256(p) for p in paths if p.exists()}


def neural_directory(kind):
    return OUTPUT / "B/neural" / kind


def _core_paths():
    return sorted((OUTPUT / "B/core").glob("*/seed_*/selection.json"))


def _neural_seed_files(kind):
    selection = json.loads((neural_directory(kind) / "selection.json").read_text())
    # Runner stores final fits under seeds/seed_<number>.
    return selection


def select_all(cohort):
    run_core_selection(cohort)
    for kind in KINDS:
        run_neural_selection(kind, output_dir=neural_directory(kind))
    run_transfer_selection(cohort)


def prepare_calibration(cohort, core=True, neural=True):
    y = cohort.labels(cohort.indices("train"))
    if core:
        for path in _core_paths():
            folder = path.parent
            print(f"Cross-fit calibration {folder.relative_to(OUTPUT)}", flush=True)
            oof = compute_core_oof(cohort, folder)
            prepare_calibrator(folder, cohort, y, oof, path, folder / "oof_pred.npy")
    if neural:
        for kind in KINDS:
            directory = neural_directory(kind)
            predictions = compute_neural_oof(directory, cohort)
            for folder, p in zip(
                _discover_neural_seed_folders(directory), predictions, strict=True
            ):
                prepare_calibrator(
                    folder, cohort, y, p, directory / "selection.json", directory / "oof_pred.npy"
                )


def cohort_identity(cohort):
    return {
        "feature_sha256": cohort.source_hash,
        "rows": cohort.rows,
        "provenance": cohort.provenance,
    }


def prepare_calibrator(folder, cohort, y, oof, selection_path, oof_path=None):
    source = {
        "cohort": cohort_identity(cohort),
        "selection_sha256": sha256(selection_path),
        "oof_values_sha256": hashlib.sha256(np.ascontiguousarray(oof).tobytes()).hexdigest(),
    }
    if oof_path is not None:
        source["oof_path"] = str(oof_path.resolve())
        source["oof_file_sha256"] = sha256(oof_path)
    path = folder / "calibration.joblib"
    receipt = folder / "calibration.json"
    if receipt.exists():
        info = json.loads(receipt.read_text())
        if info["source"] != source or info["calibrator_sha256"] != sha256(path):
            raise ValueError(f"Calibration cache source or checkpoint changed: {folder}")
        return
    model = _fit_calibrator(y, oof)
    joblib.dump(model, path)
    write_json(
        receipt,
        {
            "source": source,
            "calibrator_sha256": sha256(path),
            "training_predictions": "patient cross-fitted only",
        },
    )


def verify_calibrator(folder, cohort, selection_path):
    info = json.loads((folder / "calibration.json").read_text())
    source = info["source"]
    if source["cohort"] != cohort_identity(cohort) or source["selection_sha256"] != sha256(
        selection_path
    ):
        raise ValueError(f"Stale calibrator cohort/selection: {folder}")
    if "oof_path" in source and sha256(source["oof_path"]) != source["oof_file_sha256"]:
        raise ValueError("Calibration OOF source changed")
    if info["calibrator_sha256"] != sha256(folder / "calibration.joblib"):
        raise ValueError(f"Calibrator checksum changed: {folder}")


def verify_review_gates():
    path = ROOT / "docs/review_gates.json"
    gates = json.loads(path.read_text())
    if gates["paper_content_max_score"] > 3 or gates["project_structure_max_score"] > 3:
        raise ValueError("Independent review gates have not passed")
    for filename, digest in gates["reviewed_sha256"].items():
        if sha256(ROOT / filename) != digest:
            raise ValueError(f"Implementation changed since independent review: {filename}")
    required = set(package_hashes())
    if not required <= set(gates["reviewed_sha256"]):
        raise ValueError("Independent review does not cover all executed package/config files")
    return gates


def _fit_calibrator(y, p):
    logits = logit(np.clip(p, 1e-7, 1 - 1e-7)).reshape(-1, 1)
    return LogisticRegression(C=1e6, max_iter=1000).fit(
        logits, np.repeat(y, 7), sample_weight=np.full(len(y) * 7, 1 / 7)
    )


def calibrate(calibrator, p):
    return calibrator.predict_proba(logit(np.clip(p, 1e-7, 1 - 1e-7)).reshape(-1, 1))[:, 1].reshape(
        p.shape
    )


def _discover_neural_seed_folders(directory):
    selection = json.loads((directory / "selection.json").read_text())
    folders = []
    for entry in selection["seeds"]:
        folder = directory / f"seed_{entry['seed']}"
        if sha256(folder / "checkpoint.pt") != entry["checkpoint_sha256"]:
            raise ValueError(f"Selected neural checkpoint changed: {folder}")
        if sha256(folder / "val_pred.npy") != entry["val_prediction_sha256"]:
            raise ValueError(f"Selected neural validation predictions changed: {folder}")
        folders.append(folder)
    return folders


def run_sanity_report(cohort):
    """Train-OOF/validation diagnostics only, never test outcomes or tuning."""
    train, val = cohort.indices("train"), cohort.indices("val")
    x_train = cohort.patient_features()[train]
    output = OUTPUT / "A"
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    hashes = {}
    for method in ("E1", "F1"):
        folder = OUTPUT / "B/core" / method / "seed_11"
        selection = json.loads((folder / "selection.json").read_text())
        verify_selected(folder, selection, core_fingerprint(cohort))
        files = {"train_oof": folder / "oof_pred.npy", "val": folder / "val_pred.npy"}
        for split, path in files.items():
            p = (
                compute_core_oof(cohort, folder)
                if split == "train_oof"
                else np.load(path, allow_pickle=False)
            )
            hashes[str(path.relative_to(OUTPUT))] = sha256(path)
            ids = train if split == "train_oof" else val
            if p.shape != (len(ids), 7):
                raise ValueError("Sanity patient predictions have wrong shape")
            names = (
                ["t2w", "hbv", "adc", "all_sequence_ensemble"]
                if method == "E1"
                else ["concatenation_LR"]
            )
            columns = [0, 1, 2, 6] if method == "E1" else [6]
            for name, column in zip(names, columns, strict=True):
                for center in ["all", *sorted({cohort.rows[i]["center"] for i in ids})]:
                    selected = np.array(
                        [center == "all" or cohort.rows[i]["center"] == center for i in ids]
                    )
                    labels = cohort.labels(ids)[selected]
                    metrics = (
                        binary_metrics(labels, p[selected, column])
                        if len(np.unique(labels)) == 2
                        else {"auroc": None, "auprc": None}
                    )
                    rows.append(
                        {
                            "split": split,
                            "center": center,
                            "method": name,
                            "patients": len(labels),
                            "positives": int(labels.sum()),
                            **metrics,
                        }
                    )
    write_csv(output / "sanity_metrics.csv", rows)
    report = {
        "scope": "Training patient-out-of-fold and validation only; no test outcomes",
        "train_shape": list(x_train.shape),
        "finite": bool(np.isfinite(x_train).all()),
        "nonconstant_coordinates_per_sequence": (x_train.std(0) > 1e-8).sum(1).tolist(),
        "input_mode": "repeat_2d",
        "source_predictions_sha256": hashes,
        "train_validation_rows": len(train) + len(val),
        "test_outcomes_used": False,
        "feature_sha256": cohort.source_hash,
        "feature_extraction_integrity": "outputs/features/final_integrity_audit.json",
    }
    if not report["finite"] or min(report["nonconstant_coordinates_per_sequence"]) == 0:
        raise ValueError("Compact frozen representations contain no usable variation")
    write_json(output / "sanity_report.json", report)
    return report


def bind_learned_comparator(cohort):
    """Pretest validation-only binding for the unchanged/changed-input controls."""
    y = cohort.labels(cohort.indices("val"))
    scores, candidates = {}, {}
    for family in KINDS:
        directory = neural_directory(family)
        selection = json.loads((directory / "selection.json").read_text())
        validate_selected_cohort(selection, cohort)
        values = [
            np.load(folder / "val_pred.npy") for folder in _discover_neural_seed_folders(directory)
        ]
        scores[family] = float(np.mean([mean_missing_auc(y, p) for p in values]))
        candidates[family] = {
            "family": family,
            "config": selection["selected_config"],
            "source_selection_sha256": sha256(directory / "selection.json"),
        }
    selected = OUTPUT / "B/core/F1/seed_11/selection.json"
    info = json.loads(selected.read_text())
    verify_selected(selected.parent, info, core_fingerprint(cohort))
    scores["F1"] = mean_missing_auc(y, np.load(selected.parent / "val_pred.npy"))
    candidates["F1"] = {
        "family": "F1",
        "config": {"C": info["selected_C"]},
        "source_selection_sha256": sha256(selected),
    }
    best = max(scores, key=scores.get)
    binding = {
        **candidates[best],
        "validation_scores": scores,
        "selection": "validation_mean_missing_auroc averaged across individual final seeds",
        "test_used": False,
    }
    path = OUTPUT / "learned_comparator.json"
    if path.exists():
        if json.loads(path.read_text()) != binding:
            raise ValueError("Stored learned comparator differs from actual validation selection")
        return binding
    write_json(path, binding)
    return binding


def verify_extension_matrix(cohort):
    from .extensions import extension_code_hashes, presets

    path = OUTPUT / "extensions/selection_index.json"
    index = json.loads(path.read_text())
    if not index.get("strongest_fusion_binding_complete"):
        raise ValueError("Extensions lack the validation-selected strong fusion comparator")
    binding = bind_learned_comparator(cohort)
    if index.get("learned_comparator") != binding:
        raise ValueError("Extension comparator binding changed")
    learned_groups = {
        "dimension",
        "spaces",
        "positions",
        "slice_pooling",
        "slice_levels",
        "incomplete_train",
        "center_holdout",
    }
    expected = set()
    scenarios = {s["id"]: s for s in presets()}
    for scenario in scenarios.values():
        if scenario["head"] in {"attention_mil", "mean_mil"}:
            methods = ["MIL"]
        elif scenario["group"] == "distillation":
            methods = ["DISTILL"]
        elif scenario["source_only"] or scenario["head"] == "mean_mlp":
            methods = ["RAW", "GPA", "GCPA"]
        elif scenario["group"] in learned_groups:
            methods = ["RAW", "E1", "GPA", "GCPA", "LEARNED"]
        else:
            methods = ["GPA", "GCPA"]
        for method in methods:
            seeds = (
                SEEDS
                if method in {"GCPA", "DISTILL", "LEARNED", "MIL"} or scenario["head"] == "mean_mlp"
                else SEEDS[:1]
            )
            expected.update(f"{scenario['id']}/{method}/seed_{seed}" for seed in seeds)
    records = index["records"]
    if len(records) != len(expected) or {r["id"] for r in records} != expected:
        raise ValueError(
            f"Incomplete extension matrix: expected{len(expected)}, found{len(records)}"
        )
    rows = {r["patient_id"]: r for r in cohort.rows}
    feature_report = json.loads(
        (cohort.feature_path.parent / "verification_report.json").read_text()
    )
    feature_hashes = feature_report["output_sha256"]
    for name, digest in feature_hashes.items():
        if sha256(cohort.feature_path.parent / name) != digest:
            raise ValueError("An ablation feature cache changed after extraction")
    hashes = {}
    for record in records:
        folder = OUTPUT / "extensions" / record["id"]
        if Path(record["directory"]).resolve() != folder.resolve():
            raise ValueError("Extension directory differs from its locked identity")
        identity = f"{record['scenario']['id']}/{record['method']}/seed_{record['seed']}"
        if record["id"] != identity:
            raise ValueError("Extension method/seed metadata differs from its identity")
        selected = folder / "selection.json"
        if json.loads(selected.read_text()) != record:
            raise ValueError("Extension index differs from selection receipt")
        if record["scenario"] != scenarios[record["scenario"]["id"]]:
            raise ValueError("Extension scenario differs from registered preset")
        if record["fingerprint"]["code"] != extension_code_hashes():
            raise ValueError("Extension implementation changed")
        mode = "positions" if record["scenario"]["positions"] else "no_positions"
        if record["feature_sha256"] != feature_hashes[f"picai_features_{mode}.npz"]:
            raise ValueError("Extension selected with a different feature mode/cache")
        for file, key in [
            ("bundle.joblib", "bundle_sha256"),
            ("val_pred.npy", "val_prediction_sha256"),
        ]:
            if sha256(folder / file) != record[key]:
                raise ValueError("Extension selected model/prediction changed")
        for split, fp_key in [("train", "training_labels"), ("val", "validation_labels")]:
            ids = record[f"{split}_patient_ids"]
            if [int(rows[i]["label"]) for i in ids] != record["fingerprint"][fp_key]:
                raise ValueError("Extension fitted labels changed")
            if any(rows[i]["split"] == "test" for i in ids):
                raise ValueError("Original test patient used for extension selection")
        if set(record["train_patient_ids"]) & set(record["val_patient_ids"]):
            raise ValueError("Extension patient leakage across train/validation")
        hashes[record["id"]] = sha256(selected)
    return hashes


def create_lock(cohort, require_calibration=True):
    path = OUTPUT / "pretest_lock.json"
    if path.exists():
        validate_lock(cohort)
        return json.loads(path.read_text())
    gates = verify_review_gates()
    run_sanity_report(cohort)
    extension_bundles = verify_extension_matrix(cohort)
    missing = []
    core_bundles = {}
    expected_core_paths = {
        OUTPUT / "B/core" / method / f"seed_{seed}" / "selection.json"
        for method in CORE_METHODS
        for seed in (SEEDS if method.startswith("GCPA") else SEEDS[:1])
    }
    if set(_core_paths()) != expected_core_paths:
        missing.append("Core method/seed set differs from the registered full matrix")
    for method in CORE_METHODS:
        expected = SEEDS if method.startswith("GCPA") else SEEDS[:1]
        for seed in expected:
            selected = OUTPUT / "B/core" / method / f"seed_{seed}" / "selection.json"
            if not selected.exists():
                missing.append(str(selected))
                continue
            verify_selected(
                selected.parent, json.loads(selected.read_text()), core_fingerprint(cohort)
            )
            info = json.loads(selected.read_text())
            if info["method"] != method or info["seed"] != seed:
                missing.append("Core method/seed metadata does not match its selected path")
            core_bundles[str(selected.relative_to(OUTPUT))] = sha256(selected)
            if require_calibration:
                verify_calibrator(selected.parent, cohort, selected)
    neural_bundles = {}
    for kind in KINDS:
        selected = neural_directory(kind) / "selection.json"
        if not selected.exists():
            missing.append(str(selected))
            continue
        validate_selected_cohort(json.loads(selected.read_text()), cohort)
        neural_info = json.loads(selected.read_text())
        if neural_info["kind"] != kind or [entry["seed"] for entry in neural_info["seeds"]] != list(
            SEEDS
        ):
            missing.append(f"Wrong neural kind or incomplete five-seed matrix: {kind}")
        neural_bundles[kind] = sha256(selected)
        if require_calibration:
            for folder in _discover_neural_seed_folders(neural_directory(kind)):
                verify_calibrator(folder, cohort, selected)
    # Method/0_to_1/seed_11, etc.
    transfer = list((OUTPUT / "C").glob("*/*_to_*/seed_*/selection.json"))
    expected_transfer = {
        (method, source, target, seed)
        for method in ["RAW", "procrustes", "ridge", "cca", "GCCA", "GPA", "GCPA"]
        for source in range(3)
        for target in range(3)
        if source != target
        for seed in (SEEDS if method == "GCPA" else SEEDS[:1])
    }
    actual_transfer = set()
    for selected in transfer:
        info = json.loads(selected.read_text())
        verify_selected(selected.parent, info, core_fingerprint(cohort), "source_val_pred.npy")
        actual_transfer.add(tuple(info[k] for k in ["method", "source", "target", "seed"]))
    if actual_transfer != expected_transfer or len(transfer) != len(expected_transfer):
        missing.append("Incomplete or duplicate source-head transfer matrix")
    if missing:
        raise RuntimeError("Cannot lock incomplete experiment suite: " + json.dumps(missing))
    learned_scores = {}
    for kind, method in NEURAL_IDS.items():
        predictions = np.stack(
            [
                np.load(folder / "val_pred.npy")
                for folder in _discover_neural_seed_folders(neural_directory(kind))
            ]
        )
        val_y = cohort.labels(cohort.indices("val"))
        learned_scores[method] = float(np.mean([mean_missing_auc(val_y, p) for p in predictions]))
    f1 = np.load(OUTPUT / "B/core/F1/seed_11/val_pred.npy")
    learned_scores["F1"] = mean_missing_auc(cohort.labels(cohort.indices("val")), f1)
    best = max(learned_scores, key=learned_scores.get)
    artifacts = {}
    for parent in [OUTPUT / "B/core", OUTPUT / "B/neural", OUTPUT / "C", OUTPUT / "extensions"]:
        for file in sorted(parent.rglob("*")):
            if file.is_file() and file.suffix in {".joblib", ".pt", ".json", ".npy"}:
                artifacts[str(file.relative_to(OUTPUT))] = sha256(file)
    thresholds = {}
    val_y = cohort.labels(cohort.indices("val"))
    for method in CORE_METHODS:
        folders = sorted(
            (OUTPUT / "B/core" / method).glob("seed_*/selection.json"),
            key=lambda p: int(p.parent.name.split("_")[1]),
        )
        thresholds[method] = frozen_thresholds(
            [p.parent for p in folders], val_y, require_calibration
        )
    for kind, method in NEURAL_IDS.items():
        thresholds[method] = frozen_thresholds(
            _discover_neural_seed_folders(neural_directory(kind)), val_y, require_calibration
        )
    probe_bundle = joblib.load(OUTPUT / "B/core/E1/seed_11/bundle.joblib")
    probe_val = probe_bundle.probes.probabilities(cohort.patient_features()[cohort.indices("val")])
    unimodal_thresholds = [locked_threshold(val_y, probe_val[:, m]) for m in range(3)]
    singleton_val_auc = [binary_metrics(val_y, probe_val[:, m])["auroc"] for m in range(3)]
    selected_singletons = [max(subset, key=lambda m: singleton_val_auc[m]) for subset in SUBSETS]
    quality_protocol = OUTPUT / "quality_stress/protocol.json"
    if not quality_protocol.is_file():
        raise ValueError("Image-quality stress protocol must be recorded before test access")
    artifacts["quality_stress/protocol.json"] = sha256(quality_protocol)
    artifacts["A/sanity_report.json"] = sha256(OUTPUT / "A/sanity_report.json")
    artifacts["A/sanity_metrics.csv"] = sha256(OUTPUT / "A/sanity_metrics.csv")
    lock = {
        "quality_protocol_sha256": sha256(quality_protocol),
        "unimodal_thresholds": unimodal_thresholds,
        "validation_selected_singleton_by_subset": selected_singletons,
        "unimodal_validation_auroc": singleton_val_auc,
        "thresholds": thresholds,
        "locked_at_utc": datetime.now(timezone.utc).isoformat(),
        "cohort_identity": cohort_identity(cohort),
        "review_gates": gates,
        "feature_sha256": cohort.source_hash,
        "ablation_feature_sha256": json.loads(
            (cohort.feature_path.parent / "verification_report.json").read_text()
        )["output_sha256"],
        "package_code_sha256": package_hashes(),
        "core_bundles": core_bundles,
        "neural_bundles": neural_bundles,
        "extension_bundles": extension_bundles,
        "artifact_sha256": artifacts,
        "calibration_required": require_calibration,
        "learned_validation_scores": learned_scores,
        "strongest_learned_fusion": best,
        "primary_comparisons": ["GPA", "E3", best],
        "test_used_for_selection": False,
        "conditional_lluna": "Excluded before test: public repository has no explicit reuse license and benchmark defaults are not reproduction recipes; no unlicensed source copied.",
        "pretraining_independence": "Unverified training run patient lists; do not claim independent clinical validation.",
    }
    write_json(path, lock)
    return lock


def frozen_thresholds(folders, y_val, calibrated=True):
    raw, adjusted = [], []
    for folder in folders:
        p = np.load(folder / "val_pred.npy", allow_pickle=False)
        raw.append(locked_threshold(y_val, p))
        if calibrated:
            model = joblib.load(folder / "calibration.joblib")
            adjusted.append(locked_threshold(y_val, calibrate(model, p)))
    return {"raw": raw, "calibrated": adjusted}


def result_ready(path, cohort):
    receipt = path.with_suffix(".json")
    if not receipt.exists():
        return False
    info = json.loads(receipt.read_text())
    if info["pretest_lock_sha256"] != sha256(OUTPUT / "pretest_lock.json"):
        raise ValueError("Test result belongs to another pretest lock")
    if info["cohort_identity"] != cohort_identity(cohort) or info["result_sha256"] != sha256(path):
        raise ValueError("Test predictions or evaluation cohort changed")
    return True


def save_result(path, cohort, **arrays):
    for name in ("predictions", "calibrated"):
        p = np.asarray(arrays[name])
        if p.size and (
            p.ndim != 3
            or p.shape[1:] != (len(cohort.indices("test")), 7)
            or not np.isfinite(p).all()
            or ((p < 0) | (p > 1)).any()
        ):
            raise ValueError("Invalid test probability matrix")
    temporary = path.with_suffix(".tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    temporary.replace(path)
    write_json(
        path.with_suffix(".json"),
        {
            "result_sha256": sha256(path),
            "pretest_lock_sha256": sha256(OUTPUT / "pretest_lock.json"),
            "cohort_identity": cohort_identity(cohort),
        },
    )


def validate_lock(cohort):
    lock = json.loads((OUTPUT / "pretest_lock.json").read_text())
    if lock.get("cohort_identity") != cohort_identity(cohort):
        raise ValueError("Cohort labels/splits/order/provenance changed after the lock")
    for name, digest in lock.get("ablation_feature_sha256", {}).items():
        if sha256(cohort.feature_path.parent / name) != digest:
            raise ValueError("A locked ablation feature cache changed")
    if (
        lock["feature_sha256"] != cohort.source_hash
        or lock["package_code_sha256"] != package_hashes()
    ):
        raise ValueError("Code/data changed after the test lock")
    for file, digest in lock["artifact_sha256"].items():
        if sha256(OUTPUT / file) != digest:
            raise ValueError(f"Locked selected artifact changed: {file}")
    return lock


def evaluate(cohort):
    lock = validate_lock(cohort)
    test = cohort.indices("test")
    x = cohort.patient_features()
    results = OUTPUT / "results"
    results.mkdir(parents=True, exist_ok=True)
    for method in CORE_METHODS:
        target = results / f"{method}.npz"
        if result_ready(target, cohort):
            continue
        probabilities, calibrated, thresholds, cal_thresholds, seeds = [], [], [], [], []
        for selected in sorted(
            (OUTPUT / "B/core" / method).glob("seed_*/selection.json"),
            key=lambda p: int(p.parent.name.split("_")[1]),
        ):
            info = json.loads(selected.read_text())
            bundle = joblib.load(selected.parent / "bundle.joblib")
            started = time.monotonic()
            pred = bundle.predict(x[test])
            elapsed = time.monotonic() - started
            probabilities.append(pred)
            thresholds.append(lock["thresholds"][method]["raw"][len(seeds)])
            seeds.append(info["seed"])
            calibration = selected.parent / "calibration.joblib"
            if calibration.exists():
                cal = joblib.load(calibration)
                calibrated.append(calibrate(cal, pred))
                cal_thresholds.append(lock["thresholds"][method]["calibrated"][len(calibrated) - 1])
            print(f"Evaluated {method}/{info['seed']}: {elapsed:.3f}s", flush=True)
        save_result(
            target,
            cohort,
            predictions=np.stack(probabilities),
            thresholds=thresholds,
            seeds=seeds,
            calibrated=np.stack(calibrated) if calibrated else np.empty((0,)),
            calibrated_thresholds=cal_thresholds,
            pretest_lock_sha256=sha256(OUTPUT / "pretest_lock.json"),
        )
    for kind, method in NEURAL_IDS.items():
        target = results / f"{method}.npz"
        if result_ready(target, cohort):
            continue
        directory = neural_directory(kind)
        predictions = predict_neural_bundle(directory, x[test])
        fits = _discover_neural_seed_folders(directory)
        thresholds = lock["thresholds"][method]["raw"]
        calibrated, cal_thresholds = [], []
        for k, (folder, p) in enumerate(zip(fits, predictions, strict=True)):
            calibration = folder / "calibration.joblib"
            if calibration.exists():
                cal = joblib.load(calibration)
                calibrated.append(calibrate(cal, p))
                cal_thresholds.append(lock["thresholds"][method]["calibrated"][k])
        save_result(
            target,
            cohort,
            predictions=predictions,
            thresholds=thresholds,
            seeds=SEEDS,
            calibrated=np.stack(calibrated) if calibrated else np.empty((0,)),
            calibrated_thresholds=cal_thresholds,
            pretest_lock_sha256=sha256(OUTPUT / "pretest_lock.json"),
        )
    a_directory = results / "unimodal"
    a_directory.mkdir(exist_ok=True)
    base = joblib.load(OUTPUT / "B/core/E1/seed_11/bundle.joblib")
    probabilities = base.probes.probabilities(x[test])
    a_rows = []
    for m, sequence in enumerate(("t2w", "hbv", "adc")):
        threshold = lock["unimodal_thresholds"][m]
        a_rows.append(
            {
                "sequence": sequence,
                "patients": len(test),
                **binary_metrics(cohort.labels(test), probabilities[:, m], threshold),
            }
        )
    prevalence = float(cohort.labels(cohort.indices("train")).mean())
    a_rows.append(
        {
            "sequence": "train_prevalence_dummy",
            "patients": len(test),
            **binary_metrics(cohort.labels(test), np.full(len(test), prevalence), 0.5),
        }
    )
    write_csv(a_directory / "unimodal_metrics.csv", a_rows)
    np.savez_compressed(
        a_directory / "unimodal_predictions.npz",
        probabilities=probabilities,
        patient_ids=np.array([cohort.rows[i]["patient_id"] for i in test]),
    )
    transfer_rows = []
    transfer_predictions = []
    for path in sorted((OUTPUT / "C").glob("*/*_to_*/seed_*/selection.json")):
        info = json.loads(path.read_text())
        model = joblib.load(path.parent / "bundle.joblib")
        p = model.predict(x[test])
        transfer_rows.append(
            {
                **{
                    k: info[k]
                    for k in ["method", "source", "target", "seed", "validation_source_auroc"]
                },
                **binary_metrics(cohort.labels(test), p, info["source_threshold"]),
            }
        )
        for index, probability in zip(test, p, strict=True):
            transfer_predictions.append(
                {
                    "patient_id": cohort.rows[index]["patient_id"],
                    "split": "test",
                    "experiment": "C",
                    "method": info["method"],
                    "seed": info["seed"],
                    "source": info["source"],
                    "target": info["target"],
                    "y_true": cohort.rows[index]["label"],
                    "p": float(probability),
                }
            )
    write_csv(results / "transfer_metrics.csv", transfer_rows)
    write_csv(results / "transfer_predictions.csv", transfer_predictions)
    write_json(
        results / "evaluation_manifest.json",
        {
            "pretest_lock_sha256": sha256(OUTPUT / "pretest_lock.json"),
            "feature_sha256": cohort.source_hash,
            "test_patients": len(test),
            "completed_at_utc": datetime.now(timezone.utc).isoformat(),
            "methods": list(CORE_METHODS) + list(NEURAL_IDS.values()),
            "platform": platform.platform(),
        },
    )
    from .extensions import evaluate_extensions

    evaluate_extensions(cohort, OUTPUT / "pretest_lock.json")
    from .quality_stress import run_quality_stress

    run_quality_stress(cohort)
    return lock


def report(cohort, repeats=5000):
    validate_lock(cohort)
    results = OUTPUT / "results"
    expected_results = {f"{name}.npz" for name in (*CORE_METHODS, *NEURAL_IDS.values())}
    if {path.name for path in results.glob("*.npz")} != expected_results:
        raise ValueError("Test results do not cover exactly the registered method matrix")
    test = cohort.indices("test")
    y, centers = cohort.labels(test), np.array([cohort.rows[i]["center"] for i in test])
    counts = bootstrap_counts(y, centers, repeats)
    summaries, details, patient_predictions, distributions, predictions = [], [], [], {}, {}
    lock = json.loads((OUTPUT / "pretest_lock.json").read_text())
    choices = lock["validation_selected_singleton_by_subset"]
    with np.load(results / "unimodal/unimodal_predictions.npz", allow_pickle=False) as data:
        if data["patient_ids"].tolist() != [cohort.rows[i]["patient_id"] for i in test]:
            raise ValueError("Unimodal reference patient order differs from the test matrix")
        singleton_p = data["probabilities"]
    singleton_point = [binary_metrics(y, singleton_p[:, m])["auroc"] for m in choices]
    singleton_boot = np.stack(
        [weighted_rank_metrics(y, singleton_p[:, m], counts)[0] for m in choices], axis=1
    )
    negative_transfer = []
    for path in sorted(results.glob("*.npz")):
        if not result_ready(path, cohort):
            raise ValueError("Missing test result provenance receipt")
        with np.load(path, allow_pickle=False) as d:
            p, thresholds, seeds = d["predictions"], d["thresholds"], d["seeds"]
            cal, cal_thresholds = d["calibrated"], d["calibrated_thresholds"]
        expected_seeds = (
            SEEDS if path.stem.startswith("GCPA") or path.stem in NEURAL_IDS.values() else SEEDS[:1]
        )
        if list(seeds) != list(expected_seeds) or p.shape != (len(expected_seeds), len(y), 7):
            raise ValueError(f"Incorrect test seed/patient/subset matrix: {path}")
        for variant, values, th in [("raw", p, thresholds), ("calibrated", cal, cal_thresholds)]:
            if values.size == 0:
                continue
            name = path.stem + ("" if variant == "raw" else "_calibrated")
            boot = bootstrap_predictions(y, values, counts)
            distributions[name] = boot["mean_missing_auroc"]
            predictions[name] = values
            per_seed = np.array(
                [[binary_metrics(y, seed_p[:, j])["auroc"] for j in range(7)] for seed_p in values]
            )
            summary = {
                "method": name,
                "seeds": len(values),
                "patients": len(y),
                "mean_missing_auroc": float(per_seed[:, :6].mean()),
                "mean_missing_seed_sd": float(per_seed[:, :6].mean(1).std(ddof=1))
                if len(values) > 1
                else 0.0,
                "full_auroc": float(per_seed[:, 6].mean()),
                "macro7_auroc": float(per_seed.mean()),
                "worst_subset_auroc": float(per_seed.mean(0).min()),
            }
            for metric in ["mean_missing_auroc", "full_auroc"]:
                ci = confidence_interval(boot[metric])
                summary[metric + "_ci_low"], summary[metric + "_ci_high"] = ci
            point_rows = [[binary_metrics(y, seed_p[:, j]) for j in range(7)] for seed_p in values]
            for metric in ("auprc", "brier", "log_loss"):
                points = np.array([[row[metric] for row in rows] for rows in point_rows])
                summary["mean_missing_" + metric] = float(points[:, :6].mean())
                summary["full_" + metric] = float(points[:, 6].mean())
            ap_ci = confidence_interval(boot["subset_auprc"][:, :6].mean(1))
            summary["mean_missing_auprc_ci_low"], summary["mean_missing_auprc_ci_high"] = ap_ci
            for j, subset_name in enumerate(SUBSET_NAMES):
                interval = confidence_interval(boot["subset_auroc"][:, j] - singleton_boot[:, j])
                negative_transfer.append(
                    {
                        "method": name,
                        "available_set": subset_name,
                        "validation_selected_singleton": SUBSET_NAMES[choices[j]],
                        "delta_auroc": float(per_seed[:, j].mean() - singleton_point[j]),
                        "delta_ci_low": interval[0],
                        "delta_ci_high": interval[1],
                        "comparison": "joint minus validation-selected available singleton; exploratory",
                    }
                )
            summaries.append(summary)
            for k, (seed_p, threshold, seed) in enumerate(zip(values, th, seeds, strict=True)):
                for j, row in enumerate(subset_metrics(y, seed_p, threshold)):
                    details.append({"method": name, "seed": int(seed), **row})
                    for position, index in enumerate(test):
                        patient_predictions.append(
                            {
                                "patient_id": cohort.rows[index]["patient_id"],
                                "split": "test",
                                "experiment": "B",
                                "method": name,
                                "seed": int(seed),
                                "available_set": SUBSET_NAMES[j],
                                "y_true": int(y[position]),
                                "p": float(seed_p[position, j]),
                            }
                        )
            print(f"Report {name}: mean missing={summary['mean_missing_auroc']:.4f}", flush=True)
    lock = json.loads((OUTPUT / "pretest_lock.json").read_text())
    comparisons = []
    for reference in lock["primary_comparisons"]:
        delta = distributions["GCPA"] - distributions[reference]
        row = {
            "method": "GCPA",
            "reference": reference,
            "difference_ci_low": confidence_interval(delta)[0],
            "difference_ci_high": confidence_interval(delta)[1],
            **paired_permutation(y, predictions["GCPA"], predictions[reference], repeats),
        }
        comparisons.append(row)
    for row, p in zip(comparisons, holm_adjust([r["p_value"] for r in comparisons]), strict=True):
        row["holm_p_value"] = p
    write_csv(results / "summary_metrics.csv", summaries)
    write_csv(results / "subset_metrics.csv", details)
    write_csv(results / "per_patient_predictions.csv", patient_predictions)
    write_csv(results / "paired_effects_ci.csv", comparisons)
    write_csv(results / "negative_transfer.csv", negative_transfer)
    write_json(
        results / "uncertainty_manifest.json",
        {
            "repeats": repeats,
            "confidence": 0.95,
            "unit": "patient",
            "strata": ["diagnosis", "center"],
            "seed_summary": "mean individual-fit metrics, not prediction ensemble",
            "pretest_lock_sha256": sha256(OUTPUT / "pretest_lock.json"),
        },
    )
    from .secondary_reports import report_secondary

    report_secondary(cohort, repeats=repeats)
    return summaries
