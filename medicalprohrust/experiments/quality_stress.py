"""Prespecified image-level HBV Gaussian noise, frozen inference and paired metrics.

No embedding noise is substituted for degraded images. All image operations use
only one patient's image pixels, geometric support and original receipt geometry.
The global pretest lock must validate before any quality-feature generation.
"""

import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import torch

from medicalprohrust.models import ProViCNetDWIEncoder
from medicalprohrust.models.provicnet import CHECKPOINTS

from .data import ROOT, load_cohort, sha256, write_csv, write_json
from .features import atomic_npz
from .metrics import (
    SUBSET_NAMES,
    binary_metrics,
    bootstrap_counts,
    bootstrap_predictions,
    confidence_interval,
)
from .neural_runner import predict_neural_bundle

CONFIG = ROOT / "configs/quality_stress.json"
OUTPUT = ROOT / "outputs/experiments/quality_stress"


def stable_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def quality_code_hashes():
    files = [Path(__file__), ROOT / "scripts/run_quality_stress.py", CONFIG]
    files += sorted((ROOT / "medicalprohrust/models").rglob("*.py"))
    return {str(path.relative_to(ROOT)): sha256(path) for path in files}


def noise_seed(source_sha256, alpha, seed):
    return int(
        stable_hash(dict(source_sha256=source_sha256, alpha=float(alpha), seed=int(seed)))[:16], 16
    )


def perturb_hbv(images, valid, alpha, source_sha256, seed=20261031):
    """Add noise to valid HBV pixels, preserving invalid pixels exactly."""
    images = np.asarray(images)
    valid = np.asarray(valid)
    if images.ndim != 3 or valid.shape != images.shape or not ((valid == 0) | (valid == 1)).all():
        raise ValueError("Expected HBV planes and matching binary geometric support")
    if images.dtype != np.float32 or not np.isfinite(images).all() or not valid.any():
        raise ValueError("Expected finite float32 image planes and nonempty support")
    if not np.isfinite(alpha) or alpha < 0:
        raise ValueError("Noise alpha must be finite and nonnegative")
    output = images.copy()
    valid = valid.astype(bool)
    std = float(images[valid].astype(np.float64).std(ddof=0))
    derived = noise_seed(source_sha256, alpha, seed)
    if alpha:
        rng = np.random.Generator(np.random.PCG64(derived))
        noise = rng.standard_normal(int(valid.sum()), dtype=np.float32)
        output[valid] = images[valid] + noise * (float(alpha) * std)
    return output, dict(
        alpha=float(alpha),
        valid_image_std=std,
        sigma=float(alpha) * std,
        rng_seed=derived,
        valid_pixels=int(valid.sum()),
    )


def _sources(cohort):
    source_path = cohort.feature_path.parent / "source_hashes.json"
    source = {row["patient_id"]: row for row in json.loads(source_path.read_text())}
    cases = []
    for i in cohort.indices("test"):
        row = cohort.rows[i]
        entry = source[row["patient_id"]]
        cases.append(
            dict(
                patient_id=row["patient_id"],
                study_id=row["study_id"],
                npz_path=f"data/processed/picai/patients/{row['patient_id']}_{row['study_id']}.npz",
                npz_sha256=entry["npz_sha256"],
                receipt_sha256=entry["receipt_sha256"],
            )
        )
    return cases


def protocol_definition(cohort):
    config = json.loads(CONFIG.read_text())
    if (
        config["noise_std_fractions"] != [0, 0.1, 0.25, 0.5]
        or config["perturbed_sequence"] != "hbv"
    ):
        raise ValueError("Quality configuration differs from prespecified stress design")
    return dict(
        config=config,
        config_sha256=sha256(CONFIG),
        feature_sha256=cohort.source_hash,
        code_sha256=quality_code_hashes(),
        checkpoint=CHECKPOINTS["hbv"],
        sources=_sources(cohort),
        labels_used=False,
        cohort_statistics_fitted=False,
    )


def prespec_quality(cohort=None, output_dir=None):
    """Write source/config fixture only; no images, labels or clinical metrics read."""
    cohort = cohort or load_cohort()
    directory = Path(output_dir or OUTPUT)
    directory.mkdir(parents=True, exist_ok=True)
    protocol = protocol_definition(cohort)
    path = directory / "protocol.json"
    if path.exists():
        if json.loads(path.read_text()) != protocol:
            raise ValueError("Quality protocol changed; do not overwrite a pretest fixture")
    else:
        write_json(path, protocol)
    return protocol


def _tag(alpha):
    return f"{float(alpha):g}".replace(".", "p")


@torch.inference_mode()
def extract_hbv_case(model, case, alpha, seed, batch_size=5):
    path = ROOT / case["npz_path"]
    receipt_path = path.parent.parent / "receipts" / f"{path.stem}.json"
    if sha256(path) != case["npz_sha256"] or sha256(receipt_path) != case["receipt_sha256"]:
        raise ValueError("Quality-stress source image or geometry changed")
    with np.load(path, allow_pickle=False) as data:
        images, valid = data["images"], data["valid"]
    if images.shape != (3, 5, 256, 256) or valid.shape != images.shape:
        raise ValueError("Unexpected compact source shape")
    receipt = json.loads(receipt_path.read_text())
    if receipt["npz_sha256"] != case["npz_sha256"]:
        raise ValueError("Image and preparation receipt disagree")
    grid = receipt["output_grid"]
    positions = [[z, grid["size"][2]] for z in grid["t2_z_indices"]]
    noisy, details = perturb_hbv(images[1], valid[1], alpha, case["npz_sha256"], seed)
    vectors = (
        model.encode_slices(
            noisy, mode="repeat_2d", valid=valid[1], positions=positions, batch_size=batch_size
        )
        .cpu()
        .numpy()
    )
    if vectors.shape != (5, 384) or not np.isfinite(vectors).all():
        raise RuntimeError("Nonfinite or malformed quality features")
    return vectors.astype(np.float32), details


def generate_quality_features(cohort, protocol, directory, device="auto"):
    """Generate only after the global lock validates; no labels accepted."""
    from .runner import validate_lock

    validate_lock(cohort)
    directory = Path(directory)
    selected = (
        "mps"
        if device == "auto" and torch.backends.mps.is_available()
        else "cpu"
        if device == "auto"
        else device
    )
    if selected not in {"cpu", "mps"}:
        raise ValueError("Quality extraction device must be cpu or mps")
    model = ProViCNetDWIEncoder(device=selected)
    config = protocol["config"]
    indices = cohort.indices("test")
    original = cohort.features[indices]
    if len(indices) != protocol["config"]["test_patients"]:
        raise ValueError("Quality stress requires the full fixed 296-patient test cohort")
    cases = protocol["sources"]
    ids = np.array([case["patient_id"] for case in cases])
    if ids.tolist() != [cohort.rows[i]["patient_id"] for i in indices]:
        raise ValueError("Quality case/feature order mismatch")
    protocol_hash = sha256(directory / "protocol.json")
    paths = {}
    for alpha in config["noise_std_fractions"]:
        target = directory / f"features_{_tag(alpha)}.npz"
        receipt_path = target.with_suffix(".json")
        if receipt_path.exists():
            info = json.loads(receipt_path.read_text())
            if info["protocol_sha256"] != protocol_hash or info["features_sha256"] != sha256(
                target
            ):
                raise ValueError("Quality feature cache source/checksum mismatch")
            paths[alpha] = target
            continue
        feature = original.copy()
        details = []
        for j, case in enumerate(cases):
            cache = directory / "patients" / f"alpha_{_tag(alpha)}" / f"{case['patient_id']}.npz"
            cache.parent.mkdir(parents=True, exist_ok=True)
            signature = stable_hash(
                dict(protocol_sha256=protocol_hash, case=case, alpha=alpha, device=selected)
            )
            vector = None
            if cache.exists():
                with np.load(cache, allow_pickle=False) as data:
                    if str(data["signature"]) == signature:
                        vector = data["features"]
                        detail = json.loads(str(data["noise_details"]))
            if vector is None:
                vector, detail = extract_hbv_case(
                    model, case, alpha, config["seed"], config["inference_batch_size"]
                )
                atomic_npz(
                    cache,
                    features=vector,
                    signature=np.array(signature),
                    noise_details=np.array(json.dumps(detail)),
                )
            if vector.shape != (5, 384) or not np.isfinite(vector).all():
                raise ValueError("Invalid resumed HBV quality features")
            if alpha == 0 and not np.allclose(
                vector,
                original[j, 1],
                atol=config["zero_noise_cache_parity_atol"],
                rtol=config["zero_noise_cache_parity_rtol"],
            ):
                raise RuntimeError(
                    "Zero-noise features fail original cache parity; stop stress evaluation"
                )
            if alpha == 0:
                detail["cache_max_abs_difference"] = float(np.abs(vector - original[j, 1]).max())
            feature[j, 1] = vector
            details.append(dict(patient_id=case["patient_id"], **detail))
            if (j + 1) % 25 == 0:
                print(f"quality HBV alpha={alpha:g} {j + 1}/{len(cases)}", flush=True)
        if not np.array_equal(feature[:, [0, 2]], original[:, [0, 2]]):
            raise RuntimeError("Untouched sequence features changed")
        atomic_npz(target, features=feature.astype(np.float32), patient_ids=ids)
        write_json(
            receipt_path,
            dict(
                protocol_sha256=protocol_hash,
                features_sha256=sha256(target),
                device=selected,
                shape=list(feature.shape),
                noise=details,
                alpha_zero_parity_verified=alpha == 0,
                untouched_t2_adc_exact=True,
                labels_used=False,
            ),
        )
        paths[alpha] = target
    return paths


def _predict_models(x, lock):
    output = {}
    methods = ["GPA", "GCPA", "GPA_UNIT", "E1", "E3"]
    for method in methods:
        probabilities, calibrated, seeds = [], [], []
        folders = sorted(
            (ROOT / "outputs/experiments/B/core" / method).glob("seed_*"),
            key=lambda p: int(p.name.split("_")[1]),
        )
        for folder in folders:
            info = json.loads((folder / "selection.json").read_text())
            p = joblib.load(folder / "bundle.joblib").predict(x)
            probabilities.append(p)
            seeds.append(info["seed"])
            if lock["calibration_required"]:
                from .runner import calibrate

                calibrated.append(calibrate(joblib.load(folder / "calibration.joblib"), p))
        if not probabilities:
            raise ValueError(f"No locked selected fits for {method}")
        output[method] = dict(
            predictions=np.stack(probabilities),
            calibrated=np.stack(calibrated) if calibrated else np.empty(0),
            seeds=np.array(seeds),
        )
    strongest = lock["strongest_learned_fusion"]
    if strongest == "F1":
        folder = ROOT / "outputs/experiments/B/core/F1/seed_11"
        p = joblib.load(folder / "bundle.joblib").predict(x)
        calibrated = []
        if lock["calibration_required"]:
            from .runner import calibrate

            calibrated.append(calibrate(joblib.load(folder / "calibration.joblib"), p))
        output["F1"] = dict(
            predictions=p[None],
            calibrated=np.stack(calibrated) if calibrated else np.empty(0),
            seeds=np.array([11]),
        )
    else:
        reverse = {"F2": "concat_mlp", "H": "hemis", "E": "embracenet", "S": "sfusion"}
        kind = reverse[strongest]
        directory = ROOT / "outputs/experiments/B/neural" / kind
        p = predict_neural_bundle(directory, x)
        selection = json.loads((directory / "selection.json").read_text())
        calibrated = []
        if lock["calibration_required"]:
            from .runner import calibrate

            for k, entry in enumerate(selection["seeds"]):
                calibrated.append(
                    calibrate(
                        joblib.load(directory / f"seed_{entry['seed']}" / "calibration.joblib"),
                        p[k],
                    )
                )
        output[strongest] = dict(
            predictions=p,
            calibrated=np.stack(calibrated) if calibrated else np.empty(0),
            seeds=np.array([entry["seed"] for entry in selection["seeds"]]),
        )
    return output


def run_quality_stress(cohort=None, output_dir=None, device="auto"):
    from .runner import validate_lock

    cohort = cohort or load_cohort()
    lock = validate_lock(cohort)  # This MUST precede image reading/generation or any test metric.
    directory = Path(output_dir or OUTPUT)
    path = directory / "protocol.json"
    if not path.exists():
        raise ValueError("Quality protocol was not prespecified before the global lock")
    protocol = json.loads(path.read_text())
    if protocol != protocol_definition(cohort):
        raise ValueError("Quality protocol differs from its pretest source/config fixture")
    if str(CONFIG.relative_to(ROOT)) not in lock["package_code_sha256"]:
        raise ValueError("Quality configuration was not included in the global pretest lock")
    anchored = lock.get("quality_protocol_sha256") or lock.get("artifact_sha256", {}).get(
        "quality_stress/protocol.json"
    )
    if anchored != sha256(path):
        raise ValueError("Quality source fixture was not anchored in the global pretest lock")
    paths = generate_quality_features(cohort, protocol, directory, device)
    indices = cohort.indices("test")
    y = cohort.labels(indices)
    centers = np.array([cohort.rows[i]["center"] for i in indices])
    counts = bootstrap_counts(
        y, centers, protocol["config"]["bootstrap_repeats"], protocol["config"]["bootstrap_seed"]
    )
    rows, summary, reference, reference_points, reference_predictions = [], [], {}, {}, {}
    for alpha in protocol["config"]["noise_std_fractions"]:
        with np.load(paths[alpha], allow_pickle=False) as data:
            x = data["features"].mean(2)
            ids = data["patient_ids"]
        predictions = _predict_models(x, lock)
        for method, arrays in predictions.items():
            atomic_npz(
                directory / f"predictions_{_tag(alpha)}_{method}.npz", patient_ids=ids, **arrays
            )
            for mode, key in [("raw", "predictions"), ("calibrated", "calibrated")]:
                p = arrays[key]
                if not p.size:
                    continue
                distribution = bootstrap_predictions(y, p, counts)
                original = reference.setdefault((method, mode), distribution)
                baseline_p = reference_predictions.setdefault((method, mode), p)
                if not np.allclose(
                    p[:, :, [0, 2, 4]], baseline_p[:, :, [0, 2, 4]], atol=1e-7, rtol=0
                ):
                    raise RuntimeError(
                        "HBV image noise altered predictions for a subset without HBV"
                    )
                thresholds = lock["thresholds"][method][mode]
                for j, name in enumerate(SUBSET_NAMES):
                    values = [
                        binary_metrics(y, seed_p[:, j], thresholds[k]) for k, seed_p in enumerate(p)
                    ]
                    record = dict(
                        alpha=alpha,
                        method=method,
                        mode=mode,
                        available_set=name,
                        patients=len(y),
                        seeds=len(p),
                    )
                    for metric in values[0]:
                        record[metric] = float(np.mean([v[metric] for v in values]))
                    record.update(
                        auroc_ci_low=confidence_interval(distribution["subset_auroc"][:, j])[0],
                        auroc_ci_high=confidence_interval(distribution["subset_auroc"][:, j])[1],
                        auprc_ci_low=confidence_interval(distribution["subset_auprc"][:, j])[0],
                        auprc_ci_high=confidence_interval(distribution["subset_auprc"][:, j])[1],
                    )
                    rows.append(record)
                per_seed = np.array(
                    [[binary_metrics(y, seed_p[:, j])["auroc"] for j in range(7)] for seed_p in p]
                )
                change = distribution["mean_missing_auroc"] - original["mean_missing_auroc"]
                point = float(per_seed[:, :6].mean())
                baseline_point = reference_points.setdefault((method, mode), point)
                summary.append(
                    dict(
                        alpha=alpha,
                        method=method,
                        mode=mode,
                        patients=len(y),
                        seeds=len(p),
                        mean_missing_auroc=point,
                        mean_missing_ci_low=confidence_interval(distribution["mean_missing_auroc"])[
                            0
                        ],
                        mean_missing_ci_high=confidence_interval(
                            distribution["mean_missing_auroc"]
                        )[1],
                        mean_missing_seed_sd=float(per_seed[:, :6].mean(1).std(ddof=1))
                        if len(p) > 1
                        else 0.0,
                        full_auroc=float(per_seed[:, 6].mean()),
                        full_ci_low=confidence_interval(distribution["full_auroc"])[0],
                        full_ci_high=confidence_interval(distribution["full_auroc"])[1],
                        delta_vs_clean=point - baseline_point,
                        delta_ci_low=confidence_interval(change)[0],
                        delta_ci_high=confidence_interval(change)[1],
                    )
                )
    write_csv(directory / "metrics.csv", rows)
    write_csv(directory / "summary.csv", summary)
    validate_lock(cohort)
    write_json(
        directory / "evaluation_report.json",
        dict(
            status="locked_artificial_image_noise_evaluation",
            protocol_sha256=sha256(path),
            pretest_lock_sha256=sha256(ROOT / "outputs/experiments/pretest_lock.json"),
            metric_rows=len(rows),
            summary_rows=len(summary),
            noise_realizations=1,
            interpretation="Artificial valid-pixel Gaussian noise only; not new-device validation",
            test_tuning=False,
        ),
    )
    return summary
