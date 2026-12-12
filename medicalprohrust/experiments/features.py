"""Resumable, image-only frozen feature extraction with auditable provenance."""

import csv
import hashlib
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from medicalprohrust.models import load_provicnet_encoders
from medicalprohrust.models.provicnet import MANIFEST, SEQUENCES

ROOT = Path(__file__).resolve().parents[2]
FEATURE_SHAPE = (3, 5, 384)
MODES = ("positions", "no_positions")


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def stable_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def atomic_npz(path, **arrays):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    temporary.replace(path)


def read_patient_index(path):
    with Path(path).open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    required = {"patient_id", "study_id", "split", "center", "label", "npz_path"}
    if not rows or not required <= set(rows[0]):
        raise ValueError("Patient manifest is empty or missing required columns")
    ids = [row["patient_id"] for row in rows]
    if len(ids) != len(set(ids)):
        raise ValueError("Expected one study per unique patient")
    if any(row["split"] not in {"train", "val", "test"} for row in rows):
        raise ValueError("Invalid split in patient manifest")
    return rows


def code_provenance():
    paths = [Path(__file__), ROOT / "scripts/extract_picai_features.py"]
    paths += sorted((ROOT / "medicalprohrust/models").rglob("*.py"))
    paths.append(ROOT / "medicalprohrust/models/checkpoints.json")
    return {str(path.relative_to(ROOT)): sha256(path) for path in paths}


def extraction_protocol(device, batch_size):
    return {
        "version": 1,
        "input_mode": "repeat_2d",
        "modes": list(MODES),
        "shape_per_patient": list(FEATURE_SHAPE),
        "dtype": "float32",
        "checkpoint_manifest": MANIFEST,
        "code_sha256": code_provenance(),
        "position_geometry": "output_grid.t2_z_indices and output_grid.size[2]",
        "device": device,
        "batch_size": batch_size,
        "torch": torch.__version__,
        "numpy": np.__version__,
        "labels_used_for_extraction": False,
        "cohort_statistics_fitted": False,
    }


def patient_signature(protocol, row, image_path, receipt_path):
    return stable_hash(
        {
            "protocol": protocol,
            "patient_id": row["patient_id"],
            "study_id": row["study_id"],
            "npz_sha256": sha256(image_path),
            "receipt_sha256": sha256(receipt_path),
        }
    )


def validate_features(features):
    features = np.asarray(features)
    if features.shape != FEATURE_SHAPE or features.dtype != np.float32:
        raise ValueError(
            f"Expected float32 features {FEATURE_SHAPE}, got {features.shape}/{features.dtype}"
        )
    if not np.isfinite(features).all():
        raise ValueError("Nonfinite feature cache")
    return features


def read_cached_patient(path, signature):
    path = Path(path)
    if not path.exists():
        return None
    try:
        with np.load(path, allow_pickle=False) as data:
            if str(data["signature"]) != signature:
                return None
            return {mode: validate_features(data[mode]) for mode in MODES}
    except (ValueError, KeyError, OSError, EOFError):
        return None


@torch.inference_mode()
def extract_patient(models, image_path, receipt_path, batch_size=5):
    with np.load(image_path, allow_pickle=False) as data:
        images, valid = data["images"], data["valid"]
    if images.shape != (3, 5, 256, 256) or valid.shape != images.shape:
        raise ValueError("Unexpected compact PI-CAI image shape")
    receipt = json.loads(Path(receipt_path).read_text())
    if sha256(image_path) != receipt["npz_sha256"]:
        raise ValueError("Image NPZ differs from its preparation receipt")
    grid = receipt["output_grid"]
    if len(grid["t2_z_indices"]) != 5:
        raise ValueError("Expected five geometric slice levels")
    positions = torch.tensor(
        [[z, grid["size"][2]] for z in grid["t2_z_indices"]], dtype=torch.float32
    )
    output = {mode: [] for mode in MODES}
    for sequence_index, sequence in enumerate(SEQUENCES):
        model = models[sequence]
        if model.training or any(p.requires_grad for p in model.parameters()):
            raise ValueError("Extraction requires frozen evaluation encoders")
        # Normalize separately for this patient's sequence, identically to encode_patient.
        prepared, masks = model.preprocessor.repeat_2d(
            images[sequence_index], valid[sequence_index]
        )
        for mode in MODES:
            vectors = []
            for start in range(0, 5, batch_size):
                stop = start + batch_size
                pos = positions[start:stop].to(model.device) if mode == "positions" else None
                vectors.append(
                    model(
                        prepared[start:stop].to(model.device),
                        positions=pos,
                        valid=masks[start:stop].to(model.device),
                    )
                    .detach()
                    .cpu()
                    .numpy()
                )
            output[mode].append(np.concatenate(vectors, axis=0))
    return {
        mode: validate_features(np.stack(values).astype(np.float32))
        for mode, values in output.items()
    }


def extract_cohort(*, manifest=None, output_dir=None, device="mps", batch_size=5, limit=None):
    manifest = Path(manifest or ROOT / "data/processed/picai/patients.csv")
    output_dir = Path(output_dir or ROOT / "outputs/features")
    output_dir.mkdir(parents=True, exist_ok=True)
    patient_dir = output_dir / "patients"
    patient_dir.mkdir(exist_ok=True)
    # Advisory exclusive lock prevents duplicate GPU extraction by another process.
    import fcntl

    with (output_dir / "extract.lock").open("w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("Another live extraction owns this output directory") from exc
        lock.write(str(os.getpid()))
        lock.flush()
        rows = read_patient_index(manifest)
        if limit is not None:
            rows = rows[:limit]
        protocol = extraction_protocol(device, batch_size)
        protocol_hash = stable_hash(protocol)
        atomic_json(output_dir / "protocol.json", protocol)
        models = load_provicnet_encoders(device=device)
        collected = {mode: [] for mode in MODES}
        source_hashes = []
        started = time.monotonic()
        resumed = 0
        for index, row in enumerate(rows):
            image_path = ROOT / row["npz_path"]
            receipt_path = image_path.parent.parent / "receipts" / f"{image_path.stem}.json"
            signature = patient_signature(protocol_hash, row, image_path, receipt_path)
            cache_path = patient_dir / f"{row['patient_id']}_{row['study_id']}.npz"
            cached = read_cached_patient(cache_path, signature)
            if cached is None:
                cached = extract_patient(models, image_path, receipt_path, batch_size)
                atomic_npz(cache_path, signature=np.array(signature), **cached)
            else:
                resumed += 1
            for mode in MODES:
                collected[mode].append(cached[mode])
            source_hashes.append(
                {
                    "patient_id": row["patient_id"],
                    "study_id": row["study_id"],
                    "npz_sha256": sha256(image_path),
                    "receipt_sha256": sha256(receipt_path),
                    "cache_signature": signature,
                }
            )
            if (index + 1) % 10 == 0 or index == 0 or index + 1 == len(rows):
                progress = {
                    "pid": os.getpid(),
                    "completed": index + 1,
                    "expected": len(rows),
                    "resumed": resumed,
                    "elapsed_seconds": time.monotonic() - started,
                    "updated_at": datetime.now(timezone.utc).isoformat(),
                    "protocol_sha256": protocol_hash,
                }
                atomic_json(output_dir / "progress.json", progress)
                print(json.dumps(progress), flush=True)
        patient_ids = np.asarray([row["patient_id"] for row in rows])
        output_hashes = {}
        for mode in MODES:
            features = np.stack(collected[mode]).astype(np.float32)
            if features.shape != (len(rows), *FEATURE_SHAPE) or not np.isfinite(features).all():
                raise ValueError("Full cohort cache integrity failure")
            path = output_dir / f"picai_features_{mode}.npz"
            atomic_npz(path, features=features, patient_ids=patient_ids)
            output_hashes[path.name] = sha256(path)
        columns = ["patient_id", "study_id", "split", "center", "label"]
        with (output_dir / "index.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=columns)
            writer.writeheader()
            writer.writerows({key: row[key] for key in columns} for row in rows)
        atomic_json(output_dir / "source_hashes.json", source_hashes)
        report = {
            "verified": True,
            "full_cohort": limit is None,
            "patients": len(rows),
            "shape": [len(rows), *FEATURE_SHAPE],
            "protocol_sha256": protocol_hash,
            "manifest_sha256": sha256(manifest),
            "index_sha256": sha256(output_dir / "index.csv"),
            "output_sha256": output_hashes,
            "source_hashes_sha256": sha256(output_dir / "source_hashes.json"),
            "elapsed_seconds_this_run": time.monotonic() - started,
            "resumed_patients": resumed,
            "device": device,
            "batch_size": batch_size,
            "test_labels_used_for_model_selection": False,
            "models": {key: model.load_report for key, model in models.items()},
            "verified_at": datetime.now(timezone.utc).isoformat(),
        }
        atomic_json(output_dir / "verification_report.json", report)
        return report
