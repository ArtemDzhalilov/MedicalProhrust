"""Feature-only experiment input; identifiers/centers remain outside model inputs."""

import csv
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    temp.replace(path)


def read_csv(path):
    with Path(path).open(newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise ValueError("Refuse an empty report")
    columns = list(dict.fromkeys(k for row in rows for k in row))
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=columns)
        w.writeheader()
        w.writerows(rows)
    temp.replace(path)


@dataclass
class Cohort:
    features: np.ndarray
    rows: list
    source_hash: str
    feature_path: Path
    provenance: dict | None = None

    def indices(self, split):
        return np.flatnonzero([r["split"] == split for r in self.rows])

    def labels(self, indices):
        return np.array([int(self.rows[i]["label"]) for i in indices])

    def patient_features(self, pooling="mean", levels=5):
        indices = {1: [2], 3: [0, 2, 4], 5: [0, 1, 2, 3, 4]}[levels]
        x = self.features[:, :, indices]
        if pooling == "mean":
            return x.mean(2)
        if pooling == "max":
            return x.max(2)
        raise ValueError("Unsupported pooling")


def load_cohort(directory=None, positions=True, require_full=True):
    directory = Path(directory or ROOT / "outputs/features")
    name = "positions" if positions else "no_positions"
    feature_path = directory / f"picai_features_{name}.npz"
    rows = read_csv(directory / "index.csv")
    provenance = None
    if require_full:
        provenance = verify_extraction(directory, feature_path)
    with np.load(feature_path, allow_pickle=False) as d:
        x, ids = d["features"], d["patient_ids"].astype(str)
    if x.shape != (len(rows), 3, 5, 384) or x.dtype != np.float32 or not np.isfinite(x).all():
        raise ValueError("Invalid frozen feature matrix")
    if list(ids) != [r["patient_id"] for r in rows] or len(set(ids)) != len(ids):
        raise ValueError("Patient feature/index mismatch or duplicates")
    if require_full:
        expected = read_csv(ROOT / "data/processed/picai/patients.csv")
        keys = ("patient_id", "study_id", "split", "center", "label")
        if [tuple(r[k] for k in keys) for r in rows] != [
            tuple(r[k] for k in keys) for r in expected
        ]:
            raise ValueError("Cache differs from fixed cohort manifest")
        if len(rows) != 1476 or {
            s: sum(r["split"] == s for r in rows) for s in ["train", "val", "test"]
        } != {"train": 885, "val": 295, "test": 296}:
            raise ValueError("Incomplete cohort")
    return Cohort(x, rows, sha256(feature_path), feature_path, provenance)


def verify_extraction(directory, feature_path):
    """Bind feature consumer to completed extraction and current source receipts."""
    report = json.loads((directory / "verification_report.json").read_text())
    if (
        not report.get("verified")
        or not report.get("full_cohort")
        or report.get("patients") != 1476
    ):
        raise ValueError("Feature extraction is not a verified complete cohort")
    protocol = json.loads((directory / "protocol.json").read_text())
    protocol_hash = hashlib.sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest()
    if protocol_hash != report["protocol_sha256"] or protocol.get("input_mode") != "repeat_2d":
        raise ValueError("Feature extraction protocol mismatch")
    if report["output_sha256"].get(feature_path.name) != sha256(feature_path):
        raise ValueError("Feature bytes differ from extraction receipt")
    for name, expected in [
        ("index.csv", report["index_sha256"]),
        ("source_hashes.json", report["source_hashes_sha256"]),
    ]:
        if sha256(directory / name) != expected:
            raise ValueError(f"Extraction metadata changed: {name}")
    if sha256(ROOT / "data/processed/picai/patients.csv") != report["manifest_sha256"]:
        raise ValueError("Cohort manifest changed after extraction")
    for name, expected in protocol["code_sha256"].items():
        if sha256(ROOT / name) != expected:
            raise ValueError(f"Extractor implementation changed: {name}")
    manifest = json.loads((ROOT / "medicalprohrust/models/checkpoints.json").read_text())
    if protocol["checkpoint_manifest"] != manifest:
        raise ValueError("Extracted encoder weights differ from pinned protocol")
    sources = json.loads((directory / "source_hashes.json").read_text())
    rows = read_csv(ROOT / "data/processed/picai/patients.csv")
    if len(sources) != len(rows):
        raise ValueError("Incomplete source provenance")
    for row, source in zip(rows, sources, strict=True):
        if any(row[k] != source[k] for k in ("patient_id", "study_id")):
            raise ValueError("Source provenance patient order changed")
        image = ROOT / row["npz_path"]
        receipt = image.parent.parent / "receipts" / f"{image.stem}.json"
        if sha256(receipt) != source["receipt_sha256"]:
            raise ValueError("Acquisition receipt changed after extraction")
        recorded = json.loads(receipt.read_text())["npz_sha256"]
        if sha256(image) != source["npz_sha256"]:
            raise ValueError("Source image changed after extraction")
        if recorded != source["npz_sha256"]:
            raise ValueError("Image integrity source differs from acquisition receipt")
    return {
        "verification_report_sha256": sha256(directory / "verification_report.json"),
        "protocol_sha256": protocol_hash,
        "index_sha256": report["index_sha256"],
        "source_hashes_sha256": report["source_hashes_sha256"],
    }
