"""Feature cache integrity and exact identity/order preservation."""

import csv
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from medicalprohrust.experiments.features import (
    FEATURE_SHAPE,
    atomic_npz,
    extract_patient,
    patient_signature,
    read_cached_patient,
    read_patient_index,
    validate_features,
)


def write_index(path, rows):
    columns = ["patient_id", "study_id", "split", "center", "label", "npz_path"]
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for patient, split in rows:
            writer.writerow(
                dict(zip(columns, [patient, "s", split, "C", 0, "unused.npz"], strict=True))
            )


def test_index_preserves_order_and_rejects_duplicate_patients(tmp_path):
    path = tmp_path / "index.csv"
    write_index(path, [("002", "test"), ("001", "train")])
    assert [row["patient_id"] for row in read_patient_index(path)] == ["002", "001"]
    write_index(path, [("001", "test"), ("001", "train")])
    with pytest.raises(ValueError, match="unique"):
        read_patient_index(path)
    write_index(path, [("001", "invalid")])
    with pytest.raises(ValueError, match="split"):
        read_patient_index(path)


@pytest.mark.parametrize("corruption", ["nan", "dtype", "shape"])
def test_feature_cache_rejects_invalid_arrays(corruption):
    features = np.zeros(FEATURE_SHAPE, np.float32)
    if corruption == "nan":
        features[0, 0, 0] = np.nan
    elif corruption == "dtype":
        features = features.astype(np.float64)
    else:
        features = features[:, :4]
    with pytest.raises(ValueError):
        validate_features(features)


def test_resume_rejects_signature_changes_and_corrupt_features(tmp_path):
    path = tmp_path / "patient.npz"
    a = np.arange(np.prod(FEATURE_SHAPE), dtype=np.float32).reshape(FEATURE_SHAPE)
    atomic_npz(path, signature=np.array("matching"), positions=a, no_positions=a + 1)
    cached = read_cached_patient(path, "matching")
    np.testing.assert_array_equal(cached["positions"], a)
    assert read_cached_patient(path, "different_protocol") is None
    a[0, 0, 0] = np.nan
    atomic_npz(path, signature=np.array("matching"), positions=a, no_positions=a)
    assert read_cached_patient(path, "matching") is None
    assert not list(tmp_path.glob("*.tmp"))


def test_source_or_protocol_changes_invalidate_signature(tmp_path):
    image = tmp_path / "image.npz"
    receipt = tmp_path / "receipt.json"
    image.write_bytes(b"source1")
    receipt.write_text(json.dumps({"output_grid": {"depth": 3}}))
    row = {"patient_id": "001", "study_id": "01"}
    original = patient_signature("protocol1", row, image, receipt)
    assert original != patient_signature("protocol2", row, image, receipt)
    image.write_bytes(b"source2")
    assert original != patient_signature("protocol1", row, image, receipt)
    image.write_bytes(b"source1")
    receipt.write_text(json.dumps({"output_grid": {"depth": 4}}))
    assert original != patient_signature("protocol1", row, image, receipt)


def test_extractor_matches_existing_encode_patient():
    root = Path(__file__).resolve().parents[1]
    image = root / "data/processed/picai/patients/10000_1000000.npz"
    if not image.exists():
        pytest.skip("Requires local PI-CAI")
    from medicalprohrust.models import load_provicnet_encoders

    previous = torch.get_num_threads()
    torch.set_num_threads(2)
    try:
        models = load_provicnet_encoders()
        receipt = image.parent.parent / "receipts" / f"{image.stem}.json"
        actual = extract_patient(models, image, receipt, batch_size=5)
        for sequence_index, model in enumerate(models.values()):
            for mode in ("positions", "no_positions"):
                expected = model.encode_patient(
                    image,
                    mode="repeat_2d",
                    return_slices=True,
                    use_positions=mode == "positions",
                    batch_size=5,
                )
                np.testing.assert_allclose(
                    actual[mode][sequence_index], expected.numpy(), rtol=0, atol=0
                )
    finally:
        torch.set_num_threads(previous)
