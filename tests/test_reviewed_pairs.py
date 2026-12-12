import pytest

from scripts.export_reviewed_pairs import validate_pairs


def pair_rows():
    common = {"patient_id": "p1", "group_id": "g1", "split": "train", "label": "1"}
    return [
        {**common, "record_id": "a", "modality": "US", "pixel_sha256": "x", "image_path": "a.png"},
        {
            **common,
            "record_id": "b",
            "modality": "Doppler",
            "pixel_sha256": "y",
            "image_path": "b.png",
        },
    ]


def review(status="confirmed_same_lesion"):
    return {
        "source_id": "a",
        "target_id": "b",
        "status": status,
        "evidence": "Reviewed source case",
    }


def test_patient_level_candidates_are_not_automatically_alignment_pairs():
    assert validate_pairs(pair_rows(), [review("unreviewed")]) == []


def test_confirmed_pair_export_contains_no_diagnostic_label():
    pairs = validate_pairs(pair_rows(), [review()])
    assert len(pairs) == 1
    assert "label" not in pairs[0]
    assert "diagnosis" not in pairs[0]


def test_pair_export_rejects_split_leakage():
    rows = pair_rows()
    rows[1]["split"] = "test"
    with pytest.raises(ValueError, match="crosses split"):
        validate_pairs(rows, [review()])


def test_pair_export_rejects_identical_images_and_conflicting_labels():
    rows = pair_rows()
    rows[1]["pixel_sha256"] = "x"
    with pytest.raises(ValueError, match="Identical pixels"):
        validate_pairs(rows, [review()])
    rows = pair_rows()
    rows[1]["label"] = "0"
    with pytest.raises(ValueError, match="conflicting diagnostic"):
        validate_pairs(rows, [review()])
