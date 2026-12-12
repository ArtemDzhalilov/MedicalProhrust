import io

import pytest
from PIL import Image

from scripts.prepare_buscot import (
    assign_splits,
    build_groups,
    check_invariants,
    decode_image,
    image_fingerprints,
    select_records,
)


def record(patient, modality="US", pathology="Benign"):
    return {
        "patient_id": patient,
        "modality": modality,
        "pathology_histology": {"pathology": pathology},
    }


def test_cap_counts_ineligible_source_images_before_selection():
    metadata = {str(i): record("over_limit") for i in range(16)}
    metadata["extra"] = record("over_limit", "NoBreast")
    metadata["allowed"] = record("other")
    selected, excluded = select_records(metadata)
    assert set(selected) == {"allowed"}
    assert len(excluded) == 17
    assert all("source_patient_has_more_than_16_images" in row["reason"] for row in excluded)


def test_unknown_labels_and_modalities_are_not_inferred():
    selected, excluded = select_records(
        {
            "ok": record("p1", "Doppler", "Malignant"),
            "unknown": record("p2", "", "Malignant"),
            "negative": record("p3", "US", "Negative"),
        }
    )
    assert set(selected) == {"ok"}
    assert len(excluded) == 2


def test_decode_keeps_doppler_color_and_hash_ignores_png_encoding():
    original = Image.new("RGB", (16, 16), (255, 0, 80))
    versions = []
    for compression in [0, 9]:
        stream = io.BytesIO()
        original.save(stream, format="PNG", compress_level=compression)
        versions.append(decode_image(stream.getvalue()))
    assert versions[0].getpixel((0, 0)) == (255, 0, 80)
    assert image_fingerprints(versions[0])[0] == image_fingerprints(versions[1])[0]


def test_decode_does_not_reveal_hidden_rgb_under_transparency():
    stream = io.BytesIO()
    Image.new("RGBA", (8, 8), (255, 0, 0, 0)).save(stream, format="PNG")
    assert decode_image(stream.getvalue()).getpixel((0, 0)) == (0, 0, 0)


def test_high_bit_depth_is_not_silently_clipped():
    stream = io.BytesIO()
    Image.new("I;16", (8, 8), 4095).save(stream, format="PNG")
    with pytest.raises(ValueError, match="explicit intensity-conversion"):
        decode_image(stream.getvalue())


def row(identifier, patient, pixel, source_url="", dhash="0000000000000000"):
    return {
        "record_id": identifier,
        "patient_id": patient,
        "pixel_sha256": pixel,
        "source_url": source_url,
        "dhash": dhash,
        "width": 100,
        "height": 100,
        "source": "source",
        "label": int(identifier[-1]) % 2,
        "modality": "US",
    }


def test_patient_and_duplicate_links_are_transitive_across_sources():
    rows = [
        row("a0", "p1", "x"),
        row("a1", "p1", "y"),
        row("a2", "p2", "y"),
        row("a3", "p3", "z", "https://example.org/case"),
        row("a4", "p2", "w", "https://example.org/case"),
    ]
    build_groups(rows)
    assert len({item["group_id"] for item in rows}) == 1


def test_near_copy_candidates_cannot_cross_split_groups():
    rows = [
        row("a0", "p1", "x", dhash="aaaaaaaaaaaaaaaa"),
        row("a1", "p2", "y", dhash="aaaaaaaaaaaaaaab"),
    ]
    matches = build_groups(rows)
    assert len(matches) == 1
    assert rows[0]["group_id"] == rows[1]["group_id"]


def test_split_is_reproducible_and_prevents_patient_leakage():
    rows = []
    for index in range(1200):
        item = row(f"r{index}", f"patient_{index // 2}", f"pixels_{index}")
        item["modality"] = "Doppler" if index % 10 == 0 else "US"
        rows.append(item)
    build_groups(rows)
    first = assign_splits(rows)
    second = assign_splits(list(reversed(rows)))
    assert first == second
    for patient in {item["patient_id"] for item in rows}:
        assert len({item["split"] for item in rows if item["patient_id"] == patient}) == 1
    assert {item["split"] for item in rows} == {"train", "val", "test"}


def test_cross_split_pixel_leakage_is_rejected():
    rows = []
    for index in range(1200):
        item = row(f"r{index}", f"patient_{index}", f"pixels_{index}")
        item["group_id"] = f"g{index}"
        item["split"] = ["train", "val", "test"][index % 3]
        rows.append(item)
    check_invariants(rows)
    rows[1]["pixel_sha256"] = rows[0]["pixel_sha256"]
    try:
        check_invariants(rows)
    except AssertionError as error:
        assert "pixel_sha256" in str(error)
    else:
        raise AssertionError("Pixel leakage was not detected")
