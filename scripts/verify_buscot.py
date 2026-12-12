"""Independently inspect prepared files, hashes, grouping and storage constraints."""

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

from PIL import Image

from scripts.audit_modality_color import COLOR_FRACTION_THRESHOLD
from scripts.prepare_buscot import PUBLICATION_SOURCES, check_invariants, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    args = parser.parse_args()
    root = args.root.resolve()
    directory = root / "data/processed/buscot"
    with (directory / "cohort.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        row["label"] = int(row["label"])
    check_invariants(rows)
    report = json.loads((directory / "preparation_report.json").read_text())
    for index, row in enumerate(rows, 1):
        raw = root / row["raw_path"]
        prepared = root / row["image_path"]
        assert hashlib.sha256(raw.read_bytes()).hexdigest() == row["raw_sha256"], raw
        assert hashlib.sha256(prepared.read_bytes()).hexdigest() == row["prepared_sha256"], prepared
        with Image.open(prepared) as image:
            image.load()
            assert image.mode == "RGB" and list(image.size) == report["image_size"], prepared
        if index % 1000 == 0:
            print(f"Verified {index}/{len(rows)} prepared images", flush=True)
    with (directory / "alignment_train_images.csv").open(newline="") as stream:
        alignment = list(csv.DictReader(stream))
    assert set(alignment[0]) == {"record_id", "patient_id", "group_id", "modality", "image_path"}
    train_ids = {row["record_id"] for row in rows if row["split"] == "train"}
    assert {row["record_id"] for row in alignment} == train_ids
    for split in ["train", "val", "test"]:
        with (directory / f"{split}.csv").open(newline="") as stream:
            exported = list(csv.DictReader(stream))
        assert {row["record_id"] for row in exported} == {
            row["record_id"] for row in rows if row["split"] == split
        }
    qc_report = directory / "image_type_qc_report.json"
    if not qc_report.exists():
        raise RuntimeError("Run scripts.audit_modality_color before final verification")
    with (directory / "image_type_qc.csv").open(newline="") as stream:
        qc = {row["record_id"]: row for row in csv.DictReader(stream)}
    by_id = {row["record_id"]: row for row in rows}
    assert set(qc) == set(by_id)
    for split in ["train", "val", "test"]:
        for prefix, modality, colored in [
            ("us_source_grayscale", "US", False),
            ("doppler_target_color", "Doppler", True),
        ]:
            with (directory / f"{prefix}_{split}.csv").open(newline="") as stream:
                selected = list(csv.DictReader(stream))
            assert selected, f"Empty {prefix} {split}"
            assert {row["label"] for row in selected} == {"0", "1"}
            for row in selected:
                reference = by_id[row["record_id"]]
                assert reference["split"] == split and reference["modality"] == modality
                assert reference["source"] not in PUBLICATION_SOURCES
                has_color = (
                    float(qc[row["record_id"]]["colored_fraction"]) > COLOR_FRACTION_THRESHOLD
                )
                assert has_color == colored
    for filename, expected in [
        (
            "alignment_non_publication_train_images.csv",
            {
                row["record_id"]
                for row in rows
                if row["split"] == "train" and row["source"] not in PUBLICATION_SOURCES
            },
        ),
        (
            "alignment_grayscale_us_train_images.csv",
            {
                row["record_id"]
                for row in rows
                if row["split"] == "train"
                and row["source"] not in PUBLICATION_SOURCES
                and row["modality"] == "US"
                and float(qc[row["record_id"]]["colored_fraction"]) <= COLOR_FRACTION_THRESHOLD
            },
        ),
    ]:
        with (directory / filename).open(newline="") as stream:
            exported = list(csv.DictReader(stream))
        assert set(exported[0]) == set(alignment[0])
        assert {row["record_id"] for row in exported} == expected
    bytes_used = sum(
        path.stat().st_size
        for folder in [root / "data", root / "outputs"]
        for path in folder.rglob("*")
        if path.is_file()
    )
    assert bytes_used < 15_000_000_000, f"Storage limit exceeded: {bytes_used}"
    summary = {
        "passed": True,
        "verified_images": len(rows),
        "author_patient_ids": len({row["patient_id"] for row in rows}),
        "maximum_images_per_patient": max(Counter(row["patient_id"] for row in rows).values()),
        "dataset_and_qa_storage_bytes_including_archive": bytes_used,
        "checks": [
            "raw SHA256",
            "prepared SHA256",
            "processed image decoding/RGB/size",
            "patient-disjoint splits",
            "identical-pixel-disjoint splits",
            "leakage-group-disjoint splits",
            "source-URL-disjoint splits",
            "label-free train-only alignment manifest",
            "split export consistency",
            "color-QC subset and label-free alignment exports",
            "patient count",
            "image cap",
            "storage budget",
        ],
        "scope": "Checks do not verify independent patient identity, diagnosis correctness, or same-lesion cross-modality pairing.",
    }
    write_json(directory / "verification_report.json", summary)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
