"""Export manually confirmed same-lesion pairs, preserving the prepared data split."""

import argparse
import csv
from pathlib import Path

from scripts.prepare_buscot import write_csv


def validate_pairs(cohort, reviews):
    by_id = {row["record_id"]: row for row in cohort}
    pairs = []
    seen = set()
    for review in reviews:
        if review["status"] != "confirmed_same_lesion":
            continue
        if not review["evidence"].strip():
            raise ValueError("Confirmed pairs require recorded review evidence")
        left = by_id[review["source_id"]]
        right = by_id[review["target_id"]]
        if left["patient_id"] != right["patient_id"]:
            raise ValueError("Pair connects different author patient IDs")
        if left["split"] != right["split"] or left["group_id"] != right["group_id"]:
            raise ValueError("Pair crosses split or leakage-group boundaries")
        if left["modality"] != "US" or right["modality"] not in {"Doppler", "Elastography"}:
            raise ValueError("Expected US -> Doppler/Elastography")
        if left["pixel_sha256"] == right["pixel_sha256"]:
            raise ValueError("Identical pixels do not constitute a cross-modality pair")
        if str(left["label"]) != str(right["label"]):
            raise ValueError("Same-lesion pair has conflicting diagnostic labels")
        key = (left["record_id"], right["record_id"])
        if key in seen:
            continue
        seen.add(key)
        pairs.append(
            {
                "source_id": left["record_id"],
                "target_id": right["record_id"],
                "patient_id": left["patient_id"],
                "group_id": left["group_id"],
                "source_image_path": left["image_path"],
                "target_image_path": right["image_path"],
                "source_modality": left["modality"],
                "target_modality": right["modality"],
                "split": left["split"],
                "review_evidence": review["evidence"],
            }
        )
    return pairs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=Path("data/processed/buscot"))
    args = parser.parse_args()
    with (args.directory / "cohort.csv").open(newline="") as stream:
        cohort = list(csv.DictReader(stream))
    with (args.directory / "reviewed_lesion_pairs.csv").open(newline="") as stream:
        reviews = list(csv.DictReader(stream))
    pairs = validate_pairs(cohort, reviews)
    fields = [
        "source_id",
        "target_id",
        "patient_id",
        "group_id",
        "source_image_path",
        "target_image_path",
        "source_modality",
        "target_modality",
        "split",
        "review_evidence",
    ]
    for split in ["train", "val", "test"]:
        selected = [row for row in pairs if row["split"] == split]
        write_csv(args.directory / f"verified_{split}_pairs.csv", selected, fields)
        print(f"{split}: {len(selected)} confirmed same-lesion pairs")
    if not pairs:
        print("No confirmed pairs; cross-modality alignment remains gated on review.")


if __name__ == "__main__":
    main()
