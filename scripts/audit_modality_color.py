"""Flag suspicious image-type labels and export a conservative grayscale-US source subset."""

import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image

from scripts.prepare_buscot import PUBLICATION_SOURCES, summarize, write_csv, write_json

COLOR_FRACTION_THRESHOLD = 0.0002


def colored_fraction(image):
    rgb = np.asarray(image.convert("RGB"), dtype=np.int16)
    maximum = rgb.max(axis=2)
    spread = maximum - rgb.min(axis=2)
    return float(((spread > 24) & (maximum >= 50)).mean())


def main():
    root = Path.cwd()
    directory = root / "data/processed/buscot"
    with (directory / "cohort.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    audit, source, target = [], [], []
    for row in rows:
        row["label"] = int(row["label"])
        with Image.open(root / row["image_path"]) as image:
            fraction = colored_fraction(image)
        has_color = fraction > COLOR_FRACTION_THRESHOLD
        flag = ""
        if row["modality"] == "US" and has_color:
            flag = "US_has_color_requires_review"
        elif row["modality"] == "Doppler" and not has_color:
            flag = "Doppler_has_no_detectable_color_requires_review"
        audit.append(
            {
                "record_id": row["record_id"],
                "patient_id": row["patient_id"],
                "split": row["split"],
                "source": row["source"],
                "metadata_modality": row["modality"],
                "colored_fraction": fraction,
                "flag": flag,
            }
        )
        if row["source"] not in PUBLICATION_SOURCES:
            if row["modality"] == "US" and not has_color:
                source.append(row)
            if row["modality"] == "Doppler" and has_color:
                target.append(row)
    write_csv(directory / "image_type_qc.csv", audit)
    fields = ["record_id", "patient_id", "group_id", "modality", "image_path"]
    write_csv(
        directory / "alignment_non_publication_train_images.csv",
        [
            row
            for row in rows
            if row["split"] == "train" and row["source"] not in PUBLICATION_SOURCES
        ],
        fields,
    )
    write_csv(
        directory / "alignment_grayscale_us_train_images.csv",
        [row for row in source if row["split"] == "train"],
        fields,
    )
    for split in ["train", "val", "test"]:
        for prefix, cohort in [("us_source_grayscale", source), ("doppler_target_color", target)]:
            write_csv(
                directory / f"{prefix}_{split}.csv",
                [row for row in cohort if row["split"] == split],
                list(rows[0]),
            )
    report = {
        "threshold": COLOR_FRACTION_THRESHOLD,
        "criterion": "fraction of 512x512 pixels with RGB channel spread >24 and max channel >=50",
        "flagged_US_images": sum(row["flag"] == "US_has_color_requires_review" for row in audit),
        "flagged_Doppler_images": sum(row["flag"].startswith("Doppler_") for row in audit),
        "source_grayscale_US_non_publication": summarize(source),
        "target_color_Doppler_non_publication": summarize(target),
        "source_splits": {
            split: summarize([row for row in source if row["split"] == split])
            for split in ["train", "val", "test"]
        },
        "target_splits": {
            split: summarize([row for row in target if row["split"] == split])
            for split in ["train", "val", "test"]
        },
        "scope": "Conservative color heuristic, not clinical modality adjudication. Colored calipers/UI may exclude valid US; grayscale power/spectral Doppler may be excluded. No modality is automatically relabeled.",
    }
    write_json(directory / "image_type_qc_report.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
