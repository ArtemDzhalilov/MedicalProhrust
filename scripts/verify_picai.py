"""Independently verify compact PI-CAI arrays, provenance, labels, splits and storage."""

import csv
import hashlib
import json
from collections import Counter, defaultdict

import numpy as np

from scripts.prepare_picai import (
    LABELS_COMMIT,
    METADATA,
    MODALITIES,
    OUTPUT,
    ROOT,
    pixel_digest,
    select_studies,
    summarize,
    write_csv,
    write_json,
)


def read_csv(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def main():
    report = json.loads((OUTPUT / "preparation_report.json").read_text())
    assert report["full_run"] and not report["failures"], "Preparation incomplete"
    assert report["labels_commit"] == LABELS_COMMIT
    assert (
        hashlib.sha256((METADATA / "marksheet.csv").read_bytes()).hexdigest()
        == report["marksheet_sha256"]
    )
    expected = {r["patient_id"]: r for r in select_studies(read_csv(METADATA / "marksheet.csv"))}
    rows = read_csv(OUTPUT / "patients.csv")
    assert len(rows) == len(expected) == 1476
    assert len({r["patient_id"] for r in rows}) == len(rows)
    duplicate_splits = defaultdict(set)
    per_sequence_splits = defaultdict(set)
    source_sequence_splits = defaultdict(set)
    geometry_qc = []
    constant_plane_fallback_patients = 0
    modality_stats = {
        m: {"min": float("inf"), "max": -float("inf"), "minimum_valid_fraction": 1.0}
        for m in MODALITIES
    }
    for index, row in enumerate(rows, 1):
        source = expected[row["patient_id"]]
        assert row["study_id"] == source["study_id"]
        assert int(row["label"]) == int(source["case_csPCa"] == "YES")
        assert row["center"] == source["center"]
        assert int(row["images"]) == 15
        fold = int(row["source_fold"])
        assert row["split"] == ("train" if fold < 3 else "val" if fold == 3 else "test")
        path = ROOT / row["npz_path"]
        receipt = json.loads(
            (OUTPUT / "receipts" / f"{row['patient_id']}_{row['study_id']}.json").read_text()
        )
        assert hashlib.sha256(path.read_bytes()).hexdigest() == receipt["npz_sha256"]
        assert receipt["policy_version"] == 1 and receipt["modalities"] == list(MODALITIES)
        constant_plane_fallback_patients += bool(
            receipt["output_grid"].get("constant_plane_fallback", False)
        )
        assert set(receipt["source_member_sha256"]) == set(MODALITIES)
        assert len(set(receipt["output_grid"]["t2_z_indices"])) == 5
        assert all(len(digest) == 64 for digest in receipt["source_member_sha256"].values())
        for modality, digest in receipt["source_member_sha256"].items():
            source_sequence_splits[(modality, digest)].add(row["split"])
        with np.load(path, allow_pickle=False) as archive:
            assert set(archive.files) == {"images", "valid"}
            images, valid = archive["images"], archive["valid"]
        assert images.shape == valid.shape == (3, 5, 256, 256)
        assert images.dtype == np.float32 and valid.dtype == np.uint8
        assert np.isfinite(images).all() and np.isin(valid, [0, 1]).all()
        assert (valid.astype(bool).all(axis=0).mean(axis=(1, 2)) >= 0.25).all()
        common_fraction = valid.astype(bool).all(axis=0).mean(axis=(1, 2))
        geometry_qc.append(
            dict(
                patient_id=row["patient_id"],
                minimum_common_fraction=float(common_fraction.min()),
                flag="review_partial_FOV" if common_fraction.min() < 0.8 else "",
            )
        )
        assert pixel_digest(images, valid) == row["pixel_sha256"]
        duplicate_splits[row["pixel_sha256"]].add(row["split"])
        for m, modality in enumerate(MODALITIES):
            data = images[m][valid[m].astype(bool)]
            assert data.size and float(np.ptp(data)) > 0
            stats = modality_stats[modality]
            stats["min"] = min(stats["min"], float(data.min()))
            stats["max"] = max(stats["max"], float(data.max()))
            stats["minimum_valid_fraction"] = min(
                stats["minimum_valid_fraction"], float(valid[m].mean(axis=(1, 2)).min())
            )
            digest = hashlib.sha256(images[m].tobytes() + valid[m].tobytes()).hexdigest()
            per_sequence_splits[(modality, digest)].add(row["split"])
        if index % 100 == 0:
            print(f"Verified {index}/{len(rows)} patients", flush=True)
    assert all(len(splits) == 1 for splits in duplicate_splits.values()), (
        "Duplicate patient bag crosses split"
    )
    assert all(len(splits) == 1 for splits in per_sequence_splits.values()), (
        "Exact sequence bag crosses split"
    )
    assert all(len(splits) == 1 for splits in source_sequence_splits.values()), (
        "Identical source volume crosses split"
    )
    for split in ["train", "val", "test"]:
        exported = read_csv(OUTPUT / f"{split}.csv")
        assert {r["patient_id"] for r in exported} == {
            r["patient_id"] for r in rows if r["split"] == split
        }
        assert {r["label"] for r in exported} == {"0", "1"}
    alignment = read_csv(OUTPUT / "alignment_train.csv")
    assert set(alignment[0]) == {"patient_id", "study_id", "npz_path", "modalities"}
    assert {r["patient_id"] for r in alignment} == {
        r["patient_id"] for r in rows if r["split"] == "train"
    }
    assert not list((METADATA / "temporary").iterdir()), "Temporary source volumes remain"
    write_csv(OUTPUT / "geometry_qc.csv", geometry_qc)
    compact_bytes = sum(p.stat().st_size for p in OUTPUT.rglob("*") if p.is_file())
    assert compact_bytes < 15_000_000_000
    result = dict(
        passed=True,
        patients=len(rows),
        examinations=len(rows),
        retained_images=15 * len(rows),
        images_per_patient=15,
        compact_bytes=compact_bytes,
        splits={
            s: summarize([{**r, "label": int(r["label"])} for r in rows if r["split"] == s])
            for s in ["train", "val", "test"]
        },
        modality_statistics=modality_stats,
        partial_FOV_patients=sum(bool(row["flag"]) for row in geometry_qc),
        constant_plane_fallback_patients=constant_plane_fallback_patients,
        exact_bag_duplicate_groups=sum(
            n > 1 for n in Counter(r["pixel_sha256"] for r in rows).values()
        ),
        checks=[
            "one earliest study per patient",
            "patient-level clinical labels",
            "NPZ SHA256 and pixel hash",
            "float32 finite 3x5x256x256 arrays",
            "coverage masks and shared physical planes",
            "patient-disjoint release folds",
            "exact patient/sequence bag duplicate split isolation",
            "label-free training alignment manifest",
            "source volumes removed",
            "storage under 15 GB",
        ],
        scope="Not clinical validation. No motion registration, distortion correction, guaranteed lesion coverage, or independent review of every image.",
    )
    write_json(OUTPUT / "verification_report.json", result)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
