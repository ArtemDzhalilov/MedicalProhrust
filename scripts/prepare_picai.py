"""Build 15 label-independent MRI slices per PI-CAI patient via selective ZIP ranges."""

import argparse
import csv
import hashlib
import json
import re
import tempfile
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import SimpleITK as sitk
from PIL import Image, ImageDraw

from scripts.picai_remote import FOLDS, archive_index, extract_members

ROOT = Path(__file__).resolve().parents[1]
METADATA = ROOT / "data/picai_metadata"
OUTPUT = ROOT / "data/processed/picai"
MODALITIES = ("t2w", "hbv", "adc")
LABELS_COMMIT = "ce4a4723d7c46d882a6cbaacb40ed6c4be86282f"
LEVEL_QUANTILES = (0.10, 0.30, 0.50, 0.70, 0.90)
SIZE = 256


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def write_csv(path, rows, fields=None):
    fields = list(rows[0]) if rows else fields
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def select_studies(rows):
    """Choose one earliest exam per patient; diagnostic fields do not influence selection."""
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["patient_id"]].append(row)
    return [
        min(grouped[patient], key=lambda r: (r["mri_date"], r["study_id"]))
        for patient in sorted(grouped)
    ]


def choose_levels(valid, informative=None):
    # Pure geometric FOV support, not prostate/tumor segmentation.
    eligible_mask = valid.all(axis=0).mean(axis=(1, 2)) >= 0.25
    if informative is not None:
        eligible_mask &= informative
    eligible = np.flatnonzero(eligible_mask)
    if len(eligible) < 5:
        raise ValueError(f"Fewer than 5 common anatomical planes ({len(eligible)})")
    positions = np.rint(np.asarray(LEVEL_QUANTILES) * (len(eligible) - 1)).astype(int)
    levels = eligible[positions]
    if len(set(levels.tolist())) != 5:
        raise ValueError("Repeated slice levels")
    return levels


def reference_grid(image):
    if image.GetDimension() != 3:
        raise ValueError("Expected a scalar 3D image")
    size = image.GetSize()
    spacing = image.GetSpacing()
    direction = np.asarray(image.GetDirection()).reshape(3, 3)
    # The release identifies this as axial T2W. Oblique acquisitions can have a
    # small superior/inferior direction cosine and remain perfectly valid.
    if not np.allclose(direction.T @ direction, np.eye(3), atol=1e-3):
        raise ValueError("Non-orthonormal source orientation")
    new_spacing = (spacing[0] * size[0] / SIZE, spacing[1] * size[1] / SIZE, spacing[2])
    new_origin = np.asarray(image.GetOrigin()) + direction @ (
        (np.asarray(new_spacing) - np.asarray(spacing)) / 2
    )
    reference = sitk.Image([SIZE, SIZE, size[2]], sitk.sitkFloat32)
    reference.SetSpacing(new_spacing)
    reference.SetDirection(image.GetDirection())
    reference.SetOrigin(new_origin.tolist())
    return reference


def resample_study(images):
    reference = reference_grid(images["t2w"])
    values, supports = [], []
    geometry = {}
    for modality in MODALITIES:
        image = images[modality]
        if image.GetNumberOfComponentsPerPixel() != 1:
            raise ValueError("Expected scalar MRI values")
        original = sitk.GetArrayViewFromImage(image)
        if not np.isfinite(original).all() or float(np.ptp(original)) <= 0:
            raise ValueError("Invalid or constant source image")
        geometry[modality] = dict(
            size=image.GetSize(),
            spacing=image.GetSpacing(),
            origin=image.GetOrigin(),
            direction=image.GetDirection(),
        )
        aligned = sitk.Resample(
            image, reference, sitk.Transform(), sitk.sitkLinear, 0.0, sitk.sitkFloat32
        )
        support = sitk.Image(image.GetSize(), sitk.sitkUInt8) + 1
        support.CopyInformation(image)
        support = sitk.Resample(
            support, reference, sitk.Transform(), sitk.sitkNearestNeighbor, 0, sitk.sitkUInt8
        )
        values.append(sitk.GetArrayFromImage(aligned))
        supports.append(sitk.GetArrayFromImage(support))
    support = np.asarray(supports, dtype=bool)
    levels = choose_levels(support)
    values = np.asarray(values, dtype=np.float32)
    maximum = np.where(support, values, -np.inf).max(axis=(2, 3))
    minimum = np.where(support, values, np.inf).min(axis=(2, 3))
    informative = (maximum > minimum).all(axis=0)
    fallback = not informative[levels].all()
    if fallback:
        # A completely constant acquisition plane is unusable, regardless of
        # diagnosis. Retain five distinct nonconstant levels, without masks.
        levels = choose_levels(support, informative)
    result = values[:, levels]
    valid = support[:, levels].astype(np.uint8)
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite resampled image")
    for m in range(3):
        for j in range(5):
            pixels = result[m, j][valid[m, j].astype(bool)]
            if not len(pixels) or float(np.ptp(pixels)) <= 0:
                raise ValueError("Empty or constant retained plane")
    grid = dict(
        size=reference.GetSize(),
        spacing=reference.GetSpacing(),
        origin=reference.GetOrigin(),
        direction=reference.GetDirection(),
        t2_z_indices=levels.tolist(),
        constant_plane_fallback=bool(fallback),
        constant_source_plane_indices=np.flatnonzero(~informative).tolist(),
        plane_centers_lps=[
            reference.TransformIndexToPhysicalPoint((SIZE // 2, SIZE // 2, int(z))) for z in levels
        ],
    )
    return result, valid, geometry, grid


def pixel_digest(images, valid):
    return hashlib.sha256(images.tobytes() + valid.tobytes()).hexdigest()


def summarize(rows):
    return dict(
        patients=len(rows),
        examinations=len(rows),
        images=15 * len(rows),
        labels=dict(Counter(row["label"] for row in rows)),
        centers=dict(Counter(row["center"] for row in rows)),
    )


def generate_preview(row, images, valid):
    canvas = Image.new("RGB", (5 * 192, 3 * 214 + 28), "white")
    draw = ImageDraw.Draw(canvas)
    draw.text(
        (6, 4), f"PI-CAI {row['patient_id']} | geometric levels; not lesion-selected", fill="black"
    )
    for m, modality in enumerate(MODALITIES):
        for j in range(5):
            array = images[m, j]
            pixels = array[valid[m, j].astype(bool)]
            lo, hi = np.percentile(pixels, (1, 99))
            gray = (np.clip((array - lo) / max(hi - lo, 1e-8), 0, 1) * 255).astype(np.uint8)
            tile = Image.fromarray(gray).resize((192, 192))
            canvas.paste(tile, (192 * j, 28 + 214 * m))
            draw.text((192 * j + 4, 28 + 214 * m + 194), f"{modality} level {j + 1}", fill="black")
    folder = ROOT / "outputs/picai_qa"
    folder.mkdir(parents=True, exist_ok=True)
    canvas.save(folder / f"{row['patient_id']}.jpg", quality=90)


def process_patient(row, entries, indexes, preview=False):
    patient, study = row["patient_id"], row["study_id"]
    destination = OUTPUT / "patients" / f"{patient}_{study}.npz"
    receipt_path = OUTPUT / "receipts" / f"{patient}_{study}.json"
    if receipt_path.exists() and destination.exists():
        receipt = json.loads(receipt_path.read_text())
        if hashlib.sha256(destination.read_bytes()).hexdigest() != receipt["npz_sha256"]:
            raise ValueError("Existing output checksum mismatch")
        return receipt["manifest"]
    sources = entries[(patient, study)]
    if set(sources) != set(MODALITIES):
        raise ValueError("Missing or duplicate required sequence")
    folds = {fold for fold, _ in sources.values()}
    if len(folds) != 1:
        raise ValueError("Sequences of one study occur in different release folds")
    fold = folds.pop()
    images = {}
    with tempfile.TemporaryDirectory(prefix="patient-", dir=METADATA / "temporary") as temporary:
        original_hashes = extract_members(
            indexes[fold], {m: sources[m][1] for m in MODALITIES}, Path(temporary)
        )
        for modality in MODALITIES:
            path = Path(temporary) / f"{modality}.mha"
            images[modality] = sitk.ReadImage(str(path))
        arrays, valid, geometry, grid = resample_study(images)
        temporary_npz = destination.with_suffix(".tmp.npz")
        np.savez_compressed(temporary_npz, images=arrays, valid=valid)
        with np.load(temporary_npz, allow_pickle=False) as check:
            if not np.array_equal(check["images"], arrays) or not np.array_equal(
                check["valid"], valid
            ):
                raise ValueError("Saved arrays differ from prepared arrays")
        temporary_npz.replace(destination)
    record = dict(
        patient_id=patient,
        study_id=study,
        label=int(row["case_csPCa"] == "YES"),
        center=row["center"],
        source_fold=fold,
        split="train" if fold < 3 else "val" if fold == 3 else "test",
        npz_path=str(destination.relative_to(ROOT)),
        images=15,
        pixel_sha256=pixel_digest(arrays, valid),
    )
    receipt = dict(
        manifest=record,
        npz_sha256=hashlib.sha256(destination.read_bytes()).hexdigest(),
        source_member_sha256=original_hashes,
        source_zip_members={m: sources[m][1] for m in MODALITIES},
        original_geometry=geometry,
        output_grid=grid,
        valid_fraction=valid.mean(axis=(2, 3)).tolist(),
        policy_version=1,
        modalities=list(MODALITIES),
    )
    write_json(receipt_path, receipt)
    if preview:
        generate_preview(record, arrays, valid)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument(
        "--limit", type=int, default=None, help="Pilot only; not a complete dataset"
    )
    args = parser.parse_args()
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(1)
    for folder in [METADATA, METADATA / "temporary", OUTPUT / "patients", OUTPUT / "receipts"]:
        folder.mkdir(parents=True, exist_ok=True)
    source = f"https://raw.githubusercontent.com/DIAGNijmegen/picai_labels/{LABELS_COMMIT}/clinical_information/marksheet.csv"
    marksheet = METADATA / "marksheet.csv"
    if not marksheet.exists():
        with urllib.request.urlopen(source, timeout=60) as response:
            marksheet.write_bytes(response.read())
    with marksheet.open(newline="") as stream:
        clinical = list(csv.DictReader(stream))
    if len(clinical) != 1500:
        raise ValueError("Unexpected pinned clinical cohort size")
    selected = select_studies(clinical)
    selection_fields = ["patient_id", "study_id", "mri_date"]
    write_csv(
        METADATA / "selected_studies.csv",
        [{key: row[key] for key in selection_fields} for row in selected],
    )
    indexes, entries = {}, defaultdict(dict)
    for fold in FOLDS:
        path = METADATA / f"fold{fold}_index.json"
        if path.exists():
            index = json.loads(path.read_text())
            if index["archive_size"] != FOLDS[fold][0] or index["published_md5"] != FOLDS[fold][1]:
                raise ValueError("Cached archive index is not the pinned release")
        else:
            index = archive_index(fold)
            write_json(path, index)
        indexes[fold] = index
        for entry in index["entries"]:
            match = re.search(r"(\d+)_(\d+)_(t2w|hbv|adc)\.mha$", entry["name"])
            if match:
                patient, study, modality = match.groups()
                if modality in entries[(patient, study)]:
                    raise ValueError("Duplicate source sequence")
                entries[(patient, study)][modality] = (fold, entry)
        print(f"Indexed fold {fold}: {len(index['entries'])} files", flush=True)
    requested = selected[: args.limit] if args.limit else selected
    for row in requested:
        if (
            row["case_csPCa"] not in {"YES", "NO"}
            or (row["patient_id"], row["study_id"]) not in entries
        ):
            raise ValueError("Missing source image or unrecognized case diagnosis")
    completed, failures = [], []
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {
            executor.submit(process_patient, row, entries, indexes, i < 20): row
            for i, row in enumerate(requested)
        }
        for future in as_completed(futures):
            row = futures[future]
            try:
                completed.append(future.result())
                if len(completed) % 10 == 0 or len(requested) < 10:
                    print(
                        f"Prepared {len(completed)}/{len(requested)} patients; failures {len(failures)}",
                        flush=True,
                    )
            except Exception as error:
                failures.append(
                    dict(
                        patient_id=row["patient_id"],
                        study_id=row["study_id"],
                        error=f"{type(error).__name__}: {error}",
                    )
                )
                write_json(OUTPUT / "failures.json", failures)
                print(f"FAILED {row['patient_id']}: {error}", flush=True)
    completed.sort(key=lambda row: row["patient_id"])
    if completed:
        write_csv(OUTPUT / "patients.csv", completed)
        for split in ["train", "val", "test"]:
            write_csv(
                OUTPUT / f"{split}.csv",
                [r for r in completed if r["split"] == split],
                list(completed[0]),
            )
        pairs = [
            dict(
                patient_id=r["patient_id"],
                study_id=r["study_id"],
                npz_path=r["npz_path"],
                modalities="t2w,hbv,adc",
            )
            for r in completed
            if r["split"] == "train"
        ]
        write_csv(
            OUTPUT / "alignment_train.csv",
            pairs,
            ["patient_id", "study_id", "npz_path", "modalities"],
        )
    report = dict(
        dataset="PI-CAI compact 2D v1",
        source_record="6624726",
        labels_commit=LABELS_COMMIT,
        marksheet_sha256=hashlib.sha256(marksheet.read_bytes()).hexdigest(),
        source_studies=len(clinical),
        selected_patients=len(selected),
        requested_patients=len(requested),
        full_run=args.limit is None,
        workers=args.workers,
        simpleitk_version=sitk.Version_VersionString(),
        numpy_version=np.__version__,
        completed=summarize(completed),
        failures=failures,
        splits={
            s: summarize([r for r in completed if r["split"] == s])
            for s in ["train", "val", "test"]
        },
        shape=[3, 5, SIZE, SIZE],
        dtype="float32",
        modalities=list(MODALITIES),
        level_quantiles=LEVEL_QUANTILES,
        sequence_selection="one earliest examination per patient; no diagnosis-based selection",
        spatial_selection="5 quantiles of common physical FOV planes with >=25% valid area; completely constant selected planes trigger a retry on nonconstant planes; no lesion masks",
        registration="physical-coordinate resampling only; not motion/distortion correction",
        labels="case-level csPCa ISUP>=2; not per-slice tumor labels",
        source_integrity="selected ZIP members checked by CRC32 and SHA256; entire archive MD5 not computed",
        bytes_in_compact_dataset=sum(p.stat().st_size for p in OUTPUT.rglob("*") if p.is_file()),
    )
    write_json(OUTPUT / "preparation_report.json", report)
    write_json(OUTPUT / "failures.json", failures)
    print(json.dumps(report, indent=2), flush=True)
    if failures:
        raise SystemExit("Some patients failed; rerun to resume, do not mark dataset complete")


if __name__ == "__main__":
    main()
