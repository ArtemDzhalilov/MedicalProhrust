"""Prepare a patient-filtered BUS-CoT cohort without using diagnostic text as input."""

import argparse
import csv
import hashlib
import io
import json
import math
import random
import re
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageOps

from scripts.download_buscot import EXPECTED_MD5, EXPECTED_SIZE

MODALITIES = {"US", "Doppler", "Elastography"}
LABELS = {"Benign": 0, "Malignant": 1}
SEED = 42
PUBLICATION_SOURCES = {"Web data", "ROCO", "PMC", "PatternFigures"}


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    temporary.replace(path)


def write_csv(path, rows, fields=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    if fields is None:
        fields = list(rows[0]) if rows else []
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def select_records(metadata):
    """Count all source records before filtering; exclude entire over-limit patients."""
    patient_counts = Counter(item["patient_id"] for item in metadata.values())
    selected, excluded = {}, []
    for record_id, item in sorted(metadata.items()):
        reasons = []
        if not item.get("patient_id"):
            reasons.append("missing_patient_id")
        if patient_counts[item["patient_id"]] > 16:
            reasons.append("source_patient_has_more_than_16_images")
        if item.get("modality") not in MODALITIES:
            reasons.append("missing_or_ineligible_modality")
        if item.get("pathology_histology", {}).get("pathology") not in LABELS:
            reasons.append("missing_or_ineligible_binary_label")
        if reasons:
            excluded.append(
                {
                    "record_id": record_id,
                    "patient_id": item["patient_id"],
                    "reason": ";".join(reasons),
                }
            )
        else:
            selected[record_id] = item
    return selected, excluded


class UnionFind:
    def __init__(self, values):
        self.parent = {value: value for value in values}

    def find(self, value):
        while self.parent[value] != value:
            self.parent[value] = self.parent[self.parent[value]]
            value = self.parent[value]
        return value

    def union(self, left, right):
        left, right = self.find(left), self.find(right)
        if left != right:
            self.parent[max(left, right)] = min(left, right)


def decode_image(raw):
    with Image.open(io.BytesIO(raw)) as image:
        image.load()
        image = ImageOps.exif_transpose(image)
        if image.mode.startswith("I") or image.mode == "F":
            raise ValueError(
                "High-bit-depth image requires an explicit intensity-conversion policy"
            )
        if "A" in image.getbands() or "transparency" in image.info:
            rgba = image.convert("RGBA")
            background = Image.new("RGBA", image.size, (0, 0, 0, 255))
            image = Image.alpha_composite(background, rgba)
        return image.convert("RGB")


def image_fingerprints(image):
    width, height = image.size
    pixel_hash = hashlib.sha256(f"RGB:{width}:{height}:".encode() + image.tobytes()).hexdigest()
    tiny = np.asarray(image.convert("L").resize((9, 8), Image.Resampling.LANCZOS))
    bits = (tiny[:, 1:] > tiny[:, :-1]).ravel()
    dhash = sum(int(bit) << index for index, bit in enumerate(bits))
    return pixel_hash, dhash


def reports(item):
    return [entry for entry in item.get("us_report", {}).values() if isinstance(entry, dict)]


def quality_flags(item, image):
    flags = []
    for field, flag in [
        ("IsManualAnnotationPresent", "manual_annotation_present"),
        ("IsMeasurementMarkerPresent", "measurement_marker_present"),
    ]:
        if any(report.get(field) is True for report in reports(item)):
            flags.append(flag)
    if any(report.get("ImageQuality") == "LowQuality" for report in reports(item)):
        flags.append("author_low_quality")
    if item.get("dataset") in PUBLICATION_SOURCES:
        flags.append("publication_or_web_image_text_risk")
    if min(image.size) < 64:
        flags.append("small_image")
    thumbnail = np.asarray(image.resize((64, 64), Image.Resampling.BILINEAR))
    if any(float(value) < 1 for value in thumbnail.std(axis=(0, 1))):
        flags.append("low_variance_channel")
    return sorted(flags)


def source_url(item):
    url = item.get("source_information", {}).get("url", {})
    if isinstance(url, dict):
        url = url.get("url", "")
    if not isinstance(url, str) or not url.startswith(("http://", "https://")):
        return ""
    return url.split("#")[0].split("?")[0].rstrip("/")


def build_groups(rows):
    """Keep patients, repeated source URLs, identical pixels and near-copy candidates together."""
    union = UnionFind(row["record_id"] for row in rows)
    first = {}
    for row in rows:
        for kind, value in [
            ("patient", row["patient_id"]),
            ("pixels", row["pixel_sha256"]),
            ("source_url", row["source_url"]),
        ]:
            if not value:
                continue
            key = (kind, value)
            if key in first:
                union.union(row["record_id"], first[key])
            else:
                first[key] = row["record_id"]
    buckets = defaultdict(list)
    near_copies = []
    for row in sorted(rows, key=lambda item: item["record_id"]):
        value = int(row["dhash"], 16)
        if not 8 <= value.bit_count() <= 56:
            continue
        # <=2 bit changes necessarily leave one of three disjoint chunks identical.
        keys = [
            (0, value & ((1 << 22) - 1)),
            (1, (value >> 22) & ((1 << 22) - 1)),
            (2, value >> 44),
        ]
        previous = {item["record_id"]: item for key in keys for item in buckets[key]}
        for other in previous.values():
            if other["pixel_sha256"] == row["pixel_sha256"]:
                continue
            distance = (value ^ int(other["dhash"], 16)).bit_count()
            ratio = (row["width"] / row["height"]) / (other["width"] / other["height"])
            if distance <= 2 and 0.95 <= ratio <= 1.05:
                union.union(row["record_id"], other["record_id"])
                near_copies.append(
                    {
                        "left_id": other["record_id"],
                        "right_id": row["record_id"],
                        "hamming_distance": distance,
                        "status": "candidate_grouped_conservatively_not_verified_duplicate",
                    }
                )
        for key in keys:
            buckets[key].append(row)
    for row in rows:
        row["group_id"] = "g_" + union.find(row["record_id"])
    return near_copies


def assign_splits(rows, seed=SEED):
    """Balance label, modality and source counts subject to indivisible leakage groups."""
    sources = sorted({row["source"] for row in rows})
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["group_id"]].append(row)
    vectors = {}
    for group, members in grouped.items():
        vectors[group] = np.array(
            [
                len({row["patient_id"] for row in members}),
                len(members),
                sum(row["label"] == 0 for row in members),
                sum(row["label"] == 1 for row in members),
                *[
                    sum(row["modality"] == modality for row in members)
                    for modality in ["US", "Doppler", "Elastography"]
                ],
                *[sum(row["source"] == source for row in members) for source in sources],
            ],
            dtype=float,
        )
    names = ["train", "val", "test"]
    proportions = np.array([0.70, 0.15, 0.15])
    total = sum(vectors.values())
    targets = proportions[:, None] * total[None, :]
    current = np.zeros_like(targets)
    weights = np.array([3, 1, 2, 2, 2, 4, 2] + [0.5] * len(sources))
    generator = random.Random(seed)
    groups = sorted(grouped)
    generator.shuffle(groups)
    groups.sort(key=lambda group: -len(grouped[group]))
    assignments = {}
    for group in groups:
        vector = vectors[group]
        change = (
            ((current + vector - targets) ** 2 - (current - targets) ** 2) / (targets + 1) * weights
        ).sum(axis=1)
        index = int(change.argmin())
        current[index] += vector
        assignments[group] = names[index]
    for row in rows:
        row["split"] = assignments[row["group_id"]]
    return assignments


def summarize(rows):
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["patient_id"]].append(row)
    return {
        "images": len(rows),
        "author_patient_ids": len(grouped),
        "maximum_images_per_patient": max(map(len, grouped.values()), default=0),
        "image_labels": dict(Counter(row["diagnosis"] for row in rows)),
        "modalities": dict(Counter(row["modality"] for row in rows)),
        "sources": dict(Counter(row["source"] for row in rows)),
        "mixed_label_patients": sum(
            len({row["label"] for row in members}) > 1 for members in grouped.values()
        ),
    }


def check_invariants(rows):
    if len({row["record_id"] for row in rows}) != len(rows):
        raise AssertionError("Repeated record IDs")
    if len({row["patient_id"] for row in rows}) < 1000:
        raise AssertionError("Fewer than 1,000 author-supplied patient IDs")
    if max(Counter(row["patient_id"] for row in rows).values()) > 16:
        raise AssertionError("Patient image cap exceeded")
    for field in ["patient_id", "group_id", "pixel_sha256", "source_url"]:
        assignments = defaultdict(set)
        for row in rows:
            if row[field]:
                assignments[row[field]].add(row["split"])
        if any(len(values) != 1 for values in assignments.values()):
            raise AssertionError(f"Cross-split leakage in {field}")
    for split in ["train", "val", "test"]:
        if {row["label"] for row in rows if row["split"] == split} != {0, 1}:
            raise AssertionError(f"Both labels required in {split}")


def make_contact_sheet(rows, root, output, title):
    if not rows:
        return
    columns, cell_width, cell_height = 4, 256, 222
    canvas = Image.new(
        "RGB", (columns * cell_width, math.ceil(len(rows) / columns) * cell_height + 35), "white"
    )
    draw = ImageDraw.Draw(canvas)
    draw.text((8, 8), title, fill="black")
    for index, row in enumerate(rows):
        x, y = (index % columns) * cell_width, (index // columns) * cell_height + 35
        with Image.open(root / row["image_path"]) as image:
            preview = ImageOps.contain(image, (250, 175))
            canvas.paste(preview, (x, y))
        draw.text(
            (x + 2, y + 176),
            f"{row['record_id']} {row['modality']} {row['diagnosis']}",
            fill="black",
        )
        draw.text((x + 2, y + 192), f"{row['source']} {row['split']}", fill="black")
    output.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output)


def prepare(archive, root, size=512, workers=6):
    output = root / "data/processed/buscot"
    raw_directory = root / "data/raw/buscot"
    qa_directory = root / "outputs/buscot_qa"
    for directory in [output / "images", raw_directory / "images", qa_directory]:
        directory.mkdir(parents=True, exist_ok=True)
    if archive.stat().st_size != EXPECTED_SIZE:
        raise RuntimeError("Archive size does not match pinned release")
    marker = archive.parent / "verified.json"
    if not marker.exists() or json.loads(marker.read_text()).get("md5") != EXPECTED_MD5:
        raise RuntimeError("Run the checksum-verifying downloader first")
    with zipfile.ZipFile(archive) as container:
        metadata_member = "BUSCoT/DatasetFiles/BUS-Expert_dataset.json"
        metadata_bytes = container.read(metadata_member)
        metadata = json.loads(metadata_bytes)
        (raw_directory / "BUS-Expert_dataset.json").write_bytes(metadata_bytes)
        selected, excluded = select_records(metadata)
        names = container.namelist()
        index = defaultdict(list)
        for name in names:
            if name.endswith("@raw.png"):
                index[Path(name).name].append(name)
        jobs, failures = [], []
        for record_id, item in selected.items():
            candidates = index.get(Path(item["image_file"]["raw_image"]).name, [])
            if len(candidates) != 1:
                failures.append(
                    {
                        "record_id": record_id,
                        "patient_id": item["patient_id"],
                        "reason": "missing_or_ambiguous_raw_archive_member",
                    }
                )
            else:
                jobs.append((record_id, item, candidates[0]))

        def process(job):
            record_id, item, member = job
            try:
                # ZIP reading checks the selected member's CRC; never extract arbitrary paths.
                raw = container.read(member)
                with Image.open(io.BytesIO(raw)) as header:
                    source_mode = header.mode
                image = decode_image(raw)
                pixel_hash, dhash = image_fingerprints(image)
                raw_path = raw_directory / "images" / f"{record_id}.png"
                processed_path = output / "images" / f"{record_id}.png"
                raw_path.write_bytes(raw)
                prepared = ImageOps.pad(
                    image,
                    (size, size),
                    method=Image.Resampling.LANCZOS,
                    color=(0, 0, 0),
                    centering=(0.5, 0.5),
                )
                prepared.save(processed_path, compress_level=3)
                diagnosis = item["pathology_histology"]["pathology"]
                return {
                    "record_id": record_id,
                    "patient_id": item["patient_id"],
                    "source": item["dataset"],
                    "modality": item["modality"],
                    "label": LABELS[diagnosis],
                    "diagnosis": diagnosis,
                    "image_path": str(processed_path.relative_to(root)),
                    "raw_path": str(raw_path.relative_to(root)),
                    "archive_member": member,
                    "width": image.width,
                    "height": image.height,
                    "source_mode": source_mode,
                    "raw_sha256": hashlib.sha256(raw).hexdigest(),
                    "prepared_sha256": hashlib.sha256(processed_path.read_bytes()).hexdigest(),
                    "pixel_sha256": pixel_hash,
                    "dhash": f"{dhash:016x}",
                    "source_url": source_url(item),
                    "quality_flags": ";".join(quality_flags(item, image)),
                    "patient_identity_status": "author_grouping_not_independently_verified",
                    "lesion_pair_status": "unreviewed",
                }
            except Exception as error:
                return {
                    "record_id": record_id,
                    "patient_id": item["patient_id"],
                    "reason": f"image_processing_error:{type(error).__name__}:{error}",
                }

        rows = []
        with ThreadPoolExecutor(max_workers=workers) as executor:
            for index_number, result in enumerate(executor.map(process, jobs), 1):
                if "reason" in result:
                    failures.append(result)
                else:
                    rows.append(result)
                if index_number % 500 == 0:
                    print(f"Decoded and prepared {index_number}/{len(jobs)} images", flush=True)
    # Conflicting labels for identical pixels must not enter the primary cohort.
    hash_labels = defaultdict(set)
    for row in rows:
        hash_labels[row["pixel_sha256"]].add(row["label"])
    conflicts = {key for key, values in hash_labels.items() if len(values) > 1}
    retained = []
    for row in rows:
        if row["pixel_sha256"] in conflicts:
            failures.append(
                {
                    "record_id": row["record_id"],
                    "patient_id": row["patient_id"],
                    "reason": "identical_pixels_conflicting_labels_quarantined",
                }
            )
        else:
            retained.append(row)
    rows = retained
    for failure in failures:
        record_id = failure["record_id"]
        for parent in [raw_directory, output]:
            path = parent / "images" / f"{record_id}.png"
            if path.exists():
                destination = parent / "quarantine" / path.name
                destination.parent.mkdir(parents=True, exist_ok=True)
                path.replace(destination)
    near_copies = build_groups(rows)
    assign_splits(rows)
    check_invariants(rows)
    rows.sort(key=lambda row: row["record_id"])
    write_csv(output / "cohort.csv", rows)
    write_csv(output / "excluded.csv", excluded + failures, ["record_id", "patient_id", "reason"])
    write_csv(
        output / "near_duplicate_candidates.csv",
        near_copies,
        ["left_id", "right_id", "hamming_distance", "status"],
    )
    for split in ["train", "val", "test"]:
        partition = [row for row in rows if row["split"] == split]
        write_csv(output / f"{split}.csv", partition)
        write_csv(
            output / f"non_publication_{split}.csv",
            [row for row in partition if row["source"] not in PUBLICATION_SOURCES],
            list(rows[0]),
        )
        for modality in sorted(MODALITIES):
            write_csv(
                output / f"{modality.lower()}_{split}.csv",
                [row for row in partition if row["modality"] == modality],
                list(rows[0]),
            )
    feature_fields = ["record_id", "patient_id", "group_id", "modality", "image_path"]
    write_csv(
        output / "alignment_train_images.csv",
        [row for row in rows if row["split"] == "train"],
        feature_fields,
    )
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["patient_id"]].append(row)
    candidates = []
    patient_rows = []
    for patient_id, members in sorted(grouped.items()):
        modalities = {
            modality: [row["record_id"] for row in members if row["modality"] == modality]
            for modality in sorted(MODALITIES)
        }
        patient_rows.append(
            {
                "patient_id": patient_id,
                "group_id": members[0]["group_id"],
                "split": members[0]["split"],
                "image_count": len(members),
                "patient_label_any_malignant": max(row["label"] for row in members),
                "mixed_image_labels": len({row["label"] for row in members}) > 1,
            }
        )
        if sum(bool(value) for value in modalities.values()) >= 2:
            candidates.append(
                {
                    "patient_id": patient_id,
                    "split": members[0]["split"],
                    "group_id": members[0]["group_id"],
                    **{modality + "_ids": json.dumps(ids) for modality, ids in modalities.items()},
                    "status": "same_patient_only_requires_same_lesion_review",
                }
            )
    write_csv(output / "patients.csv", patient_rows)
    write_csv(
        output / "candidate_pair_patients.csv",
        candidates,
        ["patient_id", "split", "group_id", "Doppler_ids", "Elastography_ids", "US_ids", "status"],
    )
    reviewed = output / "reviewed_lesion_pairs.csv"
    if not reviewed.exists():
        write_csv(reviewed, [], ["source_id", "target_id", "status", "evidence"])
    for candidate in candidates:
        patient_id = candidate["patient_id"]
        slug = re.sub(r"[^A-Za-z0-9_.-]", "_", patient_id)
        make_contact_sheet(
            grouped[patient_id],
            root,
            qa_directory / "candidate_patients" / f"{slug}.jpg",
            f"UNREVIEWED same-patient candidates: {patient_id}",
        )
    pixel_counts = Counter(row["pixel_sha256"] for row in rows)
    repeated_pixels = {key for key, value in pixel_counts.items() if value > 1}
    duplicate_rows = [row for row in rows if row["pixel_sha256"] in repeated_pixels]
    write_csv(output / "exact_duplicate_images.csv", duplicate_rows, list(rows[0]))
    sample_generator = random.Random(SEED)
    for modality in sorted(MODALITIES):
        pool = [row for row in rows if row["modality"] == modality]
        sample = sample_generator.sample(pool, min(20, len(pool)))
        make_contact_sheet(
            sample,
            root,
            qa_directory / f"{modality.lower()}_samples.jpg",
            f"BUS-CoT {modality}: random diagnostic QA samples, seed {SEED}",
        )
    for source in sorted({row["source"] for row in rows}):
        pool = [row for row in rows if row["source"] == source]
        make_contact_sheet(
            sample_generator.sample(pool, min(12, len(pool))),
            root,
            qa_directory / f"source_{source.replace(' ', '_')}.jpg",
            source,
        )
    report = {
        "dataset": "BUS-CoT",
        "doi": "10.6084/m9.figshare.30838715.v1",
        "archive_size_bytes": archive.stat().st_size,
        "archive_md5": EXPECTED_MD5,
        "metadata_sha256": hashlib.sha256(metadata_bytes).hexdigest(),
        "seed": SEED,
        "image_size": [size, size],
        "color": "RGB",
        "source_image_modes": dict(Counter(row["source_mode"] for row in rows)),
        "preprocessing": "EXIF orientation, RGB, aspect-preserving Lanczos resize, black letterbox; uint8 PNG",
        "normalization": "none baked in; use the frozen encoder's documented normalization at load time",
        "input_policy": "raw image only; no captions, reports, diagnoses, BI-RADS, masks or metadata as input",
        "source_records": len(metadata),
        "eligible_metadata_records": len(selected),
        "eligible_metadata_patient_ids": len({item["patient_id"] for item in selected.values()}),
        "excluded_records": len(excluded),
        "image_failures_and_quarantine": failures,
        "conflicting_exact_pixel_hashes": len(conflicts),
        "exact_duplicate_pixel_groups": len(repeated_pixels),
        "near_duplicate_candidate_edges": len(near_copies),
        "split_groups": len({row["group_id"] for row in rows}),
        "grouping": [
            "author patient_id",
            "identical decoded RGB pixels",
            "same nonempty source URL",
            "conservative dHash <=2 and similar aspect ratio candidate groups",
        ],
        "cohort": summarize(rows),
        "non_publication_cohort": summarize(
            [row for row in rows if row["source"] not in PUBLICATION_SOURCES]
        ),
        "non_publication_splits": {
            split: summarize(
                [
                    row
                    for row in rows
                    if row["source"] not in PUBLICATION_SOURCES and row["split"] == split
                ]
            )
            for split in ["train", "val", "test"]
        },
        "splits": {
            split: summarize([row for row in rows if row["split"] == split])
            for split in ["train", "val", "test"]
        },
        "candidate_multimodal_patients": len(candidates),
        "verified_same_lesion_pairs": 0,
        "checks": {
            "patient_disjoint": True,
            "pixel_disjoint": True,
            "group_disjoint": True,
            "source_url_disjoint": True,
            "at_least_1000_author_patient_ids": True,
            "maximum_16_images": True,
            "all_retained_images_decoded": True,
        },
        "limitations": [
            "Author patient IDs are not independently verified identities; cross-source identity overlap may remain.",
            "Perceptual duplicate detection is a conservative heuristic, not a proof that no near copies remain.",
            "Burned-in diagnostic annotations and source-selection confounding require visual/clinical audit.",
            "Same-patient image sets are not verified same-lesion correspondences; no cross-modality alignment pairs approved.",
            "BUS-BRA, BUSI and other component datasets cannot serve as independent external evaluation cohorts without overlap removal.",
            "Diagnoses and modality labels are inherited from the release, not independently clinically re-adjudicated.",
            "Some source images are collages or include B-mode alongside Doppler/elastography; an image-type label does not guarantee an isolated imaging signal.",
        ],
    }
    write_json(output / "preparation_report.json", report)
    print(
        json.dumps(
            {
                "cohort": report["cohort"],
                "splits": report["splits"],
                "candidate_multimodal_patients": len(candidates),
                "exact_duplicate_groups": len(repeated_pixels),
                "near_duplicate_candidates": len(near_copies),
                "failures": len(failures),
            },
            indent=2,
        ),
        flush=True,
    )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=Path("data/downloads/BUSCoT.zip"))
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--size", type=int, default=512)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    prepare(args.archive.resolve(), args.root.resolve(), args.size, args.workers)


if __name__ == "__main__":
    main()
