"""Freeze the disjoint PI-CAI fold-4 cohort and fetch only its T2W volumes."""

import argparse
import json
import re
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from scripts.picai_remote import FOLDS, extract_member
from scripts.prepare_picai import LABELS_COMMIT, METADATA, select_studies, write_csv, write_json
from scripts.run_picai_t2_pooling import read_csv
from scripts.run_picai_t2_selection import digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--previous", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--volumes", type=Path, required=True)
    parser.add_argument("--reuse", type=Path, action="append", default=[])
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    args.volumes.mkdir(parents=True, exist_ok=True)
    index_path = METADATA / "fold4_index.json"
    index = json.loads(index_path.read_text())
    if (index["archive_size"], index["published_md5"]) != FOLDS[4]:
        raise ValueError("Fold index does not match the pinned PI-CAI release")
    entries = {}
    for entry in index["entries"]:
        match = re.fullmatch(r"(\d+_\d+)_t2w\.mha", Path(entry["name"]).name)
        if match:
            case = match[1]
            if case in entries:
                raise ValueError(f"{case}: duplicate T2W volume")
            entries[case] = entry
    marksheet = METADATA / "marksheet.csv"
    selected = select_studies(read_csv(marksheet))
    prior_path = args.previous / "cohort.csv"
    prior = read_csv(prior_path)
    prior_patients = {row["patient"] for row in prior}
    fold_rows = [
        dict(
            case=f"{row['patient_id']}_{row['study_id']}",
            patient=row["patient_id"],
            center=row["center"],
            label=int(row["case_csPCa"] == "YES"),
            split="test",
        )
        for row in selected
        if f"{row['patient_id']}_{row['study_id']}" in entries
    ]
    holdout = [row for row in fold_rows if row["patient"] not in prior_patients]
    if len(fold_rows) != 296 or len(holdout) != 196:
        raise ValueError("Unexpected fold-4 or disjoint holdout cohort size")
    manifest = args.output / "holdout_cohort.csv"
    if manifest.exists() and read_csv(manifest) != [
        {k: str(v) for k, v in row.items()} for row in holdout
    ]:
        raise ValueError("Frozen cohort differs from selected fold-4 patients")
    write_csv(manifest, holdout)
    protocol = dict(
        cohort_sha256=digest(manifest),
        original_cohort_sha256=digest(prior_path),
        marksheet_sha256=digest(marksheet),
        archive_index_sha256=digest(index_path),
        labels_revision=LABELS_COMMIT,
        test="196 patients from PI-CAI fold 4 outside the entire previous cohort",
        train="same 180 train patients; fixed train-only scalers and logistic regression C=0.01",
        input_single="five original whole-series axial levels, with each center repeated in three channels",
        input_triplets="z-1,z,z+1 around the same five axial levels, with boundary replication if necessary",
        normalization="same valid pixels of the five central slices for both inputs",
        features="same frozen T2W ProViCNet; image-level mean followed by mean across five levels",
        primary="triplet AUROC minus single-slice AUROC; any positive finding requires paired 95% CI above zero",
        bootstrap="10000 paired patient draws stratified by center and diagnostic label; seed 20261212",
        masks_used=False,
        outer_test_scope="fold 4 was used in older repository experiments; holdout is disjoint from the recent pilot, not external",
    )
    path = args.output / "protocol.json"
    if path.exists() and json.loads(path.read_text()) != protocol:
        raise ValueError("Existing experiment protocol differs")
    write_json(path, protocol)
    print(f"Locked protocol for {len(holdout)} patients", flush=True)

    def download(row):
        case = row["case"]
        entry = entries[case]
        dest = args.volumes / f"{case}_t2w.mha"
        for candidate in (dest, *(root / dest.name for root in args.reuse)):
            if candidate.is_file() and candidate.stat().st_size == entry["size"]:
                if zlib.crc32(candidate.read_bytes()) == entry["crc32"]:
                    if candidate != dest:
                        dest.symlink_to(candidate.resolve())
                    return
            if candidate == dest and dest.exists():
                raise ValueError(f"{case}: existing volume failed CRC32")
        temporary = dest.with_suffix(".partial")
        extract_member(index, entry, temporary)
        temporary.replace(dest)

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for i, _ in enumerate(pool.map(download, holdout), 1):
            if i % 20 == 0 or i == len(holdout):
                print(f"Verified T2W source for {i}/{len(holdout)} patients", flush=True)


if __name__ == "__main__":
    main()
