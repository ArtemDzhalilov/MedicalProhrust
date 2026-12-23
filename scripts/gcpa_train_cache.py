"""Rebuild only the original PI-CAI train cohort if the full cache is absent."""

import csv
import json
import re
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

from scripts import prepare_picai as prep

BASE = prep.ROOT / "outputs/gcpa_train_cache"


def cohort():
    with (prep.METADATA / "marksheet.csv").open() as f:
        selected = prep.select_studies(list(csv.DictReader(f)))
    entries = defaultdict(dict)
    indexes = {}
    for fold in range(3):
        data = json.loads((prep.METADATA / f"fold{fold}_index.json").read_text())
        if (
            (data["archive_size"], data["published_md5"]) != prep.FOLDS[fold]
            or data["url"]
            != f"https://zenodo.org/records/6624726/files/picai_public_images_fold{fold}.zip?download=1"
        ):
            raise ValueError("Unrecognized archive")
        indexes[fold] = data
        for e in data["entries"]:
            match = re.search(r"(\d+)_(\d+)_(t2w|hbv|adc)\.mha$", e["name"])
            if match:
                pid, sid, m = match.groups()
                entries[pid, sid][m] = (fold, e)
    rows = [r for r in selected if (r["patient_id"], r["study_id"]) in entries]
    if len({r["patient_id"] for r in rows}) != 885 or len(rows) != 885:
        raise ValueError("Train split mismatch")
    return rows, entries, indexes


def main():
    import torch

    from medicalprohrust.experiments.features import extract_cohort

    rows, entries, indexes = cohort()
    prep.OUTPUT = BASE / "images"
    for name in ("patients", "receipts"):
        (prep.OUTPUT / name).mkdir(parents=True, exist_ok=True)
    prep.sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(1)

    def prepare(row):
        return prep.process_patient(row, entries, indexes)

    with ThreadPoolExecutor(5) as pool:
        records = []
        for i, r in enumerate(pool.map(prepare, rows)):
            records.append(r)
            if i % 10 == 0:
                print("Prepared", i + 1, flush=True)
    manifest = prep.OUTPUT / "patients.csv"
    prep.write_csv(manifest, records)
    extract_cohort(
        manifest=manifest,
        output_dir=BASE / "features",
        device="mps" if torch.backends.mps.is_available() else "cpu",
        limit=885,
    )


if __name__ == "__main__":
    main()
