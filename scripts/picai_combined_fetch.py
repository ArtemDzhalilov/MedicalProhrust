"""Fetch the preselected disjoint PI-CAI fold-3 evaluation cohort."""

import csv
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from scripts.article_volumes import cohort
from scripts.picai_remote import FOLDS, extract_members

OUT = Path("outputs/picai_combined")
VOLS = OUT / "volumes"


def members():
    index = json.loads(Path("data/picai_metadata/fold3_index.json").read_text())
    assert (index["archive_size"], index["published_md5"]) == FOLDS[3]
    used = {str(r["patient"]) for r in cohort()}
    pairs = {}
    for e in index["entries"]:
        case, series = Path(e["name"]).stem.rsplit("_", 1)
        if series in ("t2w", "adc"):
            pairs.setdefault(case, {})[series] = e
    with Path("data/picai_metadata/selected_studies.csv").open() as src:
        eligible = {
            r["patient_id"] + "_" + r["study_id"]
            for r in csv.DictReader(src)
            if r["patient_id"] not in used
        }
    return index, {k: v for k, v in sorted(pairs.items()) if k in eligible and len(v) == 2}


def main():
    VOLS.mkdir(exist_ok=True, parents=True)
    index, entries = members()
    print("Selected", len(entries), flush=True)
    marker = OUT / "fetch_finished"
    marker.unlink(missing_ok=True)
    (OUT / "cases.json").write_text(json.dumps(list(entries)))

    def get(row):
        case, items = row
        target = VOLS / case
        target.mkdir(exist_ok=True)
        if all((target / f"{case}_{s}.mha").exists() for s in items):
            return True
        try:
            extract_members(index, items, target)
            for series in items:
                (target / f"{series}.mha").replace(target / f"{case}_{series}.mha")
            return True
        except (OSError, ValueError, RuntimeError) as err:
            print(case, type(err).__name__, str(err)[:160], flush=True)
            return False

    with ThreadPoolExecutor(12) as pool:
        ok = 0
        for i, k in enumerate(pool.map(get, entries.items()), 1):
            ok += k
            if i % 20 == 0 or i == len(entries):
                print("Downloaded", ok, "of", i, flush=True)
    marker.write_text(json.dumps({"selected": len(entries), "downloaded": ok}))


if __name__ == "__main__":
    main()
