"""Cache only ADC volumes needed by the article. The project data directory is ignored."""

import csv
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from scripts.picai_remote import FOLDS, extract_member

BASE = Path("outputs/picai_article_evidence")
CACHE = Path("data/processed/article_adc")


def cohort():
    with (BASE / "patient_index.csv").open() as f:
        return (
            list(csv.DictReader(f))
            + json.loads(Path("outputs/picai_center_adaptation/protocol.json").read_text())[
                "development"
            ]
        )


def main():
    CACHE.mkdir(exist_ok=True, parents=True)
    members = {}
    for i in range(5):
        d = json.loads(Path(f"data/picai_metadata/fold{i}_index.json").read_text())
        assert (d["archive_size"], d["published_md5"]) == FOLDS[i]
        for m in d["entries"]:
            if m["name"].endswith("_adc.mha"):
                members[Path(m["name"]).stem[:-4]] = (d, m)

    def get(row):
        case = row["case"]
        p = CACHE / (case + ".mha")
        if not p.exists():
            tmp = p.with_suffix(".part")
            extract_member(*members[case], tmp)
            tmp.replace(p)

    with ThreadPoolExecutor(4) as pool:
        for i, _ in enumerate(pool.map(get, sorted(cohort(), key=lambda r: r["split"] != "test"))):
            if i % 25 == 0:
                print(i + 1, flush=True)


if __name__ == "__main__":
    main()
