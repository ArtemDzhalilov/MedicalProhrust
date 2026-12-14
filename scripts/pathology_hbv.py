"""Fetch pinned PI-CAI HBV volumes temporarily and extract matched local features."""

import json
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from scripts.article_analysis import base
from scripts.picai_remote import FOLDS, extract_member

OUT = Path("outputs/picai_pathology")
CACHE = OUT / "temporary"


def fetch():
    CACHE.mkdir(exist_ok=True, parents=True)
    members = {}
    for i in range(5):
        d = json.loads(Path(f"data/picai_metadata/fold{i}_index.json").read_text())
        assert (d["archive_size"], d["published_md5"]) == FOLDS[i]
        for m in d["entries"]:
            members[Path(m["name"]).name] = d, m

    def get(row):
        name = row["case"] + "_hbv.mha"
        d, m = members[name]
        p = CACHE / name
        if (OUT / "tokens" / (row["case"] + ".npz")).exists():
            return
        if not p.exists():
            tmp = p.with_suffix(".part")
            extract_member(d, m, tmp)
            tmp.replace(p)
        assert zlib.crc32(p.read_bytes()) == m["crc32"]

    with ThreadPoolExecutor(5) as pool:
        for i, _ in enumerate(pool.map(get, base()[0])):
            if i % 50 == 0:
                print(i, flush=True)


if __name__ == "__main__":
    fetch()
