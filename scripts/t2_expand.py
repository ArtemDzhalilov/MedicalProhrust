"""Extend independent per-series ProViCNet cache to first exams, PI-CAI only."""

import csv
import hashlib
import json
import zlib
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from scripts.five_volume import (
    FOLDS,
    META,
    SERIES,
    ProViCNetEncoder,
    candidates,
    extract_members,
    load_head,
    paths,
    sitk,
    torch,
)
from scripts.five_volume import OUT as CACHE

OUT = Path("outputs/t2_six")


def selection():
    with (META / "selected_studies.csv").open() as f:
        keys = [r["patient_id"] + "_" + r["study_id"] for r in csv.DictReader(f)]
    assert len(set(k.split("_")[0] for k in keys)) == len(keys) == 1476
    return keys


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    target = OUT / "volume"
    target.mkdir(exist_ok=True)
    todo = [
        k
        for k in selection()
        if not any((d / (k + ".npz")).exists() for d in (CACHE / "volume", target))
    ]
    print("remaining", len(todo), flush=True)
    if not todo:
        return
    index = {}
    for i in range(5):
        d = json.loads((META / f"fold{i}_index.json").read_text())
        assert (d["archive_size"], d["published_md5"]) == FOLDS[i]
        for e in d["entries"]:
            index[Path(e["name"]).name] = d, e
    torch.set_num_threads(3)
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(1)
    models = [ProViCNetEncoder(s, device="cpu").eval() for s in SERIES]
    for m in models:
        m.image_size = 224
    heads = [load_head(m) for m in models]

    def get(k):
        loc = Path(tmp) / k
        loc.mkdir()
        src = {
            "t2w": Path("/tmp/picai-audit-volumes") / (k + "_t2w.mha"),
            "adc": Path("data/processed/article_adc") / (k + ".mha"),
            "hbv": Path("/tmp/picai-center-adaptation-volumes") / (k + "_hbv.mha"),
        }
        try:
            src.update(dict(zip(SERIES[:2], paths(k), strict=True)))
        except StopIteration:
            pass
        entries = {}
        hashes = {}
        for s in SERIES:
            d, e = index[k + "_" + s + ".mha"]
            if src[s].exists():
                b = src[s].read_bytes()
                if zlib.crc32(b) == e["crc32"]:
                    hashes[s] = hashlib.sha256(b).hexdigest()
                    continue
            entries[s] = e
            src[s] = loc / (s + ".mha")
        hashes.update(extract_members(d, entries, loc))
        return src, hashes, loc

    with TemporaryDirectory(dir=OUT) as tmp, ThreadPoolExecutor(8) as pool:
        it = iter(todo)
        jobs = {pool.submit(get, k): k for k in [next(it) for _ in range(min(16, len(todo)))]}
        count = 0
        while jobs:
            for job in wait(jobs, return_when=FIRST_COMPLETED).done:
                k = jobs.pop(job)
                try:
                    src, hashes, loc = job.result()
                    views = [
                        candidates(src[s], m, h)
                        for s, m, h in zip(SERIES, models, heads, strict=True)
                    ]
                    t, xyz, scores, depth = [np.stack(v) for v in zip(*views, strict=True)]
                    temp = target / (k + ".part.npz")
                    np.savez_compressed(
                        temp,
                        t=t,
                        xyz=xyz,
                        scores=scores,
                        depth=depth,
                        hashes=[hashes[s] for s in SERIES],
                    )
                    temp.replace(target / (k + ".npz"))
                    for p in loc.glob("*.mha"):
                        p.unlink()
                    count += 1
                    if count % 40 == 0:
                        print(count, flush=True)
                except Exception as exc:
                    print(k, repr(exc), flush=True)
                more = next(it, None)
                if more:
                    jobs[pool.submit(get, more)] = more
    print("finished", count, flush=True)
    assert count == len(todo)


if __name__ == "__main__":
    main()
