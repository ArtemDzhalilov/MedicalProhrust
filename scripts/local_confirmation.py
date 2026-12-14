"""Lock a supplementary PI-CAI cohort and build matched triplets from the pinned ZIPs."""

import csv
import hashlib
import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from scripts.picai_remote import FOLDS, extract_members

OUT = Path("outputs/local_extensions")
META = Path("data/picai_metadata")
LOCK = OUT / "lock.json"


def lock(augment=False):
    used = set()
    for f in Path("outputs").rglob("*"):
        if augment and "picai_slice_coverage" in f.parts:
            continue
        if not f.is_file() or OUT in f.parents:
            continue
        used.update(re.findall(r"(?<!\d)(1\d{4})_1\d{6}", str(f)))
        if f.suffix in (".csv", ".json", ".md") and f.stat().st_size < 20000000:
            used.update(
                re.findall(r'(?<!\d)(1\d{4})(?=_1\d{6}|[" ,\n])', f.read_text(errors="ignore"))
            )
    with open(META / "marksheet.csv") as f:
        centers = {r["patient_id"]: r["center"] for r in csv.DictReader(f)}
    with open(META / "selected_studies.csv") as f:
        eligible = {
            r["patient_id"] + "_" + r["study_id"]: centers[r["patient_id"]]
            for r in csv.DictReader(f)
            if r["patient_id"] not in used
        }
    chosen = {}
    if augment:
        chosen = json.loads(LOCK.read_text())
        with open(META / "marksheet.csv") as f:
            positives = {
                r["patient_id"] + "_" + r["study_id"]
                for r in csv.DictReader(f)
                if int(r["case_ISUP"]) >= 2
            }
        assert not positives.intersection(chosen)
        assert set(chosen) <= set(eligible)
        eligible = {k: c for k, c in eligible.items() if k in positives}
    for site in ("PCNN", "RUMC", "ZGT"):
        cases = sorted(
            (k for k in eligible if eligible[k] == site),
            key=lambda k: hashlib.sha256(("141226" + k).encode()).digest(),
        )
        print(site, len(cases))
        chosen.update(dict.fromkeys(cases[: 17 if augment else 40], site))
    assert len(set(k.split("_")[0] for k in chosen)) == len(chosen)
    if augment:
        assert len(chosen) == 169
    with ((OUT / "augmented_lock.json") if augment else LOCK).open("x") as f:
        json.dump(chosen, f, indent=2)


def build(augment=False):
    import SimpleITK as sitk
    import torch
    from scipy.spatial import cKDTree

    from scripts.picai_lesion_gpa_extract import ProViCNetEncoder, extract, load_head

    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(1)
    torch.set_num_threads(3)
    target = OUT / "extra"
    target.mkdir(exist_ok=True)
    source = OUT / "augmented_lock.json" if augment else LOCK
    cases = [k for k in json.loads(source.read_text()) if not (target / (k + ".npz")).exists()]
    if not cases:
        return
    index = {}
    for i in range(5):
        d = json.loads((META / f"fold{i}_index.json").read_text())
        assert (d["archive_size"], d["published_md5"]) == FOLDS[i]
        for m in d["entries"]:
            index[Path(m["name"]).name] = d, m
    series = ("t2w", "adc", "hbv")
    models = [ProViCNetEncoder(s, device="cpu").eval() for s in series]
    heads = [load_head(m) for m in models]
    with TemporaryDirectory(dir=OUT) as tmp, ThreadPoolExecutor(4) as pool:

        def get(k):
            path = Path(tmp) / k
            path.mkdir()
            entries = {s: index[f"{k}_{s}.mha"] for s in series}
            d = entries["adc"][0]
            assert all(v[0] is d for v in entries.values())
            import zlib

            local = Path("/tmp/picai-audit-volumes") / (k + "_t2w.mha")
            if local.exists():
                content = local.read_bytes()
                if zlib.crc32(content) == entries["t2w"][1]["crc32"]:
                    (path / "t2w.mha").write_bytes(content)
                    del entries["t2w"]
                    result = extract_members(d, {s: v[1] for s, v in entries.items()}, path)
                    result["t2w"] = hashlib.sha256(content).hexdigest()
                    return result
            return extract_members(d, {s: v[1] for s, v in entries.items()}, path)

        for start in range(0, len(cases), 12):
            batch = cases[start : start + 12]
            for k, hashes in zip(batch, pool.map(get, batch), strict=True):
                files = [Path(tmp) / k / (s + ".mha") for s in series]
                views = [extract(p, m, h) for p, m, h in zip(files, models, heads, strict=True)]
                pairs = []
                for i in (0, 1):
                    a = np.argsort(-views[i][2], kind="stable")[:26]
                    _, b = cKDTree(views[1 - i][1]).query(views[i][1][a])
                    pairs.extend(zip(a, b) if i == 0 else zip(b, a))
                t, a = np.array(pairs).T
                dist, h = cKDTree(views[2][1]).query(views[1][1][a])
                features = np.stack(
                    [v[0][j] for v, j in zip(views, (t, a, h), strict=True)], axis=1
                )
                assert features.shape == (52, 3, 384) and np.isfinite(features).all()
                temp = target / (k + ".part.npz")
                np.savez_compressed(
                    temp,
                    features=features,
                    hashes=[hashes[s] for s in series],
                    dist=dist,
                    ta=np.linalg.norm(views[0][1][t] - views[1][1][a], axis=1),
                )
                temp.replace(target / (k + ".npz"))
                for p in files:
                    p.unlink()
            print(start + len(batch), flush=True)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True, parents=True)
    if sys.argv[1] == "lock":
        lock()
    elif sys.argv[1] == "build":
        build()

    elif sys.argv[1] == "augment":
        lock(True)
    elif sys.argv[1] == "build-more":
        build(True)
