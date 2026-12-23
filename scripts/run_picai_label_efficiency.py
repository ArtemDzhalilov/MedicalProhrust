"""Patient-level learning curves on the frozen PI-CAI volume caches."""

import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np
import sklearn
import torch
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
from threadpoolctl import threadpool_limits

from medicalprohrust.experiments.alignment import Alignment
from medicalprohrust.experiments.classical import LinearViews
from medicalprohrust.experiments.data import read_csv, sha256, write_json
from medicalprohrust.experiments.metrics import SUBSET_NAMES

CONFIG = Path("configs/picai_label_efficiency.json")
OUT = Path("outputs/picai_label_efficiency")


def cohort():
    meta = Path("data/picai_metadata")
    selected, labels = meta / "selected_studies.csv", meta / "marksheet.csv"
    folds = [meta / f"fold{i}_index.json" for i in range(3)]

    def key(r):
        return r["patient_id"] + "_" + r["study_id"]

    cases = {
        e["name"].split("/")[-1].removesuffix("_t2w.mha")
        for f in folds
        for e in json.loads(f.read_text())["entries"]
        if e["name"].endswith("_t2w.mha")
    }
    keys = sorted(cases & set(map(key, read_csv(selected))))
    ids = [k.split("_")[0] for k in keys]
    if len(keys) != 885 or len(set(ids)) != 885:
        raise ValueError("Invalid train cohort")
    rows = {key(r): r for r in read_csv(labels)}
    y = np.array([int(rows[k]["case_ISUP"]) >= 2 for k in keys], int)
    np.testing.assert_array_equal(y, [rows[k]["case_csPCa"] == "YES" for k in keys])
    manifest = Path("outputs/t2_six/inputs.json")
    hashes = json.loads(manifest.read_text())
    if len(hashes) != 1476 or any(
        len(set(col)) != 1476 for col in zip(*hashes.values(), strict=True)
    ):
        raise ValueError("Missing or repeated source volumes")
    files = [selected, labels, manifest, *folds]
    x = []
    for k in keys:
        paths = [
            Path("outputs") / d / "volume" / (k + ".npz") for d in ("five_hypotheses", "t2_six")
        ]
        (path,) = [p for p in paths if p.exists()]
        files.append(path)
        with np.load(path) as f:
            t = f["t"]
            if t.shape != (3, 26, 384) or f["hashes"].tolist() != hashes[k]:
                raise ValueError(k)
            x.append(t[[0, 2, 1]].mean(1, dtype=float))
    return np.stack(x), y, np.array(keys), files


def splits(y, cfg, n):
    cv = StratifiedKFold(cfg["folds"], shuffle=True, random_state=cfg["seed"])
    for fold, (train, test) in enumerate(cv.split(y, y)):
        draws = []
        for b in cfg["budgets"]:
            for r in range(n):
                seed = int(np.random.SeedSequence([cfg["seed"], fold, b, r]).generate_state(1)[0])
                local, _ = next(
                    StratifiedShuffleSplit(1, train_size=b, random_state=seed).split(
                        train, y[train]
                    )
                )
                draws.append((b, r, seed, local))
        yield fold, train, test, draws


def predict_fold(train_x, train_y, test_x, draws, cfg, seed):
    # All row indices here are local to the outer training pool.
    prep = Alignment("RAW", pca_dim=cfg["pca_dim"]).fit(train_x)
    z, q = prep._preprocess(train_x), prep._preprocess(test_x)
    diag = {}

    def aligned(name, a, t, fit, dim=None):
        model = Alignment(
            name.split("_")[0],
            seed=seed,
            standardize=dim is not None,
            pca_dim=dim,
            **cfg["alignment"],
        ).fit(a[fit])
        diag[name] = model.diagnostics
        return model.transform(a), model.transform(t)

    shared = {m: aligned(m, z, q, slice(None)) for m in ("RAW", "PW", "GPA", "GCPA")}
    for b, r, s, idx in draws:
        views = dict(shared)
        views["GPA_labels"] = aligned(
            "GPA_labels", train_x[idx], test_x, slice(None), cfg["pca_dim"]
        )
        views["GPA_sharedPCA"] = aligned("GPA_sharedPCA", z[idx], q, slice(None))
        scores = []
        for m in cfg["methods"]:
            a, t = views[m]
            head = LinearViews(c=cfg["C"]).fit(a[idx] if m in shared else a, train_y[idx])
            scores.append(head.predict(t))
        yield b, r, s, idx, np.stack(scores), diag.copy()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["pilot", "full"])
    stage = parser.parse_args().stage
    start = time.monotonic()
    torch.set_num_threads(1)
    cfg = json.loads(CONFIG.read_text())
    x, y, keys, files = cohort()
    out = OUT / stage
    out.mkdir(parents=True, exist_ok=False)
    files.extend(
        [
            CONFIG,
            Path(__file__),
            *[
                Path("medicalprohrust/experiments") / (p + ".py")
                for p in ("data", "alignment", "classical", "metrics")
            ],
        ]
    )
    write_json(
        out / "manifest.json",
        dict(
            config=cfg,
            stage=stage,
            subsets=SUBSET_NAMES,
            versions=[
                platform.platform(),
                platform.python_version(),
                np.__version__,
                sklearn.__version__,
                torch.__version__,
            ],
            sha256={str(p): sha256(p) for p in files},
        ),
    )
    np.savez(
        out / "patients.npz", case=keys, patient=np.array([k.split("_")[0] for k in keys]), y=y
    )
    with threadpool_limits(1):
        for f, tr, te, draws in splits(y, cfg, cfg[stage]):
            seed = cfg["seed"] + f + 1
            logs = []
            for b, r, s, local, p, d in predict_fold(x[tr], y[tr], x[te], draws, cfg, seed):
                np.savez(
                    out / f"{f}_{b}_{r}.npz",
                    train=tr,
                    test=te,
                    labelled=tr[local],
                    seed=s,
                    alignment_seed=seed,
                    p=p,
                )
                logs.append(dict(budget=b, repeat=r, diagnostics=d))
            write_json(out / f"fold{f}.json", logs)
            print(f, time.monotonic() - start, flush=True)
    write_json(
        out / "complete.json",
        dict(seconds=time.monotonic() - start, sha256={p.name: sha256(p) for p in out.iterdir()}),
    )


if __name__ == "__main__":
    main()
