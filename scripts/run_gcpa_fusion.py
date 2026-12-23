"""Nested patient CV on the original train split only."""

import argparse
import json
import platform
import time
from pathlib import Path

import joblib
import numpy as np
import sklearn
import torch
from sklearn.model_selection import StratifiedKFold

from medicalprohrust.experiments import classical as cl
from medicalprohrust.experiments.alignment import Alignment
from medicalprohrust.experiments.data import load_cohort, read_csv, sha256
from medicalprohrust.experiments.gcpa_fusion import VARIANTS, predict, train
from scripts.gcpa_train_cache import BASE, cohort

CONFIG = Path("configs/gcpa_fusion.json")
ROOT = Path("outputs/gcpa_fusion")


def dump(file, data):
    file.write_text(json.dumps(data, indent=2, allow_nan=False))


def validate(x, ids):
    if x.shape != (len(ids), 3, 384) or not np.isfinite(x).all():
        raise ValueError("Invalid features")
    if len(set(ids)) != len(ids) or any(
        len(np.unique(v, axis=0)) != len(ids) for v in x.transpose(1, 0, 2)
    ):
        raise ValueError("Duplicate patient or sequence")


def metadata():
    rows = cohort()[0]
    ids = np.array([r["patient_id"] for r in rows])
    center = np.array([r["center"] for r in rows])
    y = np.array([int(r["case_ISUP"]) >= 2 for r in rows], int)
    if not np.array_equal(y, [r["case_csPCa"] == "YES" for r in rows]):
        raise ValueError("Endpoint mismatch")
    return rows, ids, center, y


def read_train(rows):
    if Path("outputs/features/picai_features_positions.npz").exists():
        data = load_cohort()
    else:
        folder = BASE / "features"
        report = json.loads((folder / "verification_report.json").read_text())
        protocol = json.loads((folder / "protocol.json").read_text())
        from medicalprohrust.experiments.features import extraction_protocol, stable_hash

        if (
            not report["verified"]
            or report["patients"] != 885
            or protocol != extraction_protocol(protocol["device"], 5)
            or stable_hash(protocol) != report["protocol_sha256"]
        ):
            raise ValueError("Invalid protocol")
        manifest = BASE / "images/patients.csv"
        for file, key in [
            (manifest, "manifest"),
            (folder / "index.csv", "index"),
            (folder / "source_hashes.json", "source_hashes"),
        ]:
            if sha256(file) != report[key + "_sha256"]:
                raise ValueError("Metadata mismatch")
        if len(set(r["pixel_sha256"] for r in read_csv(manifest))) != 885:
            raise ValueError("Duplicate image")
        data = load_cohort(folder, require_full=False)
        if data.source_hash != report["output_sha256"][data.feature_path.name]:
            raise ValueError("Feature hash mismatch")
    idx = data.indices("train")
    for i, r in zip(idx, rows, strict=True):
        row = data.rows[i]
        if any(row[k] != r[k] for k in ("patient_id", "study_id", "center")) or int(
            row["label"]
        ) != int(int(r["case_ISUP"]) >= 2):
            raise ValueError("Train membership mismatch")
    return data.features[idx].mean(2), data.source_hash


def partitions(y, center, cfg):
    strata = np.char.add(center, y.astype(str))
    split = StratifiedKFold(cfg["outer"], shuffle=True, random_state=cfg["split_seed"])
    for k, (outer, test) in enumerate(split.split(y, strata)):
        inner = StratifiedKFold(cfg["inner"], shuffle=True, random_state=cfg["split_seed"] + k + 1)
        a, b = next(inner.split(y[outer], strata[outer]))
        fit, val = outer[a], outer[b]
        if not np.array_equal(np.sort(np.r_[fit, val, test]), np.arange(len(y))):
            raise ValueError("Overlapping partitions")
        yield fit, val, test


def neural(x, y, split, cfg, path, variants):
    fit, val, test = split
    gpa = Alignment("GPA", pca_dim=128, max_iter=cfg["gpa_iterations"]).fit(x[fit])
    joblib.dump(gpa, path / "anchors.joblib")

    def tensors(i):
        z = gpa.standardizer_.transform(x[i])
        return (
            torch.tensor(z, dtype=torch.float32),
            torch.tensor(gpa.transform(x[i])),
            torch.Tensor(y[i]),
        )

    a, b, c = map(tensors, split)
    predictions = {}
    for variant in variants:
        start = time.monotonic()
        values = []
        for seed in cfg["seeds"]:
            model, log = train(variant, cfg, seed, a, b)
            key = f"{variant}_{seed}"
            torch.save(model.state_dict(), path / f"{key}.pt")
            dump(path / f"{key}.json", log)
            p = predict(model, *c[:2])
            np.save(path / f"{key}.npy", p)
            values.append(p)
        predictions[variant] = np.mean(values, axis=0, dtype=np.float64)
        print(path.name, variant, round(time.monotonic() - start, 2), "s", flush=True)
    return predictions


def classical(x, y, split, cfg, path):
    fit, val, test = split
    a, b, c = x[fit], x[val], x[test]
    ya, yb = y[fit], y[val]
    probes = cl.UnimodalProbes().fit(a, ya, b, yb)
    weights, trials = cl.select_ensemble_weights(yb, probes.probabilities(b))
    result = {"Weighted": cl.probability_ensemble(probes.probabilities(c), weights)}
    joblib.dump((probes, weights, trials), path / "weighted.joblib")
    for seed in cfg["seeds"]:
        oof, fold = cl.oof_probe_logits(a, ya, probes.c_values, seed)
        stack, _, grid = cl.select_stacking(oof, ya, probes.logits(b), yb)
        joblib.dump((stack, grid, fold, oof), path / f"Stack_{seed}.joblib")
        p = stack.predict(probes.logits(c))
        np.save(path / f"Stack_{seed}.npy", p)
        result["Stack"] = result.get("Stack", 0) + p / len(cfg["seeds"])
    for name in ["RAW", "GPA", "GCPA"]:
        seeds = cfg["seeds"] if name == "GCPA" else cfg["seeds"][:1]
        for seed in seeds:
            align = Alignment(
                name, seed, max_iter=cfg["gpa_iterations"], gcpa_epochs=cfg["gcpa_epochs"]
            ).fit(a)
            head = cl.select_linear(align.transform(a), ya, align.transform(b), yb)
            joblib.dump((align, head), path / f"{name}_{seed}.joblib")
            p = head["model"].predict(align.transform(c))
            np.save(path / f"{name}_{seed}.npy", p)
            result[name] = result.get(name, 0) + p / len(seeds)
    return result


def pilot_data(rows, fit, val, n):
    from medicalprohrust.experiments import features as f

    if (BASE / "features/verification_report.json").exists() or Path(
        "outputs/features/picai_features_positions.npz"
    ).exists():
        x, _ = read_train(rows)
        return [(i, x[i]) for i in np.r_[fit[:n], val[: n // 4]]]
    protocol = f.stable_hash(f.extraction_protocol("mps", 5))

    def subset(index, size):
        pool = []
        for i in index:
            r = rows[i]
            key = r["patient_id"] + "_" + r["study_id"]
            file = BASE / "features/patients" / f"{key}.npz"
            if not file.exists():
                continue
            image = BASE / "images/patients" / file.name
            receipt = BASE / "images/receipts" / f"{key}.json"
            sig = f.patient_signature(protocol, r, image, receipt)
            cache = f.read_cached_patient(file, sig)
            if cache is not None:
                pool.append((i, cache["positions"].mean(1)))
            if len(pool) == size:
                return pool
        raise ValueError(f"Need {size}, available {len(pool)}")

    return subset(fit, n) + subset(val, n // 4)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run")
    parser.add_argument("--pilot", type=int)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    cfg = json.loads(CONFIG.read_text())
    rows, ids, center, y = metadata()
    splits = list(partitions(y, center, cfg))
    if args.pilot:
        n = args.pilot
        pool = pilot_data(rows, *splits[0][:2], n)
        i = np.array([j for j, _ in pool])
        ids, center, y = ids[i], center[i], y[i]
        x = np.stack([z for _, z in pool])
        splits = [(np.arange(n), np.arange(n, len(y)), np.arange(n, len(y)))]
        source = "inner validation only"
    else:
        x, source = read_train(rows)
    validate(x, ids)
    path = ROOT / args.run
    path.mkdir(parents=True, exist_ok=False)
    files = [
        CONFIG,
        Path(__file__),
        Path("scripts/gcpa_train_cache.py"),
        Path("scripts/report_gcpa_fusion.py"),
        Path("scripts/gcpa_prefetch.py"),
        Path("scripts/prepare_picai.py"),
        Path("scripts/picai_remote.py"),
        *Path("data/picai_metadata").glob("fold*_index.json"),
        *Path("medicalprohrust/experiments").glob("*.py"),
        Path("data/picai_metadata/marksheet.csv"),
    ]
    dump(
        path / "run.json",
        dict(
            config=cfg,
            source=source,
            pilot=args.pilot,
            hashes={str(f): sha256(f) for f in files},
            python=platform.python_version(),
            torch=torch.__version__,
            numpy=np.__version__,
            sklearn=sklearn.__version__,
        ),
    )
    np.savez(path / "cohort.npz", ids=ids, center=center, y=y, x=x)
    for k, split in enumerate(splits):
        folder = path / str(k)
        folder.mkdir()
        np.savez(folder / "split.npz", fit=split[0], val=split[1], evaluation=split[2])
        pred = neural(x, y, split, cfg, folder, VARIANTS)
        if not args.pilot:
            pred.update(classical(x, y, split, cfg, folder))
        np.savez(folder / "predictions.npz", **pred)
        if args.pilot:
            for name, p in pred.items():
                print(name, cl.mean_missing_auc(y[split[2]], p))
    dump(
        path / "sha256.json",
        {str(f.relative_to(path)): sha256(f) for f in path.rglob("*") if f.is_file()},
    )


if __name__ == "__main__":
    main()
