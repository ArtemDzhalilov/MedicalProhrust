"""Paired diagnostic experiment comparing two five-slice T2W selection policies."""

import argparse
import csv
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import SimpleITK as sitk
import torch
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from medicalprohrust.experiments.classical import C_GRID, logistic, scale_fit, scale_transform
from medicalprohrust.experiments.metrics import bootstrap_counts, weighted_rank_metrics
from medicalprohrust.models.provicnet import ProViCNetT2WEncoder
from scripts.prepare_picai import (
    LABELS_COMMIT,
    ROOT,
    resample_study,
    same_grid,
    write_csv,
    write_json,
)

POLICIES = ("full", "prostate")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def encode_pair(model, volume_path, mask_path, batch_size):
    volume = sitk.ReadImage(str(volume_path))
    mask = sitk.ReadImage(str(mask_path))
    if not same_grid(mask, volume):
        return None
    vectors, levels = [], []
    for gland in (None, mask):
        images, valid, _, grid = resample_study({"t2w": volume}, series="t2w", prostate_mask=gland)
        levels.append(grid["z_indices"])
        positions = torch.tensor(
            [[index, grid["size"][2]] for index in levels[-1]], dtype=torch.float32
        )
        if len(vectors) and levels[0] == levels[1]:
            vectors.append(vectors[0])
            continue
        vector = model.encode_slices(
            images[0], mode="repeat_2d", valid=valid[0], positions=positions, batch_size=batch_size
        )
        vectors.append(vector.mean(dim=0).cpu().numpy())
    return np.stack(vectors), np.array(levels), grid["prostate_selection_fallback"]


def fit_and_evaluate(rows, features, output):
    labels = np.array([int(row["label"]) for row in rows])
    centers = np.array([row["center"] for row in rows])
    splits = np.array([row["split"] for row in rows])
    train, val, test = (splits == name for name in ("train", "val", "test"))
    if any(set(labels[index]) != {0, 1} for index in (train, val, test)):
        raise ValueError("Both labels are required in each split")
    scaled = [
        scale_transform(features[:, j], scale_fit(features[train, j])) for j in range(len(POLICIES))
    ]
    trials, models_by_c = [], {}
    with threadpool_limits(limits=2):
        for c in C_GRID:
            models = [logistic(c).fit(values[train], labels[train]) for values in scaled]
            aucs = [
                roc_auc_score(labels[val], model.predict_proba(values[val])[:, 1])
                for model, values in zip(models, scaled, strict=True)
            ]
            trials.append(dict(C=c, full=aucs[0], prostate=aucs[1], mean=float(np.mean(aucs))))
            models_by_c[c] = models
        selected = max(trials, key=lambda row: (row["mean"], -row["C"]))
        write_json(
            output / "selection.json", dict(shared_C=selected["C"], validation_trials=trials)
        )
        scores = [
            model.predict_proba(values[test])[:, 1]
            for model, values in zip(models_by_c[selected["C"]], scaled, strict=True)
        ]
    counts = bootstrap_counts(labels[test], centers[test], repeats=10000, seed=20261212)
    bootstrap_aucs = [weighted_rank_metrics(labels[test], score, counts)[0] for score in scores]
    aucs = [float(roc_auc_score(labels[test], score)) for score in scores]
    write_csv(
        output / "test_predictions.csv",
        [
            dict(**row, full_score=float(full), prostate_score=float(gland))
            for row, full, gland in zip(
                (r for r in rows if r["split"] == "test"), *scores, strict=True
            )
        ],
    )
    return dict(
        split_counts={
            split: dict(
                patients=int((splits == split).sum()), positive=int(labels[splits == split].sum())
            )
            for split in ("train", "val", "test")
        },
        shared_C=selected["C"],
        test_auroc=dict(zip(POLICIES, aucs, strict=True)),
        test_auroc_95_ci={
            policy: np.quantile(values, [0.025, 0.975]).tolist()
            for policy, values in zip(POLICIES, bootstrap_aucs, strict=True)
        },
        prostate_minus_full=aucs[1] - aucs[0],
        paired_difference_95_ci=np.quantile(
            bootstrap_aucs[1] - bootstrap_aucs[0], [0.025, 0.975]
        ).tolist(),
        bootstrap_draws=len(counts),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint", type=Path, help="Override the T2W weights path; SHA256 is checked"
    )
    parser.add_argument("--cohort", type=Path, required=True)
    parser.add_argument("--volumes", type=Path, required=True)
    parser.add_argument("--gland-masks", type=Path, required=True)
    parser.add_argument("--device", default="mps", choices=("mps", "cpu", "cuda"))
    parser.add_argument("--batch-size", type=int, default=5)
    parser.add_argument(
        "--volume-wait", type=int, default=0, help="Seconds to wait for incoming volumes"
    )
    args = parser.parse_args()
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(1)
    torch.set_num_threads(2)
    output = args.cohort.resolve().parent
    with args.cohort.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    if len({row["patient"] for row in rows}) != len(rows):
        raise ValueError("Expected one examination per patient across the three splits")
    extractor = ProViCNetT2WEncoder(device=args.device, checkpoint=args.checkpoint)
    protocol = dict(
        cohort_sha256=digest(args.cohort),
        checkpoint_sha256=extractor.checkpoint_sha256,
        labels_revision=LABELS_COMMIT,
        feature_device=args.device,
        torch_version=str(torch.__version__),
        source_sha256={
            str(path): digest(path)
            for path in (Path(__file__).resolve(), ROOT / "scripts" / "prepare_picai.py")
        },
        classifier="logistic regression with training-only standardization; one shared C chosen by mean validation AUROC",
        policies=list(POLICIES),
        geometry_exclusion="Exclude from both arms if prostate mask fails the native T2W grid check",
    )
    feature_dir = output / "features"
    feature_dir.mkdir(exist_ok=True)
    protocol_path = output / "protocol.json"
    if protocol_path.exists() and json.loads(protocol_path.read_text()) != protocol:
        raise ValueError("Output directory already holds a different feature protocol")
    write_json(protocol_path, protocol)
    remaining = {row["case"] for row in rows}
    last_progress = time.monotonic()
    while remaining:
        for case in sorted(remaining):
            target = feature_dir / f"{case}.npz"
            excluded = target.with_suffix(".excluded.json")
            if target.is_file() or excluded.is_file():
                remaining.remove(case)
                continue
            volume = args.volumes / f"{case}_t2w.mha"
            if not volume.is_file():
                continue
            mask = args.gland_masks / f"{case}.nii.gz"
            pair = encode_pair(extractor, volume, mask, args.batch_size)
            if pair is None:
                write_json(
                    excluded,
                    {
                        "case": case,
                        "reason": "Prostate mask failed native T2W grid check",
                    },
                )
            else:
                features, levels, fallback = pair
                temporary = target.with_suffix(".tmp.npz")
                np.savez_compressed(
                    temporary, features=features, levels=levels, gland_fallback=fallback
                )
                temporary.replace(target)
            remaining.remove(case)
            last_progress = time.monotonic()
            if len(remaining) % 20 == 0:
                print(
                    f"Encoded {len(rows) - len(remaining)}/{len(rows)} paired examinations",
                    flush=True,
                )
        if remaining:
            if time.monotonic() - last_progress >= args.volume_wait:
                raise FileNotFoundError(f"{len(remaining)} T2W volumes still unavailable")
            time.sleep(2)

    features, selection_rows, included, exclusions = [], [], [], []
    for row in rows:
        exclusion = feature_dir / f"{row['case']}.excluded.json"
        if exclusion.is_file():
            exclusions.append(dict(**row, reason=json.loads(exclusion.read_text())["reason"]))
            continue
        included.append(row)
        with np.load(feature_dir / f"{row['case']}.npz", allow_pickle=False) as data:
            features.append(data["features"])
            selection_rows.append(
                dict(
                    case=row["case"],
                    full_levels=" ".join(map(str, data["levels"][0])),
                    prostate_levels=" ".join(map(str, data["levels"][1])),
                    gland_fallback=int(data["gland_fallback"]),
                )
            )
    values = np.stack(features)
    if values.shape != (len(included), len(POLICIES), 384) or not np.isfinite(values).all():
        raise ValueError("Invalid cached paired feature matrix")
    write_csv(output / "slice_levels.csv", selection_rows)
    summary = fit_and_evaluate(included, values, output)
    summary["paired_exclusions"] = exclusions
    summary["gland_fallbacks"] = sum(row["gland_fallback"] for row in selection_rows)
    write_json(output / "summary.json", summary)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
