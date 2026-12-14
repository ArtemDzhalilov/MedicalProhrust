"""Evaluate the frozen single and triplet pipelines on the disjoint PI-CAI fold-4 subset."""

import argparse
import hashlib
import io
import json
import time
from pathlib import Path

import numpy as np
import SimpleITK as sitk
import torch
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from medicalprohrust.experiments.classical import logistic, scale_fit, scale_transform
from medicalprohrust.experiments.metrics import bootstrap_counts, weighted_rank_metrics
from medicalprohrust.models.provicnet import ProViCNetT2WEncoder
from scripts.prepare_picai import resample_study, write_csv, write_json
from scripts.run_picai_t2_local_patches import extract_patch_tokens
from scripts.run_picai_t2_pooling import read_csv
from scripts.run_picai_t2_selection import digest
from scripts.run_picai_t2_slice_supervision import load_full_series_features


def fit_heads(args, train, c):
    y = np.array([int(row["label"]) for row in train])
    singles, _ = load_full_series_features(args.pooling / "features", train)
    triplets = []
    for row in train:
        with np.load(args.context / "features" / f"{row['case']}.npz", allow_pickle=False) as data:
            triplets.append(data["context"])
    heads, scalers = [], []
    with threadpool_limits(limits=2):
        for x in (singles.mean(axis=1), np.stack(triplets)):
            scaler = scale_fit(x)
            heads.append(logistic(c).fit(scale_transform(x, scaler), y))
            scalers.append(scaler)
    return heads, scalers


def check_prior_scores(args, heads, scalers, previous_test):
    originals, _ = load_full_series_features(args.pooling / "features", previous_test)
    triplets = []
    for row in previous_test:
        with np.load(args.context / "features" / f"{row['case']}.npz", allow_pickle=False) as data:
            triplets.append(data["context"])
    fitted = [
        head.predict_proba(scale_transform(x, scaler))[:, 1]
        for x, head, scaler in zip(
            (originals.mean(1), np.stack(triplets)), heads, scalers, strict=True
        )
    ]
    baseline = read_csv(args.context / "test_predictions.csv")
    if [r["case"] for r in baseline] != [r["case"] for r in previous_test]:
        raise ValueError("Prior triplet predictions are ordered differently")
    drift = max(
        float(np.max(np.abs(p - np.array([float(r[k]) for r in baseline]))))
        for p, k in zip(fitted, ("baseline", "context_refit"), strict=True)
    )
    if drift > 1e-4:
        raise ValueError(f"Unable to reproduce previous heads: {drift}")
    return drift


@torch.inference_mode()
def extract_pair(model, volume):
    images, support, _, info = resample_study({"t2w": volume}, series="t2w")
    z = info["z_indices"]
    depth = volume.GetSize()[2]
    single = (
        model.encode_slices(
            images[0],
            mode="repeat_2d",
            valid=support[0],
            positions=torch.tensor([[i, depth] for i in z], dtype=torch.float32),
            batch_size=5,
        )
        .mean(0)
        .cpu()
        .numpy()
    )
    _, _, triplet = extract_patch_tokens(model, volume, z)
    edges = sum(i == 0 or i == depth - 1 for i in z)
    return np.stack((single, triplet)), z, edges


def score(args, model, holdout, heads, scalers):
    cache = args.output / "test_features"
    cache.mkdir(exist_ok=True)
    pending = {row["case"] for row in holdout}
    last_progress = time.monotonic()
    while pending:
        for case in sorted(pending):
            target = cache / f"{case}.npz"
            if target.is_file():
                pending.remove(case)
                continue
            path = args.volumes / f"{case}_t2w.mha"
            if not path.is_file():
                continue
            volume = sitk.ReadImage(str(path))
            features, levels, edges = extract_pair(model, volume)
            if features.shape != (2, 384) or not np.isfinite(features).all():
                raise ValueError(f"{case}: invalid paired representation")
            temporary = target.with_suffix(".tmp.npz")
            np.savez_compressed(temporary, features=features, levels=levels, edges=edges)
            temporary.replace(target)
            pending.remove(case)
            last_progress = time.monotonic()
            complete = len(holdout) - len(pending)
            if complete % 20 == 0 or not pending:
                print(f"Encoded {complete}/{len(holdout)} paired holdout examinations", flush=True)
        if pending:
            if time.monotonic() - last_progress >= args.volume_wait:
                raise FileNotFoundError(f"{len(pending)} holdout volumes still unavailable")
            time.sleep(2)

    prediction_rows, features = [], []
    for row in holdout:
        path = cache / f"{row['case']}.npz"
        with np.load(path, allow_pickle=False) as data:
            features.append(data["features"])
            prediction_rows.append(
                dict(
                    **row,
                    central_levels=" ".join(map(str, data["levels"])),
                    boundary_triplets=int(data["edges"]),
                )
            )
    values = np.stack(features)
    for j, (kind, head, scaler) in enumerate(
        zip(("single", "triplet"), heads, scalers, strict=True)
    ):
        p = head.predict_proba(scale_transform(values[:, j], scaler))[:, 1]
        for row, value in zip(prediction_rows, p, strict=True):
            row[kind] = float(value)
    return prediction_rows


def summarize(rows, prior_prediction_drift):
    y = np.array([int(row["label"]) for row in rows])
    center = np.array([row["center"] for row in rows])
    counts = bootstrap_counts(y, center, repeats=10000, seed=20261212)
    auc, draws = {}, {}
    for kind in ("single", "triplet"):
        p = np.array([row[kind] for row in rows])
        auc[kind] = float(roc_auc_score(y, p))
        draws[kind] = weighted_rank_metrics(y, p, counts)[0]
    return dict(
        test_patients=len(rows),
        positive=int(y.sum()),
        negative=int((y == 0).sum()),
        test_auroc=auc,
        test_auroc_95_ci={
            kind: np.quantile(draw, [0.025, 0.975]).tolist() for kind, draw in draws.items()
        },
        triplet_minus_single=auc["triplet"] - auc["single"],
        paired_95_ci=np.quantile(draws["triplet"] - draws["single"], [0.025, 0.975]).tolist(),
        bootstrap_draws=len(counts),
        boundary_triplets=sum(row["boundary_triplets"] for row in rows),
        max_prior_prediction_drift=prior_prediction_drift,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--previous", type=Path, required=True)
    parser.add_argument("--pooling", type=Path, required=True)
    parser.add_argument("--context", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--volumes", type=Path, required=True)
    parser.add_argument("--device", choices=("mps", "cpu"), default="mps")
    parser.add_argument("--volume-wait", type=int, default=0)
    args = parser.parse_args()
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(1)
    torch.set_num_threads(2)

    cohort_path = args.output / "holdout_cohort.csv"
    protocol_path = args.output / "protocol.json"
    protocol = json.loads(protocol_path.read_text())
    previous_path = args.previous / "cohort.csv"
    if (
        digest(cohort_path) != protocol["cohort_sha256"]
        or digest(previous_path) != protocol["original_cohort_sha256"]
    ):
        raise ValueError("Cohort files differ from frozen protocol")
    holdout = read_csv(cohort_path)
    prior = read_csv(previous_path)
    if {r["patient"] for r in holdout} & {r["patient"] for r in prior}:
        raise ValueError("Holdout overlaps prior cohort")
    if len(holdout) != 196 or len({r["patient"] for r in holdout}) != len(holdout):
        raise ValueError("Unexpected holdout size or repeated patients")
    previous = json.loads((args.previous / "summary.json").read_text())
    if previous["shared_C"] != 0.01:
        raise ValueError("Baseline regularization differs from protocol")
    excluded = {r["case"] for r in previous["paired_exclusions"]}
    train = [r for r in prior if r["split"] == "train" and r["case"] not in excluded]
    previous_test = [r for r in prior if r["split"] == "test" and r["case"] not in excluded]
    if len(train) != 180:
        raise ValueError("Incorrect training sample")
    heads, scalers = fit_heads(args, train, c=0.01)
    drift = check_prior_scores(args, heads, scalers, previous_test)
    buffer = io.BytesIO()
    np.savez_compressed(
        buffer,
        weights=np.stack([head.coef_[0] for head in heads]),
        bias=np.array([head.intercept_[0] for head in heads]),
        means=np.stack([scaler[0] for scaler in scalers]),
        scales=np.stack([scaler[1] for scaler in scalers]),
    )
    model = ProViCNetT2WEncoder(device=args.device)
    lock = dict(
        protocol_sha256=digest(protocol_path),
        code_sha256=digest(Path(__file__)),
        triplet_code_sha256=digest(Path(extract_patch_tokens.__code__.co_filename)),
        frozen_heads_sha256=hashlib.sha256(buffer.getbuffer()).hexdigest(),
        checkpoint_sha256=model.checkpoint_sha256,
        device=args.device,
        max_prior_prediction_drift=drift,
    )
    lock_path = args.output / "model_lock.json"
    frozen_path = args.output / "frozen_heads.npz"
    if lock_path.exists():
        if (
            json.loads(lock_path.read_text()) != lock
            or digest(frozen_path) != lock["frozen_heads_sha256"]
        ):
            raise ValueError("Existing test outputs used another model lock")
    else:
        frozen_path.write_bytes(buffer.getvalue())
        write_json(lock_path, lock)
    print("Both heads fixed before scoring; previously saved predictions reproduced.", flush=True)
    prediction_rows = score(args, model, holdout, heads, scalers)
    write_csv(args.output / "test_predictions.csv", prediction_rows)
    result = summarize(prediction_rows, drift)
    write_json(args.output / "summary.json", result)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
