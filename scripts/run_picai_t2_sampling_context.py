"""Compare denser T2W sampling and real neighboring slices without lesion masks."""

import argparse
import json
from pathlib import Path

import numpy as np
import SimpleITK as sitk
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from medicalprohrust.experiments.classical import logistic, scale_fit, scale_transform
from medicalprohrust.experiments.metrics import bootstrap_counts, weighted_rank_metrics
from medicalprohrust.models.provicnet import ProViCNetT2WEncoder
from scripts.prepare_picai import reference_grid, resample_study, write_csv, write_json
from scripts.run_picai_t2_pooling import read_csv
from scripts.run_picai_t2_selection import digest
from scripts.run_picai_t2_slice_supervision import load_full_series_features


def additional_levels(original, unusable, target=11):
    selected = list(original)
    remaining = set(range(min(original), max(original) + 1)) - set(original) - set(unusable)
    while len(selected) < target and remaining:
        level = max(remaining, key=lambda z: (min(abs(z - prior) for prior in selected), -z))
        remaining.remove(level)
        selected.append(level)
    return sorted(set(selected) - set(original))


def encode(model, inputs, valid, indices, depth):
    resized = F.interpolate(inputs, (448, 448), mode="bilinear", align_corners=False)
    if resized.shape[1] == 1:
        resized = resized.repeat(1, 3, 1, 1)
    masks = F.interpolate(valid[:, None].float(), (448, 448), mode="nearest")[:, 0].bool()
    positions = torch.tensor([[z, depth] for z in indices], dtype=torch.float32)
    vectors = []
    for start in range(0, len(indices), 5):
        batch = slice(start, start + 5)
        vectors.append(
            model(
                resized[batch].to(model.device),
                positions[batch].to(model.device),
                valid=masks[batch].to(model.device),
            )
            .cpu()
            .numpy()
        )
    return np.concatenate(vectors)


@torch.inference_mode()
def extract_patient(model, volume, original_features, original_levels):
    baseline, baseline_valid, _, info = resample_study({"t2w": volume}, series="t2w")
    if info["z_indices"] != list(original_levels):
        raise ValueError("Original slice levels do not match the previous experiment")
    reference = reference_grid(volume)
    full = sitk.Resample(volume, reference, sitk.Transform(), sitk.sitkLinear, 0, sitk.sitkFloat32)
    support = sitk.Image(volume.GetSize(), sitk.sitkUInt8) + 1
    support.CopyInformation(volume)
    support = sitk.Resample(
        support, reference, sitk.Transform(), sitk.sitkNearestNeighbor, 0, sitk.sitkUInt8
    )
    pixels = torch.from_numpy(baseline[0][baseline_valid[0].astype(bool)])
    values = torch.from_numpy(sitk.GetArrayFromImage(full))
    valid = torch.from_numpy(sitk.GetArrayFromImage(support)).bool()
    normalized = torch.where(valid, (values - pixels.mean()) / pixels.std(correction=0), 0.0)
    depth = len(values)
    extras = additional_levels(original_levels, info["constant_source_plane_indices"])
    dense = original_features
    if extras:
        extra_vectors = encode(model, normalized[extras, None], valid[extras], extras, depth)
        dense = np.concatenate((original_features, extra_vectors), axis=0)
    neighbors = np.asarray(original_levels)[:, None] + np.array([-1, 0, 1])
    clipped = np.clip(neighbors, 0, depth - 1)
    context = encode(model, normalized[clipped], valid[original_levels], original_levels, depth)
    return dict(
        dense=dense.mean(axis=0),
        context=context.mean(axis=0),
        dense_levels=np.sort(np.r_[original_levels, extras]).astype(int),
        edge_triplets=int(np.any(clipped != neighbors, axis=1).sum()),
    )


def fit_scores(original, dense, context, labels, train, test, c):
    variants = {"baseline_reconstructed": original, "dense_refit": dense, "context_refit": context}
    scores = {}
    with threadpool_limits(limits=2):
        for key, x in variants.items():
            scaler = scale_fit(x[train])
            head = logistic(c).fit(scale_transform(x[train], scaler), labels[train])
            scores[key] = head.predict_proba(scale_transform(x[test], scaler))[:, 1]
            if key == "baseline_reconstructed":
                scores["dense_frozen_head"] = head.predict_proba(
                    scale_transform(dense[test], scaler)
                )[:, 1]
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--previous", type=Path, required=True)
    parser.add_argument("--pooling", type=Path, required=True)
    parser.add_argument("--volumes", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("mps", "cpu"), default="mps")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(1)
    torch.set_num_threads(2)

    previous = json.loads((args.previous / "summary.json").read_text())
    excluded = {r["case"] for r in previous["paired_exclusions"]}
    rows = [
        r
        for r in read_csv(args.previous / "cohort.csv")
        if r["case"] not in excluded and r["split"] in ("train", "test")
    ]
    baseline = read_csv(args.previous / "test_predictions.csv")
    train = np.array([r["split"] == "train" for r in rows])
    test = ~train
    if len({r["patient"] for r in rows}) != len(rows) or any(
        any(r[field] != b[field] for field in ("case", "label", "center"))
        for r, b in zip((r for r in rows if r["split"] == "test"), baseline, strict=True)
    ):
        raise ValueError("Patient identities or outcomes differ from the original split")
    if train.sum() != previous["split_counts"]["train"]["patients"]:
        raise ValueError("Training cohort differs from baseline")

    original, levels = load_full_series_features(args.pooling / "features", rows)
    model = ProViCNetT2WEncoder(device=args.device)
    protocol = dict(
        code_sha256=digest(Path(__file__)),
        cohort_sha256=digest(args.previous / "cohort.csv"),
        baseline_predictions_sha256=digest(args.previous / "test_predictions.csv"),
        feature_protocol_sha256=digest(args.pooling / "feature_protocol.json"),
        checkpoint_sha256=model.checkpoint_sha256,
        masks_used=False,
        dense="keep the five original planes; add up to six usable internal planes by maximum distance from selected positions",
        context="encode z-1,z,z+1 around each original center, repeating an outermost plane only at a volume boundary",
        normalization="same intensity mean and standard deviation from the original five slices for all inputs",
        C=previous["shared_C"],
        feature_device=args.device,
        primary_contrasts=["dense_refit minus baseline", "context_refit minus baseline"],
    )
    protocol_path = args.output / "protocol.json"
    if protocol_path.exists() and json.loads(protocol_path.read_text()) != protocol:
        raise ValueError("Cache belongs to a different sampling protocol")
    write_json(protocol_path, protocol)
    directory = args.output / "features"
    directory.mkdir(exist_ok=True)
    dense, context, plan = [], [], []
    for i, row in enumerate(rows):
        case = row["case"]
        path = directory / f"{case}.npz"
        if not path.is_file():
            volume = sitk.ReadImage(str(args.volumes / f"{case}_t2w.mha"))
            result = extract_patient(model, volume, original[i], levels[i])
            tmp = path.with_suffix(".tmp.npz")
            np.savez_compressed(tmp, **result)
            tmp.replace(path)
        with np.load(path, allow_pickle=False) as data:
            dense.append(data["dense"])
            context.append(data["context"])
            plan.append(
                dict(
                    case=case,
                    split=row["split"],
                    dense_levels=" ".join(map(str, data["dense_levels"])),
                    dense_count=len(data["dense_levels"]),
                    edge_triplets=int(data["edge_triplets"]),
                )
            )
        if (i + 1) % 25 == 0 or i + 1 == len(rows):
            print(f"Prepared both variants for {i + 1}/{len(rows)} patients", flush=True)
    write_csv(args.output / "slice_levels.csv", plan)
    y = np.array([int(r["label"]) for r in rows])
    center = np.array([r["center"] for r in rows])
    scores = fit_scores(
        original.mean(axis=1),
        np.stack(dense),
        np.stack(context),
        y,
        train,
        test,
        previous["shared_C"],
    )
    reference = np.array([float(r["full_score"]) for r in baseline])
    drift = float(np.max(np.abs(scores.pop("baseline_reconstructed") - reference)))
    if drift > 1e-4:
        raise ValueError(f"Unable to reproduce baseline scores: maximum difference {drift}")
    scores = dict(baseline=reference, **scores)
    write_csv(
        args.output / "test_predictions.csv",
        [
            dict(**row, **{key: float(score[i]) for key, score in scores.items()})
            for i, row in enumerate(r for r in rows if r["split"] == "test")
        ],
    )
    counts = bootstrap_counts(y[test], center[test], repeats=10000, seed=20261212)
    auc = {key: float(roc_auc_score(y[test], p)) for key, p in scores.items()}
    draw = {key: weighted_rank_metrics(y[test], p, counts)[0] for key, p in scores.items()}
    result = dict(
        train_patients=int(train.sum()),
        test_patients=int(test.sum()),
        test_positive=int(y[test].sum()),
        test_auroc=auc,
        versus_baseline={
            key: dict(
                difference=auc[key] - auc["baseline"],
                paired_95_ci=np.quantile(values - draw["baseline"], [0.025, 0.975]).tolist(),
            )
            for key, values in draw.items()
            if key != "baseline"
        },
        patients_with_11_levels=sum(r["dense_count"] == 11 for r in plan),
        min_dense_levels=min(r["dense_count"] for r in plan),
        edge_triplets=sum(r["edge_triplets"] for r in plan),
        max_reconstructed_baseline_difference=drift,
    )
    write_json(args.output / "summary.json", result)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
