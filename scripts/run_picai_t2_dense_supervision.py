"""Train on all lesion-bearing T2W slices and matched controls, with fixed test inputs."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import SimpleITK as sitk
import torch
import torch.nn.functional as F
from scipy.special import expit
from threadpoolctl import threadpool_limits

from medicalprohrust.experiments.classical import logistic, scale_fit, scale_transform
from medicalprohrust.models.provicnet import ProViCNetT2WEncoder
from scripts.prepare_picai import (
    LABELS_COMMIT,
    reference_grid,
    resample_study,
    write_csv,
    write_json,
)
from scripts.run_picai_t2_pooling import read_csv
from scripts.run_picai_t2_selection import digest
from scripts.run_picai_t2_slice_supervision import (
    evaluate,
    load_full_series_features,
    training_slice_targets,
)


def closest_unused(available, anchors, depth):
    pool = list(map(int, available))
    picked = []
    for anchor in anchors:
        if not pool:
            break
        position = min(pool, key=lambda z: (abs(z / (depth - 1) - anchor), z))
        pool.remove(position)
        picked.append(position)
    return picked


def build_plan(rows, volumes, expert):
    plan = []
    positives_by_center = defaultdict(list)
    for row in rows:
        path = volumes / f"{row['case']}_t2w.mha"
        volume = sitk.ReadImage(str(path))
        values = sitk.GetArrayViewFromImage(volume)
        depth = volume.GetSize()[2]
        targets, mask, geometry = training_slice_targets(row, np.arange(depth), expert, volumes)
        positive = np.flatnonzero(targets)
        valid_negative = np.flatnonzero((targets == 0) & (np.ptp(values, axis=(1, 2)) > 0))
        anchors = positive / (depth - 1)
        positives_by_center[row["center"]].extend(anchors.tolist())
        plan.append(
            dict(
                case=row["case"],
                center=row["center"],
                clinical_label=int(row["label"]),
                source=mask.parent.name,
                mask_sha256=digest(mask),
                geometry=geometry,
                depth=depth,
                positive=positive.tolist(),
                available=valid_negative.tolist(),
            )
        )
    all_positions = [z for positions in positives_by_center.values() for z in positions]
    if not all_positions:
        raise ValueError("No positive slices in the training cohort")
    rng = np.random.default_rng(20261212)
    for row in plan:
        depth = row["depth"]
        if row["positive"]:
            anchors = np.asarray(row["positive"]) / (depth - 1)
        else:
            positions = positives_by_center[row["center"]] or all_positions
            anchors = rng.choice(positions, size=2, replace=True)
        row["negative"] = closest_unused(row.pop("available"), anchors, depth)
        if not row["positive"] and not row["negative"]:
            raise ValueError(f"{row['case']}: no usable control planes")
    return plan


@torch.inference_mode()
def encode_selected(model, volume, levels, expected_reference):
    baseline, baseline_valid, _, info = resample_study({"t2w": volume}, series="t2w")
    if info["z_indices"] != expected_reference:
        raise ValueError("Full-series reference levels do not match the previous experiment")
    reference = reference_grid(volume)
    full = sitk.Resample(volume, reference, sitk.Transform(), sitk.sitkLinear, 0, sitk.sitkFloat32)
    support = sitk.Image(volume.GetSize(), sitk.sitkUInt8) + 1
    support.CopyInformation(volume)
    support = sitk.Resample(
        support, reference, sitk.Transform(), sitk.sitkNearestNeighbor, 0, sitk.sitkUInt8
    )
    values = torch.from_numpy(sitk.GetArrayViewFromImage(full)[levels])
    valid = torch.from_numpy(sitk.GetArrayViewFromImage(support)[levels]).bool()
    pixels = torch.from_numpy(baseline[0][baseline_valid[0].astype(bool)])
    std = pixels.std(correction=0)
    if not torch.isfinite(values).all() or std < 1e-6 or not valid.flatten(1).any(1).all():
        raise ValueError("Invalid training slice intensities or geometric support")
    normalized = torch.where(valid, (values - pixels.mean()) / std, 0.0)
    images = F.interpolate(
        normalized[:, None], (448, 448), mode="bilinear", align_corners=False
    ).repeat(1, 3, 1, 1)
    masks = F.interpolate(valid[:, None].float(), (448, 448), mode="nearest")[:, 0].bool()
    positions = torch.tensor([[z, volume.GetSize()[2]] for z in levels], dtype=torch.float32)
    vectors = []
    for start in range(0, len(levels), 5):
        batch = slice(start, start + 5)
        vectors.append(
            model(
                images[batch].to(model.device),
                positions[batch].to(model.device),
                valid=masks[batch].to(model.device),
            )
            .cpu()
            .numpy()
        )
    return np.concatenate(vectors)


def extract(args, train, plan, ref_levels):
    directory = args.output / "train_features"
    directory.mkdir(exist_ok=True)
    model = ProViCNetT2WEncoder(device=args.device)
    xs, ys, weights = [], [], []
    for index, (row, selected) in enumerate(zip(train, plan, strict=True), 1):
        case = row["case"]
        if case != selected["case"]:
            raise ValueError("Training plan order differs from cohort")
        levels = sorted(selected["positive"] + selected["negative"])
        target = directory / f"{case}.npz"
        if not target.is_file():
            volume = sitk.ReadImage(str(args.volumes / f"{case}_t2w.mha"))
            vectors = encode_selected(model, volume, levels, ref_levels[index - 1].tolist())
            temporary = target.with_suffix(".tmp.npz")
            np.savez_compressed(temporary, levels=levels, features=vectors)
            temporary.replace(target)
        with np.load(target, allow_pickle=False) as data:
            vectors = data["features"]
            if not np.array_equal(data["levels"], levels) or vectors.shape != (len(levels), 384):
                raise ValueError(f"{case}: cache differs from selected slices")
        xs.append(vectors)
        ys.extend(np.isin(levels, selected["positive"]).astype(int))
        weights.extend(np.full(len(levels), 1 / len(levels)))
        if index % 20 == 0 or index == len(train):
            print(f"Prepared training slices for {index}/{len(train)} patients", flush=True)
    return np.concatenate(xs), np.asarray(ys), np.asarray(weights)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--previous", type=Path, required=True)
    parser.add_argument("--pooling", type=Path, required=True)
    parser.add_argument("--volumes", type=Path, required=True)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("mps", "cpu"), default="mps")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(1)
    previous = json.loads((args.previous / "summary.json").read_text())
    excluded = {r["case"] for r in previous["paired_exclusions"]}
    cohort = [r for r in read_csv(args.previous / "cohort.csv") if r["case"] not in excluded]
    train = [r for r in cohort if r["split"] == "train"]
    test = [r for r in cohort if r["split"] == "test"]
    baseline = read_csv(args.previous / "test_predictions.csv")
    if len({r["patient"] for r in cohort}) != len(cohort) or any(
        any(r[field] != b[field] for field in ("case", "label", "center"))
        for r, b in zip(test, baseline, strict=True)
    ):
        raise ValueError("Patient splits or baseline comparison are inconsistent")

    features = args.pooling / "features"
    x_reference, z_reference = load_full_series_features(features, train)
    expert = args.labels / "csPCa_lesion_delineations" / "human_expert"
    plan = build_plan(train, args.volumes, expert)
    protocol = dict(
        code_sha256=digest(Path(__file__)),
        cohort_sha256=digest(args.previous / "cohort.csv"),
        baseline_predictions_sha256=digest(args.previous / "test_predictions.csv"),
        test_feature_protocol_sha256=digest(args.pooling / "feature_protocol.json"),
        expert_labels_revision=LABELS_COMMIT,
        expert_mask_splits=["train"],
        training_slice_policy="all expert-positive planes; same-patient axial matches and two center-matched negative-exam controls",
        intensity_scaling="mean and standard deviation of the same original full-series five-slice bag",
        regularization_C=previous["shared_C"],
        weight="each training patient contributes total weight one",
        primary_contrast="slice_labels_mean5 minus patient_labels_mean5",
        device=args.device,
        plan=plan,
    )
    protocol_path = args.output / "protocol.json"
    if protocol_path.exists() and json.loads(protocol_path.read_text()) != protocol:
        raise ValueError("Cached outputs belong to a different training protocol")
    write_json(protocol_path, protocol)
    x, y, weight = extract(args, train, plan, z_reference)
    scaler = scale_fit(x_reference.mean(axis=1))
    with threadpool_limits(limits=2):
        model = logistic(previous["shared_C"]).fit(
            scale_transform(x, scaler), y, sample_weight=weight
        )
    np.savez_compressed(
        args.output / "slice_probe.npz",
        weights=model.coef_[0],
        intercept=model.intercept_[0],
        mean=scaler[0],
        scale=scaler[1],
    )
    x_test, z_test = load_full_series_features(features, test)
    logits = scale_transform(x_test, scaler) @ model.coef_[0] + model.intercept_[0]
    top_two = np.argsort(-logits, axis=1, kind="stable")[:, :2]
    predictions = {
        "patient_labels_mean5": np.array([float(r["full_score"]) for r in baseline]),
        "slice_labels_mean5": expit(logits.mean(axis=1)),
        "slice_labels_top2": expit(np.take_along_axis(logits, top_two, axis=1).mean(axis=1)),
    }
    write_csv(
        args.output / "test_predictions.csv",
        [
            dict(
                **row,
                **{key: float(score[i]) for key, score in predictions.items()},
                top_two_levels=" ".join(map(str, z_test[i, top_two[i]])),
            )
            for i, row in enumerate(test)
        ],
    )
    summary = dict(
        training_patients=len(train),
        training_masks_read=len(plan),
        training_slices=len(y),
        training_lesion_positive_slices=int(y.sum()),
        training_lesion_negative_slices=int((y == 0).sum()),
        controls_from_positive_examinations=sum(
            len(r["negative"]) for r in plan if r["clinical_label"]
        ),
        controls_from_negative_examinations=sum(
            len(r["negative"]) for r in plan if not r["clinical_label"]
        ),
        test_patients=len(test),
        test_positive=sum(int(r["label"]) for r in test),
        **evaluate(test, predictions),
    )
    write_json(args.output / "summary.json", summary)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
