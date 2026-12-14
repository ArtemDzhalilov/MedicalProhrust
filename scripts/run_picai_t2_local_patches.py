"""Compare global and local scoring on the same five T2W slice triplets."""

import argparse
import json
from pathlib import Path

import numpy as np
import SimpleITK as sitk
import torch
import torch.nn.functional as F
from scipy.spatial import cKDTree
from scipy.special import expit
from threadpoolctl import threadpool_limits

from medicalprohrust.experiments.classical import logistic, scale_transform
from medicalprohrust.models.provicnet import ProViCNetT2WEncoder
from scripts.prepare_picai import (
    LABELS_COMMIT,
    reference_grid,
    resample_study,
    same_axial_planes,
    write_csv,
    write_json,
)
from scripts.run_picai_t2_pooling import read_csv
from scripts.run_picai_t2_selection import digest
from scripts.run_picai_t2_slice_supervision import evaluate

PATCH_SHAPE = (5, 32, 32)
TOP_FRACTION = 0.01


def training_patch_labels(row, expert, volume, levels):
    if row["split"] != "train":
        raise ValueError("Expert masks are reserved for training")
    path = expert / "Pooch25" / f"{row['case']}.nii.gz"
    grades = (1,)
    if not path.is_file():
        path = expert / "resampled" / f"{row['case']}.nii.gz"
        grades = (2, 3, 4, 5)
    mask = sitk.ReadImage(str(path))
    values = sitk.GetArrayViewFromImage(mask)
    nonzero = np.unique(values[values != 0])
    if not np.isin(nonzero, grades).all() or bool(len(nonzero)) != bool(int(row["label"])):
        raise ValueError(f"{row['case']}: expert mask and diagnosis disagree")
    if len(nonzero):
        if not same_axial_planes(mask, volume):
            raise ValueError(f"{row['case']}: expert mask has different axial planes")
        aligned = sitk.Resample(
            mask,
            reference_grid(volume),
            sitk.Transform(),
            sitk.sitkNearestNeighbor,
            0,
            sitk.sitkUInt8,
        )
        roi = torch.from_numpy(sitk.GetArrayViewFromImage(aligned)[levels] != 0)
        roi = F.interpolate(roi[:, None].float(), (448, 448), mode="nearest")
        labels = F.max_pool2d(roi, kernel_size=14).numpy().reshape(-1).astype(bool)
    else:
        labels = np.zeros(np.prod(PATCH_SHAPE), dtype=bool)
    return labels, path.parent.name, digest(path)


@torch.inference_mode()
def extract_patch_tokens(model, volume, levels):
    baseline, baseline_valid, _, info = resample_study({"t2w": volume}, series="t2w")
    if info["z_indices"] != list(levels):
        raise ValueError("Central levels differ from prior triplet experiment")
    reference = reference_grid(volume)
    full = sitk.Resample(volume, reference, sitk.Transform(), sitk.sitkLinear, 0, sitk.sitkFloat32)
    support = sitk.Image(volume.GetSize(), sitk.sitkUInt8) + 1
    support.CopyInformation(volume)
    support = sitk.Resample(
        support, reference, sitk.Transform(), sitk.sitkNearestNeighbor, 0, sitk.sitkUInt8
    )
    values = torch.from_numpy(sitk.GetArrayFromImage(full))
    valid = torch.from_numpy(sitk.GetArrayFromImage(support)).bool()
    pixels = torch.from_numpy(baseline[0][baseline_valid[0].astype(bool)])
    normalized = torch.where(valid, (values - pixels.mean()) / pixels.std(correction=0), 0.0)
    triplets = np.clip(np.asarray(levels)[:, None] + [-1, 0, 1], 0, len(values) - 1)
    images = F.interpolate(normalized[triplets], (448, 448), mode="bilinear", align_corners=False)
    position = torch.tensor([[z, len(values)] for z in levels], dtype=torch.float32)
    tokens = model.forward_tokens(images.to(model.device), position.to(model.device))
    coverage = F.interpolate(valid[levels, None].float(), (448, 448), mode="nearest")
    support = F.interpolate(coverage, (32, 32), mode="area").view(5, 1024).to(model.device)
    global_mean = ((tokens * support[:, :, None]).sum(1) / support.sum(1)[:, None]).mean(0)
    return (
        tokens.cpu().numpy().reshape(-1, 384),
        support.cpu().numpy().ravel(),
        global_mean.cpu().numpy(),
    )


def extract_checked(model, volume, levels, previous_features):
    tokens, support, mean = extract_patch_tokens(model, volume, levels)
    with np.load(previous_features, allow_pickle=False) as data:
        deviation = float(np.max(np.abs(mean - data["context"])))
    if deviation > 1e-4:
        raise ValueError(f"Global triplet representation changed by {deviation}")
    return tokens, support, deviation


def sample_negative(available, anchors, rng):
    """Choose distinct controls near the proposed slice and in-plane patch locations."""
    if len(available) < len(anchors):
        raise ValueError("Not enough distinct supported negative patches")
    coords = np.array(np.unravel_index(available, PATCH_SHAPE)).T * [8, 1, 1]
    queries = np.array(np.unravel_index(anchors, PATCH_SHAPE)).T * [8, 1, 1]
    _, neighbors = cKDTree(coords).query(queries, k=min(len(available), len(anchors) + 1))
    used = set()
    for neighbor in np.atleast_2d(neighbors)[rng.permutation(len(anchors))]:
        chosen = next(int(i) for i in np.atleast_1d(neighbor) if i not in used)
        used.add(chosen)
    return available[sorted(used)]


def score_patches(tokens, support, classifier, scaler):
    eligible = support >= 0.5
    values = scale_transform(tokens[eligible], scaler) @ classifier.coef_[0]
    values += classifier.intercept_[0]
    k = max(1, int(np.ceil(TOP_FRACTION * len(values))))
    top = np.partition(values, len(values) - k)[-k:]
    return float(expit(np.average(values, weights=support[eligible]))), float(expit(top.mean())), k


def summarize(rows, scores):
    original_names = {
        "patient_labels_mean5": "global_triplets",
        "slice_labels_mean5": "local_mean",
        "slice_labels_top2": "local_top_1pct",
    }
    result = evaluate(rows, {old: scores[new] for old, new in original_names.items()})
    return dict(
        test_auroc={original_names[k]: v for k, v in result["test_auroc"].items()},
        test_auroc_95_ci={original_names[k]: v for k, v in result["test_auroc_95_ci"].items()},
        versus_global_triplets={
            original_names[k]: v for k, v in result["versus_patient_labels_mean5"].items()
        },
        bootstrap_draws=result["bootstrap_draws"],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--previous", type=Path, required=True, help="Original cohort and split")
    parser.add_argument("--context", type=Path, required=True, help="Global triplet comparison")
    parser.add_argument("--volumes", type=Path, required=True)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("mps", "cpu"), default="mps")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    cache = args.output / "training_patches"
    cache.mkdir(exist_ok=True)
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(1)
    torch.set_num_threads(2)

    previous = json.loads((args.previous / "summary.json").read_text())
    excluded = {r["case"] for r in previous["paired_exclusions"]}
    rows = [r for r in read_csv(args.previous / "cohort.csv") if r["case"] not in excluded]
    train = [r for r in rows if r["split"] == "train"]
    test = [r for r in rows if r["split"] == "test"]
    baseline = read_csv(args.context / "test_predictions.csv")
    if len({r["patient"] for r in rows}) != len(rows) or any(
        any(r[field] != b[field] for field in ("case", "label", "center"))
        for r, b in zip(test, baseline, strict=True)
    ):
        raise ValueError("Patient identities or outcomes differ from baseline")
    levels = {
        r["case"]: list(map(int, r["full_levels"].split()))
        for r in read_csv(args.previous / "slice_levels.csv")
    }
    model = ProViCNetT2WEncoder(device=args.device)
    c = previous["shared_C"]
    protocol = dict(
        code_sha256=digest(Path(__file__)),
        cohort_sha256=digest(args.previous / "cohort.csv"),
        baseline_predictions_sha256=digest(args.context / "test_predictions.csv"),
        triplet_protocol_sha256=digest(args.context / "protocol.json"),
        checkpoint_sha256=model.checkpoint_sha256,
        expert_labels_revision=LABELS_COMMIT,
        expert_mask_splits=["train"],
        training_policy="train expert mask on central slice; any overlap makes patch positive; spatially matched negative patches",
        min_patch_support=0.5,
        regularization_C=c,
        patient_weight=1,
        primary_contrast="mean of highest 1% of local logits versus prior global triplet classifier",
        secondary_contrast="mean of local logits versus prior global triplet classifier",
        device=args.device,
        exploratory_reused_test=True,
    )
    protocol_path = args.output / "protocol.json"
    if protocol_path.exists() and json.loads(protocol_path.read_text()) != protocol:
        raise ValueError("Existing output belongs to another experiment")
    write_json(protocol_path, protocol)
    expert = args.labels / "csPCa_lesion_delineations" / "human_expert"
    labels, mask_log = {}, []
    for row in train:
        key = row["case"]
        volume = sitk.ReadImage(str(args.volumes / f"{key}_t2w.mha"))
        labels[key], source, sha = training_patch_labels(row, expert, volume, levels[key])
        mask_log.append(dict(case=key, source=source, mask_sha256=sha))
    all_anchors = np.concatenate([np.flatnonzero(labels[r["case"]]) for r in train])
    write_csv(args.output / "training_mask_access.csv", mask_log)

    xs, ys, sample_weights = [], [], []
    max_deviation = 0.0
    for i, row in enumerate(train):
        key = row["case"]
        path = cache / f"{key}.npz"
        if not path.is_file():
            volume = sitk.ReadImage(str(args.volumes / f"{key}_t2w.mha"))
            tokens, support, deviation = extract_checked(
                model, volume, levels[key], args.context / "features" / f"{key}.npz"
            )
            foreground = support >= 0.5
            positive = np.flatnonzero(foreground & labels[key])
            rng = np.random.default_rng(20261212 + i)
            anchors = (
                np.repeat(positive, 2)
                if len(positive)
                else rng.choice(all_anchors, size=32, replace=True)
            )
            negative = sample_negative(np.flatnonzero(foreground & ~labels[key]), anchors, rng)
            selected = np.r_[positive, negative]
            temporary = path.with_suffix(".tmp.npz")
            np.savez_compressed(
                temporary,
                features=tokens[selected],
                y=labels[key][selected],
                indices=selected,
                global_deviation=deviation,
            )
            temporary.replace(path)
        with np.load(path, allow_pickle=False) as data:
            xs.append(data["features"])
            ys.extend(data["y"])
            sample_weights.extend(np.full(len(data["y"]), 1 / len(data["y"])))
            max_deviation = max(max_deviation, float(data["global_deviation"]))
        if (i + 1) % 25 == 0:
            print(f"Prepared local training examples for {i + 1}/{len(train)} patients", flush=True)

    x, y = np.concatenate(xs), np.asarray(ys, dtype=int)
    weights = np.asarray(sample_weights)
    mean = np.average(x, axis=0, weights=weights)
    scale = np.maximum(np.sqrt(np.average((x - mean) ** 2, axis=0, weights=weights)), 1e-6)
    with threadpool_limits(limits=2):
        classifier = logistic(c).fit(scale_transform(x, (mean, scale)), y, sample_weight=weights)
    np.savez_compressed(
        args.output / "local_head.npz",
        weights=classifier.coef_[0],
        intercept=classifier.intercept_[0],
        mean=mean,
        scale=scale,
    )
    print(
        f"Fitted on {int(y.sum())} positive and {int((1 - y).sum())} negative patches", flush=True
    )

    prediction_rows = []
    for i, (row, old) in enumerate(zip(test, baseline, strict=True)):
        key = row["case"]
        volume = sitk.ReadImage(str(args.volumes / f"{key}_t2w.mha"))
        tokens, support, deviation = extract_checked(
            model, volume, levels[key], args.context / "features" / f"{key}.npz"
        )
        local_mean, local_top, k = score_patches(tokens, support, classifier, (mean, scale))
        prediction_rows.append(
            dict(
                **row,
                global_triplets=float(old["context_refit"]),
                local_mean=local_mean,
                local_top_1pct=local_top,
                patches_in_top=k,
            )
        )
        max_deviation = max(max_deviation, deviation)
        if (i + 1) % 25 == 0:
            print(f"Scored {i + 1}/{len(test)} test patients using T2W only", flush=True)

    write_csv(args.output / "test_predictions.csv", prediction_rows)
    scores = {
        key: np.array([row[key] for row in prediction_rows])
        for key in ("global_triplets", "local_mean", "local_top_1pct")
    }
    result = dict(
        training_patients=len(train),
        training_masks_read=len(mask_log),
        training_patients_with_positive_patches=sum(bool(np.any(p)) for p in labels.values()),
        training_positive_patches=int(y.sum()),
        training_negative_patches=int((1 - y).sum()),
        test_patients=len(test),
        test_positive=sum(int(r["label"]) for r in test),
        max_global_feature_difference=max_deviation,
        **summarize(test, scores),
    )
    write_json(args.output / "summary.json", result)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
