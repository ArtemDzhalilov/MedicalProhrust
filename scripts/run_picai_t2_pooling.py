"""Paired T2W slice selection and pooling experiment on the prior diagnostic cohort."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import SimpleITK as sitk
import torch
from scipy.special import expit
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from medicalprohrust.experiments.classical import logistic, scale_fit, scale_transform
from medicalprohrust.experiments.metrics import bootstrap_counts, weighted_rank_metrics
from medicalprohrust.models.provicnet import ProViCNetT2WEncoder
from scripts.audit_picai_slice_coverage import lesion_count_by_plane
from scripts.prepare_picai import (
    resample_study,
    same_axial_planes,
    same_grid,
    write_csv,
    write_json,
)
from scripts.run_picai_t2_selection import digest

POLICIES = ("full", "prostate")
POOLINGS = ("mean5", "top2")


def read_csv(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def extract_features(args, rows, prior_levels):
    extractor = ProViCNetT2WEncoder(device=args.device)
    output = args.output / "features"
    output.mkdir(parents=True, exist_ok=True)
    protocol = dict(
        checkpoint_sha256=extractor.checkpoint_sha256,
        prior_protocol_sha256=digest(args.previous / "protocol.json"),
        prior_levels_sha256=digest(args.previous / "slice_levels.csv"),
        feature_device=args.device,
        torch_version=str(torch.__version__),
        preprocessing="repeat_2d; five-slice bag normalization; native axial position tokens",
    )
    path = args.output / "feature_protocol.json"
    if path.exists() and json.loads(path.read_text()) != protocol:
        raise ValueError("Existing per-slice features use a different extraction protocol")
    write_json(path, protocol)
    for index, row in enumerate(rows, 1):
        case = row["case"]
        target = output / f"{case}.npz"
        if target.is_file():
            continue
        volume = sitk.ReadImage(str(args.volumes / f"{case}_t2w.mha"))
        mask = sitk.ReadImage(str(args.gland_masks / f"{case}.nii.gz"))
        if not same_grid(mask, volume):
            raise ValueError(f"{case}: prior inclusion conflicts with mask geometry")
        vectors, levels = [], []
        for policy, gland in zip(POLICIES, (None, mask), strict=True):
            images, valid, _, grid = resample_study(
                {"t2w": volume}, series="t2w", prostate_mask=gland
            )
            selected = grid["z_indices"]
            expected = list(map(int, prior_levels[case][f"{policy}_levels"].split()))
            if selected != expected:
                raise ValueError(
                    f"{case}: {policy} selected levels changed from the prior experiment"
                )
            positions = torch.tensor([[z, grid["size"][2]] for z in selected], dtype=torch.float32)
            if vectors and levels[0] == selected:
                vectors.append(vectors[0])
            else:
                vector = extractor.encode_slices(
                    images[0], mode="repeat_2d", valid=valid[0], positions=positions, batch_size=5
                )
                vectors.append(vector.cpu().numpy())
            levels.append(selected)
        temporary = target.with_suffix(".tmp.npz")
        np.savez_compressed(temporary, features=np.stack(vectors), levels=np.array(levels))
        temporary.replace(target)
        if index % 20 == 0 or index == len(rows):
            print(f"Extracted per-slice features for {index}/{len(rows)} patients", flush=True)


def fit_slice_head(features, labels, c, pooling, initial):
    """Fit a linear slice scorer with patient-level binary cross entropy."""
    weights = torch.tensor(initial.coef_[0], dtype=torch.float64, requires_grad=True)
    bias = torch.tensor(initial.intercept_[0], dtype=torch.float64, requires_grad=True)
    x = torch.from_numpy(features)
    y = torch.as_tensor(labels, dtype=torch.float64)
    decay = 1.0 / (c * len(labels))
    if pooling == "mean5":
        # Mean of linear slice logits equals the logit on the mean feature vector.
        return initial.coef_[0], float(initial.intercept_[0])
    optimizer = torch.optim.Adam([weights, bias], lr=0.01)
    best = float("inf"), None, None
    for step in range(801):
        logits = torch.topk(x @ weights + bias, 2, dim=1).values.mean(1)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, y)
        loss = loss + 0.5 * decay * weights.square().sum()
        if loss.item() < best[0]:
            best = loss.item(), weights.detach().numpy().copy(), bias.item()
        if step != 800:
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    return best[1], best[2]


def rank_against_negatives(score, negatives):
    """Fraction of negative scores a positive would outrank, with half credit for ties."""
    return float(np.mean((score > negatives) + 0.5 * (score == negatives)))


def lesion_audit(args, prediction_rows, levels, top_indices):
    expert = args.labels / "csPCa_lesion_delineations" / "human_expert"
    negative = {
        f"{policy}_{pool}": np.array(
            [row[f"{policy}_{pool}"] for row in prediction_rows if row["label"] == 0]
        )
        for policy in POLICIES
        for pool in POOLINGS
    }
    audited = []
    for i, row in enumerate(prediction_rows):
        if row["label"] == 0:
            continue
        case = row["case"]
        path = expert / "Pooch25" / f"{case}.nii.gz"
        classes = (1,)
        if not path.is_file():
            path = expert / "resampled" / f"{case}.nii.gz"
            classes = (2, 3, 4, 5)
        lesion = sitk.ReadImage(str(path))
        series = sitk.ImageFileReader()
        series.SetFileName(str(args.volumes / f"{case}_t2w.mha"))
        series.ReadImageInformation()
        if not same_axial_planes(lesion, series):
            raise ValueError(f"{case}: lesion mask and T2W have different axial planes")
        components = lesion_count_by_plane(lesion, classes)
        record = dict(case=case, center=row["center"], lesion_source=path.parent.name)
        for j, policy in enumerate(POLICIES):
            all_levels = levels[i, j]
            two_levels = all_levels[top_indices[policy][i]]
            record[f"{policy}_hit_levels"] = " ".join(
                map(str, all_levels[components[:, all_levels].any(axis=0)])
            )
            record[f"{policy}_top2_levels"] = " ".join(map(str, two_levels))
            record[f"{policy}_hit"] = int(components[:, all_levels].any())
            record[f"{policy}_top2_hit"] = int(components[:, two_levels].any())
            for pooling in POOLINGS:
                key = f"{policy}_{pooling}"
                record[key] = row[key]
                record[f"{key}_negative_rank"] = rank_against_negatives(row[key], negative[key])
        audited.append(record)
    added = [row for row in audited if row["prostate_hit"] and not row["full_hit"]]
    if audited:
        write_csv(args.output / "positive_test_lesion_audit.csv", audited)
        write_csv(args.output / "new_hit_cases.csv", added, list(audited[0]))
    return dict(
        audited_positive_cases=len(audited),
        hit_cases={
            key: sum(row[key] for row in audited)
            for key in ("full_hit", "prostate_hit", "full_top2_hit", "prostate_top2_hit")
        },
        added_hit_cases=len(added),
        lost_hit_cases=sum(row["full_hit"] and not row["prostate_hit"] for row in audited),
        added_hit_cases_retained_in_prostate_top2=sum(row["prostate_top2_hit"] for row in added),
        added_hits_higher_score={
            pool: sum(row[f"prostate_{pool}"] > row[f"full_{pool}"] for row in added)
            for pool in POOLINGS
        },
        added_hits_higher_rank_against_negatives={
            pool: sum(
                row[f"prostate_{pool}_negative_rank"] > row[f"full_{pool}_negative_rank"]
                for row in added
            )
            for pool in POOLINGS
        },
    )


def evaluate(args, previous, rows):
    raw, levels = [], []
    for row in rows:
        case = row["case"]
        with np.load(args.output / "features" / f"{case}.npz", allow_pickle=False) as data:
            raw.append(data["features"])
            levels.append(data["levels"])
    raw = np.stack(raw)
    levels = np.stack(levels)
    if raw.shape != (len(rows), 2, 5, 384) or not np.isfinite(raw).all():
        raise ValueError("Invalid paired per-slice feature cache")
    splits = np.array([row["split"] for row in rows])
    labels = np.array([int(row["label"]) for row in rows])
    centers = np.array([row["center"] for row in rows])
    train, val, test = (splits == name for name in ("train", "val", "test"))
    c = previous["shared_C"]
    write_json(
        args.output / "analysis_protocol.json",
        dict(
            shared_C=c,
            primary_contrast="prostate_top2 - prostate_mean5",
            scaler="training-only scaler of patient mean vectors, common to pooling variants",
            slice_scorer="linear logits, mean pooling initializes the patient-loss top-2 scorer",
            top2_optimizer="full batch Adam; learning rate .01; 800 steps; best training loss",
            bootstrap="10000 shared patient resamples within center and label strata",
            scope="exploratory re-use of the same patients and previously examined test set",
            code_sha256=digest(Path(__file__)),
        ),
    )
    scores, top_indices = {}, {}
    with threadpool_limits(limits=2):
        for j, policy in enumerate(POLICIES):
            values = raw[:, j]
            scaler = scale_fit(values[train].mean(axis=1))
            mean_scaled = scale_transform(values.mean(axis=1), scaler)
            scaled = scale_transform(values, scaler)
            initial = logistic(c).fit(mean_scaled[train], labels[train])
            for pooling in POOLINGS:
                w, bias = fit_slice_head(scaled[train], labels[train], c, pooling, initial)
                logits = scaled @ w + bias
                if pooling == "top2":
                    indices = np.argsort(-logits, axis=1, kind="stable")[:, :2]
                    top_indices[policy] = indices[test]
                    logits = np.take_along_axis(logits, indices, axis=1)
                scores[f"{policy}_{pooling}"] = expit(logits.mean(axis=1))
    rows_test = [dict(row) for row, is_test in zip(rows, test, strict=True) if is_test]
    for i, row in enumerate(rows_test):
        row["label"] = int(row["label"])
        row.update({key: float(score[test][i]) for key, score in scores.items()})
    prior_predictions = {r["case"]: r for r in read_csv(args.previous / "test_predictions.csv")}
    if set(prior_predictions) != {row["case"] for row in rows_test}:
        raise ValueError("Test cohort does not match the previous experiment")
    maximum_mean_prediction_drift = max(
        abs(row[f"{policy}_mean5"] - float(prior_predictions[row["case"]][f"{policy}_score"]))
        for row in rows_test
        for policy in POLICIES
    )
    write_csv(args.output / "test_predictions.csv", rows_test)
    counts = bootstrap_counts(labels[test], centers[test], repeats=10000, seed=20261212)
    auc = {key: float(roc_auc_score(labels[test], score[test])) for key, score in scores.items()}
    draw = {
        key: weighted_rank_metrics(labels[test], score[test], counts)[0]
        for key, score in scores.items()
    }
    intervals = {key: np.quantile(values, [0.025, 0.975]).tolist() for key, values in draw.items()}
    contrasts = {
        "prostate_top2_minus_mean5": {"prostate_top2": 1, "prostate_mean5": -1},
        "full_top2_minus_mean5": {"full_top2": 1, "full_mean5": -1},
        "prostate_minus_full_mean5": {"prostate_mean5": 1, "full_mean5": -1},
        "prostate_minus_full_top2": {"prostate_top2": 1, "full_top2": -1},
        "interaction": {"prostate_top2": 1, "prostate_mean5": -1, "full_top2": -1, "full_mean5": 1},
    }
    effects = {
        name: dict(
            difference=sum(auc[key] * sign for key, sign in weights.items()),
            paired_95_ci=np.quantile(
                sum(draw[key] * sign for key, sign in weights.items()), [0.025, 0.975]
            ).tolist(),
        )
        for name, weights in contrasts.items()
    }
    return dict(
        split_counts=previous["split_counts"],
        test_auroc=auc,
        test_auroc_95_ci=intervals,
        validation_auroc={
            key: float(roc_auc_score(labels[val], score[val])) for key, score in scores.items()
        },
        paired_contrasts=effects,
        maximum_mean_prediction_drift_vs_previous=maximum_mean_prediction_drift,
        lesion_audit=lesion_audit(args, rows_test, levels[test], top_indices),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--previous", type=Path, required=True)
    parser.add_argument("--volumes", type=Path, required=True)
    parser.add_argument("--gland-masks", type=Path, required=True)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--evaluate-only", action="store_true")
    parser.add_argument("--device", choices=("mps", "cpu", "cuda"), default="mps")
    args = parser.parse_args()
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(1)
    torch.set_num_threads(2)
    previous = json.loads((args.previous / "summary.json").read_text())
    excluded = {row["case"] for row in previous["paired_exclusions"]}
    rows = [row for row in read_csv(args.previous / "cohort.csv") if row["case"] not in excluded]
    prior_levels = {row["case"]: row for row in read_csv(args.previous / "slice_levels.csv")}
    if len({row["patient"] for row in rows}) != len(rows) or set(prior_levels) != {
        row["case"] for row in rows
    }:
        raise ValueError("Expected the same paired cohort and levels as the previous experiment")
    if not args.evaluate_only:
        extract_features(args, rows, prior_levels)
    summary = evaluate(args, previous, rows)
    write_json(args.output / "summary.json", summary)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
