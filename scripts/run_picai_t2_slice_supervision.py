"""Train a T2W slice probe with expert labels from the training split only."""

import argparse
import json
from pathlib import Path

import numpy as np
import SimpleITK as sitk
from scipy.special import expit
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from medicalprohrust.experiments.classical import logistic, scale_fit, scale_transform
from medicalprohrust.experiments.metrics import bootstrap_counts, weighted_rank_metrics
from scripts.prepare_picai import LABELS_COMMIT, same_axial_planes, write_csv, write_json
from scripts.run_picai_t2_pooling import read_csv
from scripts.run_picai_t2_selection import digest


def training_slice_targets(row, levels, expert, volumes):
    if row["split"] != "train":
        raise ValueError("Expert masks are reserved for training patients")
    case = row["case"]
    path = expert / "Pooch25" / f"{case}.nii.gz"
    grades = (1,)
    if not path.is_file():
        path = expert / "resampled" / f"{case}.nii.gz"
        grades = (2, 3, 4, 5)
    mask = sitk.ReadImage(str(path))
    values = sitk.GetArrayViewFromImage(mask)
    nonzero_grades = np.unique(values[values != 0])
    if not np.isin(nonzero_grades, grades).all():
        raise ValueError(f"{case}: unexpected expert mask labels")
    if bool(len(nonzero_grades)) != bool(int(row["label"])):
        raise ValueError(f"{case}: patient outcome and expert mask disagree")
    if not len(nonzero_grades):
        # A verified empty mask in a clinically negative case has no spatial target.
        return np.zeros(len(levels), dtype=int), path, "empty_negative"
    series = sitk.ImageFileReader()
    series.SetFileName(str(volumes / f"{case}_t2w.mha"))
    series.ReadImageInformation()
    if not same_axial_planes(mask, series):
        raise ValueError(f"{case}: expert mask has different axial planes")
    return (values[levels] != 0).any(axis=(1, 2)).astype(int), path, "matched_axial_planes"


def load_full_series_features(directory, rows):
    features, levels = [], []
    for row in rows:
        with np.load(directory / f"{row['case']}.npz", allow_pickle=False) as data:
            features.append(data["features"][0])
            levels.append(data["levels"][0])
    x, z = np.stack(features), np.stack(levels)
    if x.shape != (len(rows), 5, 384) or z.shape != (len(rows), 5) or not np.isfinite(x).all():
        raise ValueError("Expected five finite full-series slice vectors per patient")
    return x, z


def evaluate(rows, scores):
    y = np.array([int(row["label"]) for row in rows])
    centers = np.array([row["center"] for row in rows])
    counts = bootstrap_counts(y, centers, repeats=10000, seed=20261212)
    auc = {key: float(roc_auc_score(y, score)) for key, score in scores.items()}
    draws = {key: weighted_rank_metrics(y, score, counts)[0] for key, score in scores.items()}
    reference = "patient_labels_mean5"
    return dict(
        test_auroc=auc,
        test_auroc_95_ci={
            key: np.quantile(values, [0.025, 0.975]).tolist() for key, values in draws.items()
        },
        versus_patient_labels_mean5={
            key: dict(
                difference=auc[key] - auc[reference],
                paired_95_ci=np.quantile(draws[key] - draws[reference], [0.025, 0.975]).tolist(),
            )
            for key in ("slice_labels_mean5", "slice_labels_top2")
        },
        bootstrap_draws=len(counts),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--previous", type=Path, required=True, help="Paired T2W diagnostic run")
    parser.add_argument(
        "--pooling", type=Path, required=True, help="Prior pooling run and features"
    )
    parser.add_argument("--volumes", type=Path, required=True, help="Original training T2W volumes")
    parser.add_argument("--labels", type=Path, required=True, help="Pinned PI-CAI labels checkout")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(1)

    previous = json.loads((args.previous / "summary.json").read_text())
    excluded = {row["case"] for row in previous["paired_exclusions"]}
    cohort = [row for row in read_csv(args.previous / "cohort.csv") if row["case"] not in excluded]
    train = [row for row in cohort if row["split"] == "train"]
    test = [row for row in cohort if row["split"] == "test"]
    baseline = read_csv(args.previous / "test_predictions.csv")
    if [row["case"] for row in test] != [row["case"] for row in baseline]:
        raise ValueError("Test patients and order must match the baseline exactly")
    if any(
        (row["label"], row["center"]) != (b["label"], b["center"])
        for row, b in zip(test, baseline, strict=True)
    ):
        raise ValueError("Test labels and centers must match the baseline")
    if len({row["patient"] for row in cohort}) != len(cohort):
        raise ValueError("Expected disjoint patients in the original cohort")
    if len(train) != previous["split_counts"]["train"]["patients"]:
        raise ValueError("Training cohort differs from baseline")

    features_dir = args.pooling / "features"
    x_train, z_train = load_full_series_features(features_dir, train)
    masks_read = []
    targets = []
    expert = args.labels / "csPCa_lesion_delineations" / "human_expert"
    for row, levels in zip(train, z_train, strict=True):
        target, path, geometry = training_slice_targets(row, levels, expert, args.volumes)
        targets.append(target)
        masks_read.append(
            dict(
                case=row["case"],
                source=path.parent.name,
                geometry=geometry,
                mask_sha256=digest(path),
                axial_levels=" ".join(map(str, levels)),
                lesion_labels=" ".join(map(str, target)),
            )
        )
    y_train = np.stack(targets)
    if set(np.unique(y_train)) != {0, 1}:
        raise ValueError("Training requires both slice classes")
    write_csv(args.output / "training_mask_access.csv", masks_read)

    c = previous["shared_C"]
    scaler = scale_fit(x_train.mean(axis=1))
    write_json(
        args.output / "protocol.json",
        dict(
            source_sha256=digest(Path(__file__)),
            cohort_sha256=digest(args.previous / "cohort.csv"),
            baseline_predictions_sha256=digest(args.previous / "test_predictions.csv"),
            slice_feature_protocol_sha256=digest(args.pooling / "feature_protocol.json"),
            expert_labels_revision=LABELS_COMMIT,
            expert_mask_splits=["train"],
            input="five slices sampled over the full T2W series in both branches",
            scaler="same training patient-mean feature scaler as baseline",
            shared_C=c,
            training_slice_weight=0.2,
            slice_target="expert mask of clinically significant cancer intersects the native plane",
            primary_contrast="slice_labels_mean5 minus patient_labels_mean5",
            secondary_contrast="slice_labels_top2 minus patient_labels_mean5",
            evaluation="patient-level AUROC; exploratory evaluation on previously seen test set",
        ),
    )
    with threadpool_limits(limits=2):
        model = logistic(c).fit(
            scale_transform(x_train, scaler).reshape(-1, 384),
            y_train.ravel(),
            sample_weight=np.full(y_train.size, 0.2),
        )
    np.savez_compressed(
        args.output / "slice_probe.npz",
        weights=model.coef_[0],
        intercept=model.intercept_[0],
        mean=scaler[0],
        scale=scaler[1],
    )

    x_test, z_test = load_full_series_features(features_dir, test)
    logits = scale_transform(x_test, scaler) @ model.coef_[0] + model.intercept_[0]
    top_two = np.argsort(-logits, axis=1, kind="stable")[:, :2]
    predictions = {
        "patient_labels_mean5": np.array([float(row["full_score"]) for row in baseline]),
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
        training_patients_with_clinically_significant_cancer=sum(int(r["label"]) for r in train),
        training_patients_with_lesion_in_selected_slices=int(y_train.any(axis=1).sum()),
        training_slices=y_train.size,
        training_lesion_positive_slices=int(y_train.sum()),
        training_masks_read=len(masks_read),
        test_patients=len(test),
        test_clinically_significant_cancer=sum(int(r["label"]) for r in test),
        **evaluate(test, predictions),
    )
    write_json(args.output / "summary.json", summary)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
