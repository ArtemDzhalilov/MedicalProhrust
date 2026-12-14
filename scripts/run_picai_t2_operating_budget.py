"""Compare paired T2W inputs at locked clinical thresholds and smaller label budgets."""

import argparse
import json
from pathlib import Path

import numpy as np
import SimpleITK as sitk
import torch
from scipy.special import expit
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from medicalprohrust.experiments.classical import logistic, scale_fit, scale_transform
from medicalprohrust.experiments.metrics import (
    bootstrap_counts,
    locked_threshold,
    weighted_rank_metrics,
)
from medicalprohrust.models.provicnet import ProViCNetT2WEncoder
from scripts.prepare_picai import write_csv, write_json
from scripts.run_picai_t2_pooling import read_csv
from scripts.run_picai_t2_selection import digest
from scripts.run_picai_t2_slice_supervision import load_full_series_features
from scripts.run_picai_t2_triplet_holdout import extract_pair

KINDS = ("single", "triplet")
BUDGETS = (40, 80, 120)
REPEATS = 20
SEED = 20261212


def load_test_features(path, rows):
    values = []
    for row in rows:
        with np.load(path / f"{row['case']}.npz", allow_pickle=False) as data:
            values.append(data["features"])
    return np.stack(values)


def labels(rows):
    return np.array([int(row["label"]) for row in rows])


def extract_validation(args, rows):
    directory = args.output / "validation_features"
    directory.mkdir(exist_ok=True)
    model = ProViCNetT2WEncoder(device=args.device)
    values = []
    for i, row in enumerate(rows, 1):
        key = row["case"]
        path = directory / f"{key}.npz"
        if not path.is_file():
            volume = sitk.ReadImage(str(args.volumes / f"{key}_t2w.mha"))
            features, _, _ = extract_pair(model, volume)
            tmp = path.with_suffix(".tmp.npz")
            np.savez_compressed(tmp, features=features)
            tmp.replace(path)
        with np.load(path, allow_pickle=False) as data:
            values.append(data["features"])
        if i % 20 == 0:
            print(f"Prepared validation inputs for {i}/{len(rows)} patients", flush=True)
    return np.stack(values)


def locked_scores(values, frozen):
    return np.stack(
        [
            expit(
                scale_transform(values[:, j], (frozen["means"][j], frozen["scales"][j]))
                @ frozen["weights"][j]
                + frozen["bias"][j]
            )
            for j in range(len(KINDS))
        ],
        axis=1,
    )


def operating_point(validation_rows, validation_scores, test_rows, test_scores):
    y_val, y = labels(validation_rows), labels(test_rows)
    center = [row["center"] for row in test_rows]
    counts = bootstrap_counts(y, center, repeats=10000, seed=SEED)
    by_kind, draws_by_kind = {}, {}
    decisions = np.zeros_like(test_scores, dtype=bool)
    thresholds = [
        locked_threshold(y_val, validation_scores[:, j], sensitivity=0.90)
        for j in range(len(KINDS))
    ]
    for j, kind in enumerate(KINDS):
        threshold = thresholds[j]
        decisions[:, j] = test_scores[:, j] >= threshold
        val_positive_hits = int((validation_scores[y_val == 1, j] >= threshold).sum())
        test_positive = decisions[y == 1, j]
        test_negative = ~decisions[y == 0, j]
        draws = {
            "sensitivity": counts[:, y == 1] @ test_positive / (y == 1).sum(),
            "specificity": counts[:, y == 0] @ test_negative / (y == 0).sum(),
        }
        by_kind[kind] = dict(
            threshold=threshold,
            validation_true_positives=val_positive_hits,
            validation_positives=int(y_val.sum()),
            test_true_positives=int(test_positive.sum()),
            test_false_negatives=int((~test_positive).sum()),
            test_true_negatives=int(test_negative.sum()),
            test_false_positives=int((~test_negative).sum()),
            test_sensitivity=float(test_positive.mean()),
            test_specificity=float(test_negative.mean()),
        )
        draws_by_kind[kind] = draws
    difference = {
        metric: dict(
            difference=by_kind["triplet"][f"test_{metric}"] - by_kind["single"][f"test_{metric}"],
            paired_95_ci=np.quantile(
                draws_by_kind["triplet"][metric] - draws_by_kind["single"][metric],
                [0.025, 0.975],
            ).tolist(),
        )
        for metric in ("sensitivity", "specificity")
    }
    return dict(by_model=by_kind, triplet_minus_single=difference), decisions


def nested_training_order(rows, rng):
    strata = {}
    for i, row in enumerate(rows):
        strata.setdefault((row["center"], row["label"]), []).append(i)
    ranked = []
    for key in sorted(strata):
        group = rng.permutation(strata[key])
        ranked.extend(((rank + 0.5) / len(group), rng.random(), i) for rank, i in enumerate(group))
    return np.array([i for _, _, i in sorted(ranked)])


def budgets(train_rows, x_train, test_rows, x_test, full_scores, c):
    y_train, y = labels(train_rows), labels(test_rows)
    counts = bootstrap_counts(y, [row["center"] for row in test_rows], repeats=3000, seed=SEED)
    rng = np.random.default_rng(SEED)
    orders = [nested_training_order(train_rows, rng) for _ in range(REPEATS)]
    trials, summaries, memberships = [], [], []
    with threadpool_limits(limits=2):
        for size in (*BUDGETS, len(train_rows)):
            n = 1 if size == len(train_rows) else REPEATS
            point, differences = [], []
            for repeat in range(n):
                train = orders[repeat][:size]
                if n == 1:
                    scores = full_scores
                else:
                    scores = []
                    for j in range(len(KINDS)):
                        scaler = scale_fit(x_train[train, j])
                        head = logistic(c).fit(
                            scale_transform(x_train[train, j], scaler), y_train[train]
                        )
                        scores.append(
                            head.predict_proba(scale_transform(x_test[:, j], scaler))[:, 1]
                        )
                    scores = np.stack(scores, axis=1)
                aucs = np.array([roc_auc_score(y, scores[:, j]) for j in range(len(KINDS))])
                point.append(aucs)
                draws = [
                    weighted_rank_metrics(y, scores[:, j], counts)[0] for j in range(len(KINDS))
                ]
                differences.append(draws[1] - draws[0])
                trials.append(
                    dict(
                        train_patients=size,
                        repeat=repeat + 1,
                        train_positive=int(y_train[train].sum()),
                        single_auroc=float(aucs[0]),
                        triplet_auroc=float(aucs[1]),
                        triplet_minus_single=float(aucs[1] - aucs[0]),
                    )
                )
                memberships.append(
                    dict(
                        train_patients=size,
                        repeat=repeat + 1,
                        cases=" ".join(train_rows[i]["case"] for i in train),
                    )
                )
            arr = np.stack(point)
            delta = arr[:, 1] - arr[:, 0]
            summaries.append(
                dict(
                    train_patients=size,
                    repeats=n,
                    mean_single=float(arr[:, 0].mean()),
                    mean_triplet=float(arr[:, 1].mean()),
                    mean_difference=float(delta.mean()),
                    difference_sd_over_training_draws=float(delta.std(ddof=1)) if n > 1 else None,
                    paired_95_ci_test_only=np.quantile(
                        np.mean(differences, axis=0), [0.025, 0.975]
                    ).tolist(),
                )
            )
    return summaries, trials, memberships


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--previous", type=Path, required=True)
    parser.add_argument("--pooling", type=Path, required=True)
    parser.add_argument("--context", type=Path, required=True)
    parser.add_argument("--holdout", type=Path, required=True)
    parser.add_argument("--volumes", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="mps", choices=("mps", "cpu"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(1)
    torch.set_num_threads(2)

    original = read_csv(args.previous / "cohort.csv")
    train = [row for row in original if row["split"] == "train"]
    val = [row for row in original if row["split"] == "val"]
    test = read_csv(args.holdout / "holdout_cohort.csv")
    if (
        len(train) != 180
        or len(val) != 60
        or len(test) != 196
        or ({r["patient"] for r in original} & {r["patient"] for r in test})
    ):
        raise ValueError("Unexpected or overlapping splits")
    holdout_lock = json.loads((args.holdout / "model_lock.json").read_text())
    weights_path = args.holdout / "frozen_heads.npz"
    if digest(weights_path) != holdout_lock["frozen_heads_sha256"]:
        raise ValueError("Frozen weights differ from recorded hash")
    protocol_path = args.output / "protocol.json"
    protocol = dict(
        code_sha256=digest(Path(__file__)),
        previous_cohort_sha256=digest(args.previous / "cohort.csv"),
        holdout_cohort_sha256=digest(args.holdout / "holdout_cohort.csv"),
        weights_sha256=digest(weights_path),
        device=args.device,
        validation_sensitivity_target=0.90,
        threshold_rule="highest threshold with at least target sensitivity on validation",
        training_budgets=list(BUDGETS),
        training_repeats=REPEATS,
        training_seed=SEED,
        training_sampling="matched nested center-by-outcome-stratified prefixes, shared by both arms",
        C=0.01,
        use_masks=False,
        reused_test=True,
        intervals="patient bootstrap stratified by center and outcome; budget interval conditional on the fixed training draws",
    )
    if protocol_path.exists() and json.loads(protocol_path.read_text()) != protocol:
        raise ValueError("Existing output was produced by a different protocol")
    write_json(protocol_path, protocol)
    val_features = extract_validation(args, val)
    test_features = load_test_features(args.holdout / "test_features", test)
    with np.load(weights_path, allow_pickle=False) as weights:
        validation_scores = locked_scores(val_features, weights)
        test_scores = locked_scores(test_features, weights)
    saved = read_csv(args.holdout / "test_predictions.csv")
    if [r["case"] for r in saved] != [r["case"] for r in test] or not np.allclose(
        test_scores, [[float(r[k]) for k in KINDS] for r in saved], atol=1e-8, rtol=0
    ):
        raise ValueError("Unable to reproduce frozen holdout predictions")

    point, decisions = operating_point(val, validation_scores, test, test_scores)
    write_csv(
        args.output / "operating_test.csv",
        [
            dict(
                **row,
                **{k: float(test_scores[i, j]) for j, k in enumerate(KINDS)},
                **{f"{k}_flag": int(decisions[i, j]) for j, k in enumerate(KINDS)},
            )
            for i, row in enumerate(test)
        ],
    )
    original_train, _ = load_full_series_features(args.pooling / "features", train)
    triplet_train = []
    for row in train:
        with np.load(args.context / "features" / f"{row['case']}.npz", allow_pickle=False) as data:
            triplet_train.append(data["context"])
    x_train = np.stack((original_train.mean(1), np.stack(triplet_train)), axis=1)
    learning, trials, memberships = budgets(
        train, x_train, test, test_features, test_scores, c=0.01
    )
    write_csv(args.output / "learning_curve_trials.csv", trials)
    write_csv(args.output / "training_draws.csv", memberships)
    result = dict(
        test_patients=len(test),
        test_positive=int(labels(test).sum()),
        operating_point=point,
        label_budget=learning,
    )
    write_json(args.output / "summary.json", result)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
