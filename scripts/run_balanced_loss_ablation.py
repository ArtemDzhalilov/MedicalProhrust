"""Exploratory supplemental balanced-loss ablation with immutable primary models."""

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

from medicalprohrust.experiments.classical import C_GRID, view_features
from medicalprohrust.experiments.data import ROOT, load_cohort, sha256, write_csv, write_json
from medicalprohrust.experiments.metrics import (
    SUBSET_NAMES,
    binary_metrics,
    bootstrap_counts,
    bootstrap_predictions,
    confidence_interval,
    locked_threshold,
    mean_missing_auc,
)

SEEDS = (11, 23, 47, 71, 101)
METHOD_SEEDS = {"RAW": (11,), "GPA": (11,), "GCPA": SEEDS}
BOOTSTRAP_REPEATS = 5000
BOOTSTRAP_SEED = 20261031
SCRIPT = Path(__file__).resolve()
SCRIPT_NAME = str(SCRIPT.relative_to(ROOT))
DISCLOSURE = (
    "Implemented after the primary test was opened; balanced loss was prespecified "
    "in experiment_plan.md section 9. This is an exploratory supplemental analysis "
    "and does not modify the original primary comparisons."
)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def require_review(path):
    review = json.loads(Path(path).read_text())
    if review.get("status") != "PASS" or review.get("reviewed_sha256", {}).get(
        SCRIPT_NAME
    ) != sha256(SCRIPT):
        raise ValueError("Independent supplemental review must PASS for this exact script")
    return sha256(path)


def output_directory(original, output=None):
    original = Path(original).resolve()
    output = Path(output or original / "balanced_loss").resolve()
    if output == original or output in original.parents:
        raise ValueError("Supplemental output must not replace original artifacts")
    if original in output.parents and output.relative_to(original).parts[0] != "balanced_loss":
        raise ValueError("Only balanced_loss may be written inside the original experiment tree")
    return output


def cohort_identity(cohort):
    return dict(feature_sha256=cohort.source_hash, rows=cohort.rows, provenance=cohort.provenance)


def original_context(cohort, original, plan):
    """Read/hash original artifacts; never fit or write an original object."""
    original = Path(original).resolve()
    lock_path = original / "pretest_lock.json"
    lock = json.loads(lock_path.read_text())
    if lock["cohort_identity"] != cohort_identity(cohort):
        raise ValueError("Cohort differs from the immutable original pretest lock")
    for name, expected in lock["package_code_sha256"].items():
        if sha256(ROOT / name) != expected:
            raise ValueError(f"Original locked implementation changed: {name}")
    records = []
    for method, seeds in {**METHOD_SEEDS, "E1": (11,)}.items():
        for seed in seeds:
            selected = original / "B/core" / method / f"seed_{seed}" / "selection.json"
            relative = str(selected.relative_to(original))
            if lock["core_bundles"].get(relative) != sha256(selected):
                raise ValueError("Original selection differs from its signed lock")
            info = json.loads(selected.read_text())
            bundle = selected.with_name("bundle.joblib")
            if (
                info["method"] != method
                or info["seed"] != seed
                or info["bundle_sha256"] != sha256(bundle)
                or lock["artifact_sha256"].get(str(bundle.relative_to(original))) != sha256(bundle)
            ):
                raise ValueError("Original bundle identity/checksum mismatch")
            records.append(
                dict(
                    method=method,
                    seed=seed,
                    selection=str(selected),
                    selection_sha256=sha256(selected),
                    bundle=str(bundle),
                    bundle_sha256=sha256(bundle),
                    original_threshold=info["threshold"],
                )
            )
    return dict(
        original_pretest_lock=str(lock_path),
        original_pretest_lock_sha256=sha256(lock_path),
        source_plan=str(Path(plan).resolve()),
        source_plan_sha256=sha256(plan),
        script_sha256=sha256(SCRIPT),
        feature_sha256=cohort.source_hash,
        cohort_identity_sha256=digest(cohort_identity(cohort)),
        source_records=records,
        C_grid=list(C_GRID),
        bootstrap_repeats=BOOTSTRAP_REPEATS,
        bootstrap_seed=BOOTSTRAP_SEED,
        disclosure=DISCLOSURE,
    )


def balanced_predict(head, z):
    views = view_features(z, "shared")
    return head.predict_proba(views.reshape(-1, views.shape[-1]))[:, 1].reshape(len(z), 7)


def fit_balanced_head(z, y, val, vy):
    """Balanced class weights use train counts; each patient contributes weight one."""
    y = np.asarray(y)
    counts = np.bincount(y.astype(int), minlength=2)
    if set(np.unique(y)) != {0, 1}:
        raise ValueError("Both training classes are required")
    views = view_features(z, "shared")
    labels = np.repeat(y, 7)
    weights = np.full(len(labels), 1 / 7)
    best, best_score, trials = None, -np.inf, []
    for c in C_GRID:
        head = LogisticRegression(
            class_weight="balanced", C=c, max_iter=2000, tol=1e-6, solver="lbfgs"
        ).fit(views.reshape(-1, views.shape[-1]), labels, sample_weight=weights)
        pred = balanced_predict(head, val)
        score = mean_missing_auc(vy, pred)
        trials.append(dict(C=c, validation_mean_missing_auroc=score))
        if score > best_score + 1e-12:
            best, best_pred, best_score = head, pred, score
    return (
        best,
        best_pred,
        dict(
            selected_C=best.C,
            trials=trials,
            threshold=locked_threshold(vy, best_pred),
            training_class_counts=counts.tolist(),
            class_weights={str(k): len(y) / (2 * int(counts[k])) for k in (0, 1)},
            patient_subset_sample_weight=1 / 7,
            validation_mean_missing_auroc=best_score,
        ),
    )


def validate_supplement(cohort, original, output, plan, review_path):
    review_sha = require_review(review_path)
    context = original_context(cohort, original, plan)
    lock_path = Path(output) / "supplemental_pretest_lock.json"
    lock = json.loads(lock_path.read_text())
    if lock["context"] != context or lock["independent_review_sha256"] != review_sha:
        raise ValueError("Supplemental source/review context changed after selection")
    for name, expected in lock["artifact_sha256"].items():
        if sha256(Path(output) / name) != expected:
            raise ValueError(f"Supplemental locked artifact changed: {name}")
    index = json.loads((Path(output) / "selection/index.json").read_text())
    expected = {(method, seed) for method, seeds in METHOD_SEEDS.items() for seed in seeds}
    actual = [(r["method"], r["seed"]) for r in index["records"]]
    if len(actual) != len(expected) or set(actual) != expected:
        raise ValueError("Incomplete balanced-loss method/seed matrix")
    return lock, index


def select(cohort, original, output, plan, review_path):
    output = output_directory(original, output)
    review_sha = require_review(review_path)
    context = original_context(cohort, original, plan)
    lock_path = output / "supplemental_pretest_lock.json"
    if lock_path.exists():
        return validate_supplement(cohort, original, output, plan, review_path)[0]
    if output.exists() and any(output.iterdir()):
        raise ValueError("Incomplete supplemental directory; use a fresh output directory")
    train, validation = cohort.indices("train"), cohort.indices("val")
    x = cohort.patient_features()
    y, vy = cohort.labels(train), cohort.labels(validation)
    records, hashes = [], {}
    for source in context["source_records"]:
        if source["method"] == "E1":
            continue  # Frozen unweighted contextual comparator; no extra E1 tuning.
        bundle = joblib.load(source["bundle"])
        a, b = bundle.representation(x[train]), bundle.representation(x[validation])
        head, pred, info = fit_balanced_head(a, y, b, vy)
        folder = output / "selection" / source["method"] / f"seed_{source['seed']}"
        folder.mkdir(parents=True)
        joblib.dump(head, folder / "head.joblib", compress=3)
        np.save(folder / "val_pred.npy", pred)
        record = dict(
            method=source["method"],
            seed=source["seed"],
            source=source,
            selected=info,
            head=str((folder / "head.joblib").relative_to(output)),
            train_patient_ids=[cohort.rows[i]["patient_id"] for i in train],
            validation_patient_ids=[cohort.rows[i]["patient_id"] for i in validation],
            test_used_for_selection=False,
            disclosure=DISCLOSURE,
        )
        write_json(folder / "selection.json", record)
        for name in ("head.joblib", "val_pred.npy", "selection.json"):
            path = folder / name
            hashes[str(path.relative_to(output))] = sha256(path)
        records.append(record)
    write_json(output / "selection/index.json", dict(context=context, records=records))
    hashes["selection/index.json"] = sha256(output / "selection/index.json")
    lock = dict(
        context=context,
        independent_review_sha256=review_sha,
        locked_at_utc=datetime.now(timezone.utc).isoformat(),
        lock_scope="new supplemental predictions only; primary test already opened",
        artifact_sha256=hashes,
        disclosure=DISCLOSURE,
    )
    write_json(lock_path, lock)
    return lock


def evaluate(cohort, original, output, plan, review_path):
    output = output_directory(original, output)
    lock, index = validate_supplement(cohort, original, output, plan, review_path)
    receipt_path = output / "predictions/receipt.json"
    if receipt_path.exists():
        receipt = json.loads(receipt_path.read_text())
        if receipt["supplemental_lock_sha256"] != sha256(output / "supplemental_pretest_lock.json"):
            raise ValueError("Predictions belong to a different supplemental lock")
        for name, expected in receipt["artifact_sha256"].items():
            if sha256(output / name) != expected:
                raise ValueError("Supplemental predictions changed")
        return receipt
    test = cohort.indices("test")
    # First new test-model access occurs only after the complete supplemental lock validates.
    x = cohort.patient_features()[test]
    y = cohort.labels(test)
    directory = output / "predictions"
    directory.mkdir(parents=True, exist_ok=True)
    hashes, patient_rows = {}, []
    for method, seeds in METHOD_SEEDS.items():
        balanced, unweighted, thresholds, original_thresholds = [], [], [], []
        for seed in seeds:
            record = next(r for r in index["records"] if (r["method"], r["seed"]) == (method, seed))
            source = joblib.load(record["source"]["bundle"])
            balanced.append(
                balanced_predict(joblib.load(output / record["head"]), source.representation(x))
            )
            unweighted.append(source.predict(x))
            thresholds.append(record["selected"]["threshold"])
            original_thresholds.append(record["source"]["original_threshold"])
        path = directory / f"{method}.npz"
        np.savez_compressed(
            path,
            balanced=balanced,
            unweighted=unweighted,
            seeds=seeds,
            thresholds=thresholds,
            original_thresholds=original_thresholds,
        )
        hashes[str(path.relative_to(output))] = sha256(path)
        for loss, probabilities, cutoffs in (
            ("balanced", balanced, thresholds),
            ("unweighted", unweighted, original_thresholds),
        ):
            for seed, p, cutoff in zip(seeds, probabilities, cutoffs, strict=True):
                for j, name in enumerate(SUBSET_NAMES):
                    for row, row_index in enumerate(test):
                        patient_rows.append(
                            dict(
                                method=method,
                                loss=loss,
                                seed=seed,
                                patient_id=cohort.rows[row_index]["patient_id"],
                                available_set=name,
                                y_true=int(y[row]),
                                p=float(p[row, j]),
                                threshold=cutoff,
                            )
                        )
    e1_source = next(r for r in lock["context"]["source_records"] if r["method"] == "E1")
    e1 = joblib.load(e1_source["bundle"]).predict(x)
    np.savez_compressed(
        directory / "E1.npz",
        unweighted=e1[None],
        seeds=[11],
        original_thresholds=[e1_source["original_threshold"]],
    )
    hashes["predictions/E1.npz"] = sha256(directory / "E1.npz")
    for j, name in enumerate(SUBSET_NAMES):
        for row, row_index in enumerate(test):
            patient_rows.append(
                dict(
                    method="E1",
                    loss="unweighted",
                    seed=11,
                    patient_id=cohort.rows[row_index]["patient_id"],
                    available_set=name,
                    y_true=int(y[row]),
                    p=float(e1[row, j]),
                    threshold=e1_source["original_threshold"],
                )
            )
    write_csv(directory / "per_patient_predictions.csv", patient_rows)
    hashes["predictions/per_patient_predictions.csv"] = sha256(
        directory / "per_patient_predictions.csv"
    )
    write_json(
        directory / "test_index.json",
        dict(
            patient_ids=[cohort.rows[i]["patient_id"] for i in test],
            labels=y.tolist(),
            centers=[cohort.rows[i]["center"] for i in test],
        ),
    )
    hashes["predictions/test_index.json"] = sha256(directory / "test_index.json")
    receipt = dict(
        supplemental_lock_sha256=sha256(output / "supplemental_pretest_lock.json"),
        artifact_sha256=hashes,
        disclosure=DISCLOSURE,
    )
    write_json(receipt_path, receipt)
    return receipt


def report(cohort, original, output, plan, review_path):
    output = output_directory(original, output)
    validate_supplement(cohort, original, output, plan, review_path)
    receipt_path = output / "predictions/receipt.json"
    receipt = json.loads(receipt_path.read_text())
    if receipt["supplemental_lock_sha256"] != sha256(output / "supplemental_pretest_lock.json"):
        raise ValueError("Prediction lock mismatch")
    for name, expected in receipt["artifact_sha256"].items():
        if sha256(output / name) != expected:
            raise ValueError("Prediction artifact changed before report")
    identity = json.loads((output / "predictions/test_index.json").read_text())
    y = np.asarray(identity["labels"])
    counts = bootstrap_counts(y, identity["centers"], BOOTSTRAP_REPEATS, BOOTSTRAP_SEED)
    summary, subsets, deltas = [], [], []
    for method in (*METHOD_SEEDS, "E1"):
        with np.load(output / "predictions" / f"{method}.npz", allow_pickle=False) as data:
            distributions, points = {}, {}
            for loss in ("balanced", "unweighted") if method != "E1" else ("unweighted",):
                p = data[loss]
                cutoffs = data["thresholds" if loss == "balanced" else "original_thresholds"]
                per_seed = np.array([mean_missing_auc(y, v) for v in p])
                distributions[loss] = bootstrap_predictions(y, p, counts)
                points[loss] = dict(
                    mean_missing_auroc=float(per_seed.mean()),
                    full_auroc=float(np.mean([binary_metrics(y, v[:, 6])["auroc"] for v in p])),
                    macro7_auroc=float(
                        np.mean(
                            [[binary_metrics(y, v[:, j])["auroc"] for j in range(7)] for v in p]
                        )
                    ),
                )
                summary.append(
                    dict(
                        method=method,
                        loss=loss,
                        seeds=data["seeds"].tolist(),
                        mean_missing_auroc=points[loss]["mean_missing_auroc"],
                        mean_missing_auroc_ci95=confidence_interval(
                            distributions[loss]["mean_missing_auroc"]
                        ),
                        seed_sd=float(per_seed.std(ddof=1)) if len(p) > 1 else 0.0,
                        full_auroc=points[loss]["full_auroc"],
                        macro7_auroc=points[loss]["macro7_auroc"],
                    )
                )
                for j, name in enumerate(SUBSET_NAMES):
                    metrics = [
                        binary_metrics(y, v[:, j], cutoff)
                        for v, cutoff in zip(p, cutoffs, strict=True)
                    ]
                    subsets.append(
                        dict(
                            method=method,
                            loss=loss,
                            available_set=name,
                            **{
                                key: float(np.mean([m[key] for m in metrics])) for key in metrics[0]
                            },
                            auroc_ci95=json.dumps(
                                confidence_interval(distributions[loss]["subset_auroc"][:, j])
                            ),
                            auprc_ci95=json.dumps(
                                confidence_interval(distributions[loss]["subset_auprc"][:, j])
                            ),
                        )
                    )
            if method != "E1":
                for key in ("mean_missing_auroc", "full_auroc", "macro7_auroc"):
                    interval = confidence_interval(
                        distributions["balanced"][key] - distributions["unweighted"][key]
                    )
                    deltas.append(
                        dict(
                            method=method,
                            metric=key,
                            balanced_minus_unweighted=points["balanced"][key]
                            - points["unweighted"][key],
                            ci95_low=interval[0],
                            ci95_high=interval[1],
                            bootstrap_repeats=BOOTSTRAP_REPEATS,
                        )
                    )
    write_json(
        output / "summary.json",
        dict(
            disclosure=DISCLOSURE,
            methods=summary,
            prediction_receipt_sha256=sha256(receipt_path),
            bootstrap_repeats=BOOTSTRAP_REPEATS,
            resampling="paired patients within label/center strata, all seeds/subsets together",
            seed_summary="mean of fit-specific metrics; no seed-prediction ensemble",
            E1_scope="frozen unweighted contextual reference; no balanced E1 fit",
        ),
    )
    write_csv(output / "subset_metrics.csv", subsets)
    write_csv(output / "paired_deltas.csv", deltas)
    lines = [
        "# Balanced-loss supplemental analysis",
        "",
        DISCLOSURE,
        "",
        "Frozen original RAW/GPA/GCPA maps; newly fitted balanced shared logistic heads. "
        "E1 is a frozen unweighted contextual reference. Thresholds/C use validation only.",
        "",
        "| Method | Loss | Mean-Missing AUROC | 95% patient CI |",
        "|---|---|---:|---|",
    ]
    for item in summary:
        low, high = item["mean_missing_auroc_ci95"]
        lines.append(
            f"| {item['method']} | {item['loss']} | {item['mean_missing_auroc']:.4f} | [{low:.4f}, {high:.4f}] |"
        )
    lines += [
        "",
        "Paired deltas use observed mean fit-metric differences, with 5000 shared "
        "label/center-stratified patient resamples. Primary models/comparisons remain unchanged.",
    ]
    (output / "report.md").write_text("\n".join(lines) + "\n")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True, choices=("select", "evaluate", "report"))
    parser.add_argument("--review-json", type=Path, required=True)
    parser.add_argument("--original-dir", type=Path, default=ROOT / "outputs/experiments")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--features-dir", type=Path)
    parser.add_argument("--plan", type=Path, default=ROOT / "docs/experiment_plan.md")
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    cohort = load_cohort(args.features_dir)
    output = output_directory(args.original_dir, args.output_dir)
    with threadpool_limits(args.threads):
        globals()[args.stage](cohort, args.original_dir, output, args.plan, args.review_json)


if __name__ == "__main__":
    main()
