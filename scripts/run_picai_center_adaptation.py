"""Evaluate label-free local alignment and a same-center broken-pair control."""

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from medicalprohrust.experiments.alignment import Alignment
from medicalprohrust.experiments.classical import logistic, scale_fit, scale_transform
from medicalprohrust.experiments.metrics import (
    bootstrap_counts,
    locked_threshold,
    weighted_rank_metrics,
)
from scripts.prepare_picai import write_csv, write_json
from scripts.prepare_picai_center_adaptation import SEED
from scripts.run_picai_t2_encoder_swap import orthogonal_predict
from scripts.run_picai_t2_selection import digest

D = 8
METHODS = (
    "source_gpa",
    "local_recenter",
    "local_gpa",
    "local_pairwise",
    "local_ridge",
    "local_two_routes",
    "local_shuffled",
    "source_supervised_adc",
    "selected_simple",
)


def projected(features, source):
    scale = scale_fit(features[source])
    z = scale_transform(features, scale)
    return PCA(n_components=D, whiten=True, svd_solver="full").fit(z[source]).transform(z)


def read_features(args, protocol):
    records = protocol["development"] + protocol["test"]
    pool = set().union(*map(set, protocol["pools"].values()))
    x = {"t2w": [], "adc": [], "hbv": []}
    for r in records:
        case, split = r["case"], r["split"]
        if split == "train":
            path, key = args.context / "features" / f"{case}.npz", "context"
        elif split == "val":
            path, key = args.validation / "validation_features" / f"{case}.npz", "features"
        else:
            path, key = args.holdout / "test_features" / f"{case}.npz", "features"
        with np.load(path, allow_pickle=False) as data:
            x["t2w"].append(data[key] if split == "train" else data[key][1])
        x["adc"].append(np.load(args.output / "features" / f"{case}_adc.npy", allow_pickle=False))
        x["hbv"].append(
            np.load(args.output / "features" / f"{case}_hbv.npy", allow_pickle=False)
            if case in pool
            else np.full(384, np.nan)
        )
    return records, {key: np.stack(values) for key, values in x.items()}


def same_patient_top1(query, candidates):
    query = query / np.maximum(np.linalg.norm(query, axis=1, keepdims=True), 1e-12)
    candidates = candidates / np.maximum(np.linalg.norm(candidates, axis=1, keepdims=True), 1e-12)
    nearest = np.argmax(query @ candidates.T, axis=1)
    return (nearest == np.arange(len(query))).astype(float)


def derangement(n, rng):
    permutation = rng.permutation(n)
    while np.any(permutation == np.arange(n)):
        permutation = rng.permutation(n)
    return permutation


def center_predictions(records, features, plan, center, rng):
    cases = {r["case"]: i for i, r in enumerate(records)}
    centers = np.array([r["center"] for r in records])
    splits = np.array([r["split"] for r in records])
    labels = np.array([int(r["label"]) for r in records])
    source_train = (centers != center) & (splits == "train")
    source_val = (centers != center) & (splits == "val")
    test = np.flatnonzero((centers == center) & (splits == "test"))
    source_pool = np.array(
        [
            cases[case]
            for site in plan["sites"]
            if site != center
            for case in plan["pools"][site]
            if source_train[cases[case]]
        ]
    )
    if len(source_pool) < 20:
        raise ValueError(f"{center}: fewer than 20 source-only aligned examinations")
    t2, adc = (projected(features[key], source_train) for key in ("t2w", "adc"))
    hbv = np.full((len(records), D), np.nan)
    available = np.isfinite(features["hbv"]).all(axis=1)
    hbv[available] = projected(
        features["hbv"][available], np.isin(np.flatnonzero(available), source_pool)
    )
    old = np.stack((t2, hbv), axis=1)
    universe = Alignment("GPA", standardize=False).fit(old[source_pool])
    to_t2 = universe.rotations_[0].T
    head = logistic(0.01).fit(t2[source_train], labels[source_train])
    adc_head = logistic(0.01).fit(adc[source_train], labels[source_train])

    def common_map(anchor, x, order=None):
        target = universe.transform(old[anchor]).mean(axis=1)
        source = adc[anchor] if order is None else adc[anchor][order]
        return orthogonal_predict(source, target, x) @ to_t2

    def pairwise(anchor, x):
        return orthogonal_predict(adc[anchor], t2[anchor], x)

    def ridge(anchor, x):
        return Ridge(alpha=1.0).fit(adc[anchor], t2[anchor]).predict(x)

    def two_routes(anchor, x):
        via_hbv = orthogonal_predict(adc[anchor], hbv[anchor], x)
        via_hbv = orthogonal_predict(hbv[anchor], t2[anchor], via_hbv)
        return 0.5 * (pairwise(anchor, x) + via_hbv)

    def score(x):
        return head.predict_proba(x)[:, 1]

    # Fixed source-only models select the simple comparator and operating points.
    source_maps = dict(
        source_gpa=score(common_map(source_pool, adc[source_val])),
        local_pairwise=score(pairwise(source_pool, adc[source_val])),
        local_ridge=score(ridge(source_pool, adc[source_val])),
        local_two_routes=score(two_routes(source_pool, adc[source_val])),
        source_supervised_adc=adc_head.predict_proba(adc[source_val])[:, 1],
    )
    selector = max(
        ("local_pairwise", "local_ridge"),
        key=lambda m: roc_auc_score(labels[source_val], source_maps[m]),
    )
    thresholds = {
        m: locked_threshold(labels[source_val], p, sensitivity=0.90) for m, p in source_maps.items()
    }
    for key in ("local_recenter", "local_gpa", "local_shuffled"):
        thresholds[key] = thresholds["source_gpa"]
    thresholds["selected_simple"] = thresholds[selector]

    mapped_source = common_map(source_pool, adc[test])
    fixed = dict(
        source_gpa=score(mapped_source),
        source_supervised_adc=adc_head.predict_proba(adc[test])[:, 1],
    )
    predictions = {key: [] for key in METHODS}
    retrieval = {"correct": [], "shuffled": []}
    source_mean, source_sd = scale_fit(adc[source_pool])
    shuffle_rows = []
    for trial, draw in enumerate(plan["local_draws"][center], 1):
        anchor = np.array([cases[k] for k in draw])
        order = derangement(len(anchor), rng)
        shuffle_rows.append(
            dict(
                center=center,
                trial=trial,
                original=" ".join(draw),
                permuted=" ".join(draw[i] for i in order),
            )
        )
        correct = common_map(anchor, adc[test])
        shuffled = common_map(anchor, adc[test], order)
        local_scaled = scale_transform(adc[test], scale_fit(adc[anchor])) * source_sd + source_mean
        scores = dict(
            **fixed,
            local_recenter=score(common_map(source_pool, local_scaled)),
            local_gpa=score(correct),
            local_pairwise=score(pairwise(anchor, adc[test])),
            local_ridge=score(ridge(anchor, adc[test])),
            local_two_routes=score(two_routes(anchor, adc[test])),
            local_shuffled=score(shuffled),
        )
        scores["selected_simple"] = scores[selector]
        for key in METHODS:
            predictions[key].append(scores[key])
        retrieval["correct"].append(same_patient_top1(t2[test], correct))
        retrieval["shuffled"].append(same_patient_top1(t2[test], shuffled))

    settings = dict(
        source_train=int(source_train.sum()),
        source_validation=int(source_val.sum()),
        source_validation_positive=int(labels[source_val].sum()),
        source_pairs=len(source_pool),
        selected_simple=selector,
        thresholds=thresholds,
    )
    return test, predictions, retrieval, shuffle_rows, settings


def center_summary(records, indices, predictions, retrieval, settings):
    y = np.array([int(records[i]["label"]) for i in indices], dtype=bool)
    weights = bootstrap_counts(y.astype(int), [records[i]["center"] for i in indices], 5000, SEED)
    values, draws = {}, {}
    for key, p in predictions.items():
        p = np.stack(p)
        decisions = p >= settings["thresholds"][key]
        auc = np.array([roc_auc_score(y, row) for row in p])
        tp = decisions[:, y].sum(1)
        fp = decisions[:, ~y].sum(1)
        values[key] = dict(
            auroc=float(auc.mean()),
            auroc_sd_over_anchor_draws=float(auc.std(ddof=1)),
            sensitivity=float(tp.mean() / y.sum()),
            specificity=float(1 - fp.mean() / (~y).sum()),
            mean_false_negatives=float(y.sum() - tp.mean()),
            mean_false_positives=float(fp.mean()),
            first_trial_false_negatives=int(y.sum() - tp[0]),
            first_trial_false_positives=int(fp[0]),
        )
        draws[key] = np.mean(
            [weighted_rank_metrics(y.astype(int), row, weights)[0] for row in p], axis=0
        )
    retrieval_score = {k: float(np.mean(v)) for k, v in retrieval.items()}
    retrieval_delta = np.mean(retrieval["correct"], axis=0) - np.mean(retrieval["shuffled"], axis=0)
    draws["retrieval_delta"] = weights @ retrieval_delta / len(y)

    return dict(
        patients=len(indices),
        positive=int(y.sum()),
        settings=settings,
        methods=values,
        patient_retrieval_top1=retrieval_score,
    ), draws


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("output", "context", "validation", "holdout"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    protocol_path = args.output / "protocol.json"
    plan = json.loads(protocol_path.read_text())
    write_json(
        args.output / "analysis_lock.json",
        dict(
            code_sha256=digest(Path(__file__)),
            protocol_sha256=digest(protocol_path),
            dimensions=D,
            logistic_C=0.01,
            ridge_alpha=1.0,
            permutation="within target center, no fixed points",
            source_fit="old GPA and source-only reference fit on pooled source training patients",
            comparator_selection="higher validation AUROC for source-fitted pairwise or Ridge",
            inference_features="ADC-only, single-series geometric levels and adjacent triplets",
        ),
    )
    records, features = read_features(args, plan)
    rng = np.random.default_rng(SEED + 1)
    by_center, bootstrap, permutations = {}, {}, []
    payload, patient_index = {}, []
    with threadpool_limits(limits=2):
        for center in plan["sites"]:
            ids, pred, retrieval, shuffled, settings = center_predictions(
                records, features, plan, center, rng
            )
            summary, draws = center_summary(records, ids, pred, retrieval, settings)
            summary["primary_contrast"] = dict(
                difference=summary["methods"]["local_gpa"]["auroc"]
                - summary["methods"]["selected_simple"]["auroc"],
                paired_95_ci=np.quantile(
                    draws["local_gpa"] - draws["selected_simple"], [0.025, 0.975]
                ).tolist(),
            )
            by_center[center], bootstrap[center] = summary, draws
            permutations.extend(shuffled)
            patient_index.extend(dict(**records[row], array_column=j) for j, row in enumerate(ids))
            payload.update({f"{center}_{k}": np.stack(v) for k, v in pred.items()})
            payload.update({f"{center}_retrieval_{k}": np.stack(v) for k, v in retrieval.items()})
            print(
                f"Finished {center}: {summary['patients']} patients, comparator {settings['selected_simple']}",
                flush=True,
            )

    macro = {
        m: float(np.mean([s["methods"][m]["auroc"] for s in by_center.values()])) for m in METHODS
    }
    contrasts = {}
    for key in (
        "selected_simple",
        "source_gpa",
        "local_recenter",
        "local_shuffled",
        "local_two_routes",
    ):
        differences = np.stack([d["local_gpa"] - d[key] for d in bootstrap.values()])
        # Independent resampling across centers; draws remain paired across methods.
        mixed = np.stack([row[rng.permutation(len(row))] for row in differences]).mean(axis=0)
        contrasts[f"local_gpa_minus_{key}"] = dict(
            difference=macro["local_gpa"] - macro[key],
            paired_95_ci=np.quantile(mixed, [0.025, 0.975]).tolist(),
        )
    retrieval_draws = np.stack(
        [
            d["retrieval_delta"][rng.permutation(len(d["retrieval_delta"]))]
            for d in bootstrap.values()
        ]
    ).mean(axis=0)
    retrieval_effect = dict(
        difference=float(
            np.mean(
                [
                    r["patient_retrieval_top1"]["correct"] - r["patient_retrieval_top1"]["shuffled"]
                    for r in by_center.values()
                ]
            )
        ),
        paired_95_ci_fixed_gallery=np.quantile(retrieval_draws, [0.025, 0.975]).tolist(),
    )
    np.savez_compressed(args.output / "test_predictions.npz", **payload)
    write_csv(args.output / "test_predictions_index.csv", patient_index)
    write_csv(args.output / "shuffled_anchor_pairs.csv", permutations)
    write_json(
        args.output / "summary.json",
        dict(
            test_patients=sum(row["patients"] for row in by_center.values()),
            positive=sum(row["positive"] for row in by_center.values()),
            by_center=by_center,
            macro_auroc=macro,
            macro_retrieval_contrast=retrieval_effect,
            macro_contrasts=contrasts,
            macro_top1={
                k: float(np.mean([s["patient_retrieval_top1"][k] for s in by_center.values()]))
                for k in ("correct", "shuffled")
            },
            test_scope="internal reused PI-CAI centers; uncertainty conditional on frozen anchor draws",
        ),
    )


if __name__ == "__main__":
    main()
