"""Compare availability directions with identical patients and repeated source anchors."""

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from medicalprohrust.experiments.alignment import Alignment
from medicalprohrust.experiments.classical import logistic
from scripts.prepare_picai import write_json
from scripts.run_picai_article_evidence import estimates, load_data
from scripts.run_picai_center_adaptation import projected
from scripts.run_picai_t2_encoder_swap import orthogonal_predict
from scripts.run_picai_t2_selection import digest


def scores_for_map(available, head_space, hbv, pairs, test, head):
    reference = np.stack((head_space[pairs], hbv), axis=1)
    gpa = Alignment("GPA", standardize=False).fit(reference)
    shared = gpa.transform(reference).mean(axis=1)
    return {
        "gpa": head.decision_function(
            orthogonal_predict(available[pairs], shared, available[test]) @ gpa.rotations_[0].T
        ),
        "pair": head.decision_function(
            orthogonal_predict(available[pairs], head_space[pairs], available[test])
        ),
        "ridge": head.decision_function(
            Ridge(alpha=1).fit(available[pairs], head_space[pairs]).predict(available[test])
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("output", "adaptation", "context", "validation", "holdout", "previous"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    args = parser.parse_args()
    protocol = args.adaptation / "protocol.json"
    plan = json.loads(protocol.read_text())
    records, features, _, _ = load_data(args, plan)
    ids = np.array([r["case"] for r in records])
    centers = np.array([r["center"] for r in records])
    splits = np.array([r["split"] for r in records])
    y = np.array([int(r["label"]) for r in records])
    if len({r["patient"] for r in records}) != len(records) or sum(splits == "test") != 295:
        raise ValueError("Unexpected or overlapping cohort")
    lookup = {case: i for i, case in enumerate(ids)}
    archive = args.output / "alignment_robustness_predictions.npz"
    directions = ("adc_on_t2_head", "t2_on_adc_head")
    metrics = {direction: {} for direction in directions}
    repeat_metrics = {direction: {} for direction in directions}
    stored = {}
    rng = np.random.default_rng(20261231)
    permutations = {site: rng.permutation(5000) for site in sorted(plan["sites"])}
    with np.load(archive, allow_pickle=False) as previous, threadpool_limits(limits=2):
        for site in sorted(plan["sites"]):
            train = (centers != site) & (splits == "train")
            test = np.flatnonzero((centers == site) & (splits == "test"))
            if not np.array_equal(ids[test], previous[f"{site}_cases"]):
                raise ValueError("Patient order differs from locked anchor comparisons")
            draws = np.array([[lookup[key] for key in row] for row in previous[f"{site}_pairs"]])
            if draws.shape != (30, 20) or not train[draws].all():
                raise ValueError("Unexpected source pairs")
            hbv_draws = [
                projected(features["hbv"][pairs], np.arange(len(pairs))) for pairs in draws
            ]
            t2, adc = (projected(features[key], train) for key in ("t2w", "adc"))
            stored[f"{site}_cases"] = ids[test]
            stored[f"{site}_pairs"] = ids[draws]
            for direction, available, head_space in zip(directions, (adc, t2), (t2, adc)):
                head = logistic(0.01).fit(head_space[train], y[train])
                native = logistic(0.01).fit(available[train], y[train])
                scores = {
                    "raw": [head.decision_function(available[test])],
                    "native": [native.decision_function(available[test])],
                    "gpa": [],
                    "pair": [],
                    "ridge": [],
                }
                for pairs, hbv in zip(draws, hbv_draws):
                    mapped = scores_for_map(available, head_space, hbv, pairs, test, head)
                    for key, values in mapped.items():
                        scores[key].append(values)
                metrics[direction][site] = estimates(
                    scores, test, y, centers, np.ones(len(test), bool)
                )
                repeat_metrics[direction][site] = {
                    key: np.array([roc_auc_score(y[test], row) for row in values])
                    for key, values in scores.items()
                }
                stored.update(
                    {
                        f"{site}__{direction}__{key}": np.stack(value)
                        for key, value in scores.items()
                    }
                )
    results = {}
    for direction, sites in metrics.items():
        means = {k: float(np.mean([m[0][k] for m in sites.values()])) for k in scores}
        contrasts = {}
        for baseline in ("raw", "pair"):
            bootstrap = np.mean(
                [
                    (draws["gpa"] - draws[baseline])[permutations[site]]
                    for site, (_, draws) in sites.items()
                ],
                axis=0,
            )
            contrasts[baseline] = {
                "delta": means["gpa"] - means[baseline],
                "adjusted_ci": np.quantile(bootstrap, [0.00625, 0.99375]).tolist(),
                "repeats_with_higher_auroc": int(
                    np.count_nonzero(
                        np.mean(
                            [
                                values["gpa"] - values[baseline]
                                for values in repeat_metrics[direction].values()
                            ],
                            axis=0,
                        )
                        > 0
                    )
                ),
            }
        results[direction] = {
            "macro_auroc": means,
            "contrasts": contrasts,
            "site_auroc": {k: v[0] for k, v in sites.items()},
        }
    write_json(
        args.output / "bidirectional_transfer.json",
        {
            "patients": 295,
            "repeats": 30,
            "directions": results,
            "protocol_sha256": digest(Path("docs/picai_bidirectional_transfer_protocol.md")),
        },
    )
    np.savez_compressed(args.output / "bidirectional_transfer_predictions.npz", **stored)


if __name__ == "__main__":
    main()
