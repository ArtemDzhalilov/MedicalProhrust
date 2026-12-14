"""Measure equal-sensitivity performance over repeated matched anchor sets."""

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits

from medicalprohrust.experiments.alignment import Alignment
from medicalprohrust.experiments.classical import logistic
from medicalprohrust.experiments.metrics import bootstrap_counts
from scripts.prepare_picai import write_json
from scripts.run_picai_article_evidence import load_data
from scripts.run_picai_center_adaptation import projected
from scripts.run_picai_high_sensitivity import allocate, required_false_alerts
from scripts.run_picai_t2_encoder_swap import orthogonal_predict
from scripts.run_picai_t2_selection import digest


def diverse_pairs(features, candidates, budget):
    """Greedily maximize the regularized log-determinant gain."""
    candidates = np.asarray(candidates)
    vectors = features[candidates]
    information = np.eye(vectors.shape[1])
    remaining = np.ones(len(candidates), dtype=bool)
    selected = []
    for _ in range(budget):
        leverage = (vectors * np.linalg.solve(information, vectors.T).T).sum(axis=1)
        best = np.argmax(np.where(remaining, leverage, -np.inf))
        remaining[best] = False
        information += np.outer(vectors[best], vectors[best])
        selected.append(candidates[best])
    return np.array(selected)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("output", "adaptation", "context", "validation", "holdout", "previous"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    parser.add_argument("--anchor-coverage", action="store_true")
    args = parser.parse_args()
    plan = json.loads((args.adaptation / "protocol.json").read_text())
    records, features, _, _ = load_data(args, plan)
    ids = np.array([r["case"] for r in records])
    center = np.array([r["center"] for r in records])
    split = np.array([r["split"] for r in records])
    y = np.array([int(r["label"]) for r in records])
    if (
        len({r["patient"] for r in records}) != len(records)
        or sum(split == "test") != 295
        or y[split == "test"].sum() != 90
    ):
        raise ValueError("Unexpected or overlapping cohort")
    methods = ("gpa", "pair", "ridge")
    pool = np.isin(ids, sorted(set().union(*map(set, plan["pools"].values()))))
    sites = sorted(plan["sites"])
    quotas = allocate(
        72, np.array([y[(split == "test") & (center == site)].sum() for site in sites])
    )
    rng = np.random.default_rng(20261228)
    totals = {k: np.zeros(5001) for k in methods}
    coverage_totals = {k: np.zeros(5001) for k in methods}
    per_repeat = {k: np.zeros(30) for k in methods}
    details, predictions = {}, {}
    with threadpool_limits(limits=2):
        for i, (site, quota) in enumerate(zip(sites, quotas)):
            train = (center != site) & (split == "train")
            test = (center == site) & (split == "test")
            t2, adc = (projected(features[name], train) for name in ("t2w", "adc"))
            head = logistic(0.01).fit(t2[train], y[train])
            labels = y[test]
            weights = np.vstack(
                (
                    np.ones(len(labels), dtype=int),
                    bootstrap_counts(labels, center[test], 5000, 20261229 + i),
                )
            )
            orders = np.array(
                [rng.choice(np.flatnonzero(train & pool), 20, replace=False) for _ in range(30)]
            )
            if args.anchor_coverage:
                diverse = diverse_pairs(
                    np.column_stack((t2, adc)), np.flatnonzero(train & pool), 20
                )
                orders = np.vstack((orders, diverse))
            predictions[f"{site}_cases"] = ids[test]
            predictions[f"{site}_pairs"] = ids[orders]
            estimates = {k: [] for k in methods}
            scores = {k: [] for k in methods}
            for pairs in orders:
                hbv = projected(features["hbv"][pairs], np.arange(len(pairs)))
                old = np.stack((t2[pairs], hbv), axis=1)
                gpa = Alignment("GPA", standardize=False).fit(old)
                common = gpa.transform(old).mean(axis=1)
                mapped = {
                    "gpa": orthogonal_predict(adc[pairs], common, adc[test]) @ gpa.rotations_[0].T,
                    "pair": orthogonal_predict(adc[pairs], t2[pairs], adc[test]),
                    "ridge": Ridge(alpha=1).fit(adc[pairs], t2[pairs]).predict(adc[test]),
                }
                for key, x in mapped.items():
                    p = head.decision_function(x)
                    scores[key].append(p)
                    estimates[key].append(required_false_alerts(p, labels, weights, quota))
            details[site] = {"true_positives": int(quota)}
            for key, values in estimates.items():
                values = np.stack(values)
                if args.anchor_coverage:
                    coverage_totals[key] += values[-1]
                    values = values[:-1]
                totals[key] += values.mean(axis=0)
                per_repeat[key] += values[:, 0]
                details[site][key] = float(values[:, 0].mean())
                predictions[f"{site}_{key}"] = np.stack(scores[key])
    contrasts = {}
    for key in ("pair", "ridge"):
        difference = totals["gpa"] - totals[key]
        repeat_difference = per_repeat["gpa"] - per_repeat[key]
        contrasts[key] = {
            "difference": float(difference[0]),
            "adjusted_ci": np.quantile(difference[1:], [0.0125, 0.9875]).tolist(),
            "range_over_anchor_sets": [
                float(repeat_difference.min()),
                float(repeat_difference.max()),
            ],
            "repeats_with_fewer_alerts": int(sum(repeat_difference < 0)),
        }
    if args.anchor_coverage:
        diff = coverage_totals["gpa"] - totals["gpa"]
        write_json(
            args.output / "anchor_coverage.json",
            {
                "patients": 295,
                "true_positives": 72,
                "negative": 205,
                "coverage_false_alerts": {k: float(v[0]) for k, v in coverage_totals.items()},
                "random_mean_false_alerts": {k: float(v[0]) for k, v in totals.items()},
                "coverage_minus_random_gpa": float(diff[0]),
                "ci95": np.quantile(diff[1:], [0.025, 0.975]).tolist(),
                "protocol_sha256": digest(Path("docs/picai_anchor_coverage_protocol.md")),
            },
        )
        np.savez_compressed(args.output / "anchor_coverage_predictions.npz", **predictions)
        return
    write_json(
        args.output / "alignment_robustness.json",
        {
            "patients": 295,
            "true_positives": 72,
            "negative": 205,
            "repeats": 30,
            "mean_false_alerts": {k: float(v[0]) for k, v in totals.items()},
            "contrasts": contrasts,
            "centers": details,
            "protocol_sha256": digest(Path("docs/picai_alignment_robustness_protocol.md")),
        },
    )
    np.savez_compressed(args.output / "alignment_robustness_predictions.npz", **predictions)


if __name__ == "__main__":
    main()
