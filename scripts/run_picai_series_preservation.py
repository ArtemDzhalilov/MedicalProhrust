"""Patient-paired sensitivity comparison at the same false-alert budget."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from medicalprohrust.experiments.alignment import Alignment
from medicalprohrust.experiments.classical import logistic
from medicalprohrust.experiments.metrics import bootstrap_counts
from scripts.prepare_picai import write_json
from scripts.run_picai_article_evidence import load_data
from scripts.run_picai_t2_selection import digest

SEED = 20261224
MARGIN = 0.05


def fixed_budget(scores, labels, weights, budget):
    order = np.argsort(-scores, kind="stable")
    groups = np.r_[0, np.flatnonzero(np.diff(scores[order])) + 1]
    positive = np.add.reduceat(weights[:, order] * labels[order], groups, axis=1)
    negative = np.add.reduceat(weights[:, order] * (1 - labels[order]), groups, axis=1)
    remaining = budget - (negative.cumsum(axis=1) - negative)
    allowance = np.divide(
        remaining, negative, out=np.zeros_like(remaining, dtype=float), where=negative > 0
    )
    allowance[negative == 0] = remaining[negative == 0] >= 0
    return (positive * allowance.clip(0, 1)).sum(axis=1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("output", "adaptation", "context", "validation", "holdout", "previous", "hbv"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    args = parser.parse_args()
    protocol_path = Path("docs/picai_series_preservation_protocol.md")
    plan = json.loads((args.adaptation / "protocol.json").read_text())
    records, features, _, _ = load_data(args, plan)
    case = np.array([r["case"] for r in records])
    patient = np.array([r["patient"] for r in records])
    site = np.array([r["center"] for r in records])
    split = np.array([r["split"] for r in records])
    labels = np.array([int(r["label"]) for r in records])
    if len(set(patient)) != len(patient) or sum(split == "test") != 295:
        raise ValueError("Unexpected or overlapping patient cohort")
    for idx in np.flatnonzero(split == "test"):
        features["hbv"][idx] = np.load(args.hbv / f"{case[idx]}_hbv.npy", allow_pickle=False)
    complete = np.stack([features[key] for key in ("t2w", "adc", "hbv")], axis=1)
    torch.set_num_threads(2)
    totals = {"full": np.zeros(20001), "reduced": np.zeros(20001)}
    saved, details = {}, {}
    with threadpool_limits(limits=2):
        for i, center in enumerate(plan["sites"]):
            train = (site != center) & (split == "train") & np.isfinite(complete).all(axis=(1, 2))
            test = (site == center) & (split == "test")
            if not np.isfinite(complete[test]).all():
                raise ValueError(f"{center}: incomplete test inputs")
            align = Alignment("GCPA", seed=11, pca_dim=8).fit(complete[train])
            train_vectors = align.transform(complete[train])
            test_vectors = align.transform(complete[test])
            hidden = complete[test].copy()
            hidden[:, 2] = 0
            reduced = align.transform(hidden)[:, :2].mean(axis=1)
            if not np.allclose(reduced, test_vectors[:, :2].mean(axis=1), atol=1e-7):
                raise ValueError("Reduced predictors depend on HBV")
            head = logistic(0.01).fit(
                np.concatenate((train_vectors.mean(axis=1), train_vectors[:, :2].mean(axis=1))),
                np.tile(labels[train], 2),
                sample_weight=np.full(2 * train.sum(), 0.5),
            )
            scores = {
                "full": head.decision_function(test_vectors.mean(axis=1)),
                "reduced": head.decision_function(reduced),
            }
            y = labels[test]
            budget = int((y == 0).sum() * 0.2)
            weights = np.vstack(
                (np.ones(len(y), dtype=int), bootstrap_counts(y, site[test], 20000, SEED + i))
            )
            details[center] = dict(
                train=int(train.sum()), test=len(y), positive=int(y.sum()), false_alerts=budget
            )
            for name, score in scores.items():
                estimates = fixed_budget(score, y, weights, budget)
                totals[name] += estimates
                details[center][f"{name}_true_positives"] = float(estimates[0])
                saved[f"{center}_{name}"] = score
            saved[f"{center}_cases"] = case[test]
            saved[f"{center}_labels"] = y
            saved[f"{center}_train"] = case[train]
    positive = sum(row["positive"] for row in details.values())
    diff = (totals["reduced"] - totals["full"]) / positive
    interval = np.quantile(diff[1:], [0.025, 0.975])
    write_json(
        args.output / "series_preservation.json",
        dict(
            test=295,
            positive=positive,
            margin=MARGIN,
            false_alerts=sum(v["false_alerts"] for v in details.values()),
            sensitivity={key: value[0] / positive for key, value in totals.items()},
            true_positives={key: value[0] for key, value in totals.items()},
            reduced_minus_full=float(diff[0]),
            paired_95_ci=interval.tolist(),
            noninferior_at_margin=bool(interval[0] > -MARGIN),
            centers=details,
            protocol_sha256=digest(protocol_path),
        ),
    )
    np.savez_compressed(args.output / "series_preservation_predictions.npz", **saved)


if __name__ == "__main__":
    main()
