"""Reevaluate the saved paired comparisons at exactly 80% and 90% sensitivity."""

import argparse
import json
from pathlib import Path

import numpy as np

from medicalprohrust.experiments.metrics import bootstrap_counts
from scripts.prepare_picai import write_json
from scripts.run_picai_t2_selection import digest

SEED = 20261225


def required_false_alerts(scores, labels, weights, quota):
    """Minimum false alerts at the requested true-positive count."""
    order = np.argsort(-scores, kind="stable")
    starts = np.r_[0, np.flatnonzero(np.diff(scores[order])) + 1]
    tp = np.add.reduceat(weights[:, order] * labels[order], starts, axis=1)
    fp = np.add.reduceat(weights[:, order] * (1 - labels[order]), starts, axis=1)
    cum_tp, cum_fp = tp.cumsum(axis=1), fp.cumsum(axis=1)
    rows = np.arange(len(weights))
    group = np.argmax(cum_tp >= quota, axis=1)
    if np.any(cum_tp[rows, group] < quota):
        raise ValueError("Unattainable true-positive quota")
    crossings = (rows, group)
    fraction = (quota - cum_tp[crossings] + tp[crossings]) / tp[crossings]
    return cum_fp[crossings] - fp[crossings] * (1 - fraction)


def allocate(total, positives):
    whole, residual = np.divmod(total * positives, positives.sum())
    order = np.argsort(-residual, kind="stable")
    whole[order[: total - whole.sum()]] += 1
    return whole


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    protocol = Path("docs/picai_high_sensitivity_protocol.md")
    predictions = args.output / "series_preservation_predictions.npz"
    reference = json.loads((args.output / "series_preservation.json").read_text())
    centers = sorted(reference["centers"])
    positives = np.array([reference["centers"][site]["positive"] for site in centers])
    summary = {}
    seen = set()
    with np.load(predictions, allow_pickle=False) as archive:
        for i, site in enumerate(centers):
            ids = archive[f"{site}_cases"]
            labels = archive[f"{site}_labels"]
            if (
                np.unique(ids).size != len(ids)
                or seen.intersection(ids)
                or sum(labels) != positives[i]
                or len(ids) != reference["centers"][site]["test"]
            ):
                raise ValueError("Saved cohort differs from the original comparison")
            seen.update(ids)
        if len(seen) != 295 or positives.sum() != 90:
            raise ValueError("Unexpected cohort size")
        for sensitivity, total in ((80, 72), (90, 81)):
            quotas = allocate(total, positives)
            counts = {key: np.zeros(20001) for key in ("full", "reduced")}
            details = {}
            for i, (site, quota) in enumerate(zip(centers, quotas)):
                y = archive[f"{site}_labels"]
                weights = np.vstack(
                    (
                        np.ones(len(y), dtype=int),
                        bootstrap_counts(y, np.repeat(site, len(y)), 20000, SEED + i),
                    )
                )
                details[site] = {"true_positives": int(quota), "negative": int((y == 0).sum())}
                for key in counts:
                    estimate = required_false_alerts(archive[f"{site}_{key}"], y, weights, quota)
                    counts[key] += estimate
                    details[site][key] = float(estimate[0])
            deltas = counts["reduced"] - counts["full"]
            summary[sensitivity] = {
                "true_positives": total,
                "false_alerts": {key: float(values[0]) for key, values in counts.items()},
                "reduced_minus_full": float(deltas[0]),
                "paired_95_ci": np.quantile(deltas[1:], [0.025, 0.975]).tolist(),
                "centers": details,
            }
    write_json(
        args.output / "high_sensitivity.json",
        {
            "patients": 295,
            "positive": 90,
            "negative": 205,
            "operating_points": summary,
            "protocol_sha256": digest(protocol),
            "predictions_sha256": digest(predictions),
        },
    )


if __name__ == "__main__":
    main()
