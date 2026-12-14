"""Evaluate source-supervised joint T2/ADC training at fixed test sensitivity."""

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.preprocessing import StandardScaler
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


def joint_head(t2, mapped_adc, labels):
    return logistic(0.01).fit(
        np.concatenate((t2, mapped_adc)),
        np.tile(labels, 2),
        sample_weight=np.full(2 * len(labels), 0.5),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("output", "adaptation", "context", "validation", "holdout", "previous"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    args = parser.parse_args()
    plan = json.loads((args.adaptation / "protocol.json").read_text())
    records, features, _, _ = load_data(args, plan)
    ids = np.array([r["case"] for r in records])
    centers = np.array([r["center"] for r in records])
    split = np.array([r["split"] for r in records])
    labels = np.array([int(r["label"]) for r in records])
    test_all = split == "test"
    if (
        len({r["patient"] for r in records}) != len(records)
        or test_all.sum() != 295
        or labels[test_all].sum() != 90
    ):
        raise ValueError("Unexpected or overlapping cohort")
    sites = sorted(plan["sites"])
    quotas = allocate(72, np.array([labels[test_all & (centers == site)].sum() for site in sites]))
    by_id = {key: i for i, key in enumerate(ids)}
    methods = ("joint_gpa", "joint_pair", "frozen_gpa", "native", "native_full")
    totals = {key: np.zeros(5001) for key in methods}
    details, saved = {}, {}
    archive = args.output / "alignment_robustness_predictions.npz"
    with np.load(archive, allow_pickle=False) as prior, threadpool_limits(limits=2):
        for i, (site, quota) in enumerate(zip(sites, quotas)):
            train = (centers != site) & (split == "train")
            test = (centers == site) & test_all
            if not np.array_equal(prior[f"{site}_cases"], ids[test]):
                raise ValueError("Unexpected test order")
            sets = np.array([[by_id[key] for key in row] for row in prior[f"{site}_pairs"]])
            if sets.shape != (30, 20) or not train[sets].all():
                raise ValueError("Old pairs differ from intended source-only protocol")
            t2, adc = (projected(features[name], train) for name in ("t2w", "adc"))
            frozen = logistic(0.01).fit(t2[train], labels[train])
            native = logistic(0.01).fit(adc[train], labels[train])
            full = StandardScaler().fit(features["adc"][train]).transform(features["adc"])
            native_full = logistic(0.01).fit(full[train], labels[train])
            scores = {key: [] for key in methods}
            scores["native"].append(native.decision_function(adc[test]))
            scores["native_full"].append(native_full.decision_function(full[test]))
            for pairs in sets:
                hbv = projected(features["hbv"][pairs], np.arange(len(pairs)))
                old = np.stack((t2[pairs], hbv), axis=1)
                gpa = Alignment("GPA", standardize=False).fit(old)
                common = gpa.transform(old).mean(axis=1)
                gpa_adc = orthogonal_predict(adc[pairs], common, adc) @ gpa.rotations_[0].T
                pair_adc = orthogonal_predict(adc[pairs], t2[pairs], adc)
                scores["frozen_gpa"].append(frozen.decision_function(gpa_adc[test]))
                for key, mapped in (("joint_gpa", gpa_adc), ("joint_pair", pair_adc)):
                    head = joint_head(t2[train], mapped[train], labels[train])
                    scores[key].append(head.decision_function(mapped[test]))
            y = labels[test]
            weights = np.vstack(
                (np.ones(len(y), dtype=int), bootstrap_counts(y, centers[test], 5000, 20261230 + i))
            )
            details[site] = {"true_positives": int(quota), "train": int(train.sum())}
            saved[f"{site}_cases"] = ids[test]
            saved[f"{site}_pairs"] = ids[sets]
            for key, vectors in scores.items():
                false = np.mean(
                    [required_false_alerts(p, y, weights, quota) for p in vectors], axis=0
                )
                totals[key] += false
                details[site][key] = float(false[0])
                saved[f"{site}_{key}"] = np.stack(vectors)
    contrasts = {}
    for key in ("joint_pair", "frozen_gpa", "native"):
        diff = totals["joint_gpa"] - totals[key]
        contrasts[key] = {
            "difference": float(diff[0]),
            "adjusted_ci": np.quantile(diff[1:], [0.05 / 6, 1 - 0.05 / 6]).tolist(),
        }
    write_json(
        args.output / "joint_transfer.json",
        {
            "patients": 295,
            "true_positives": 72,
            "negative": 205,
            "repeats": 30,
            "false_alerts": {k: float(v[0]) for k, v in totals.items()},
            "contrasts": contrasts,
            "centers": details,
            "protocol_sha256": digest(Path("docs/picai_joint_transfer_protocol.md")),
            "anchor_predictions_sha256": digest(archive),
        },
    )
    np.savez_compressed(args.output / "joint_transfer_predictions.npz", **saved)


if __name__ == "__main__":
    main()
