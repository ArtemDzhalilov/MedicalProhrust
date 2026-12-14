"""Simulate missing MRI series and triage from held-out PI-CAI centers."""

import argparse
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from medicalprohrust.experiments.alignment import Alignment
from medicalprohrust.experiments.classical import logistic
from scripts.prepare_picai import write_json
from scripts.run_picai_article_evidence import load_data
from scripts.run_picai_center_adaptation import projected
from scripts.run_picai_t2_encoder_swap import orthogonal_predict


def fraction_found(scores, labels, top_fraction=None):
    order = np.argsort(-scores, kind="stable")
    groups = np.r_[0, np.flatnonzero(np.diff(scores[order])) + 1]
    positive = np.r_[0, np.cumsum(np.add.reduceat(labels[order], groups))]
    negative = np.r_[0, np.cumsum(np.add.reduceat(1 - labels[order], groups))]
    if top_fraction is not None:
        return (
            np.interp(np.floor(len(labels) * top_fraction), positive + negative, positive)
            / positive[-1]
        )
    return np.interp(negative[-1] * 0.2, negative, positive) / positive[-1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("output", "adaptation", "context", "validation", "holdout", "previous"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    args = parser.parse_args()
    plan = json.loads((args.adaptation / "protocol.json").read_text())
    records, features, _, _ = load_data(args, plan)
    ids = np.array([r["case"] for r in records])
    sites = np.array([r["center"] for r in records])
    splits = np.array([r["split"] for r in records])
    labels = np.array([int(r["label"]) for r in records])
    pool = np.array(sorted(set().union(*map(set, plan["pools"].values()))))
    rng = np.random.default_rng(20261221)
    estimates, saved = {}, {}
    with threadpool_limits(limits=2):
        for site in plan["sites"]:
            train = (sites != site) & (splits == "train")
            test = (sites == site) & (splits == "test")
            anchors = rng.choice(np.flatnonzero(train & np.isin(ids, pool)), 20, replace=False)
            t2, adc = (projected(features[key], train) for key in ("t2w", "adc"))
            hbv = projected(features["hbv"][anchors], np.arange(len(anchors)))
            saved[f"{site}_anchors"] = ids[anchors]
            saved[f"{site}_test"] = ids[test]
            target = labels[test]
            boots = np.column_stack(
                [
                    rng.choice(idx, (5000, len(idx)), replace=True)
                    for idx in (np.flatnonzero(target == 0), np.flatnonzero(target == 1))
                ]
            )
            for name, available, missing in (("adc", adc, t2), ("t2", t2, adc)):
                head = logistic(0.01).fit(missing[train], labels[train])
                native = logistic(0.01).fit(available[train], labels[train])
                old = np.stack((missing[anchors], hbv), axis=1)
                gpa = Alignment("GPA", standardize=False).fit(old)
                mapping = (
                    orthogonal_predict(
                        available[anchors], gpa.transform(old).mean(axis=1), available[test]
                    )
                    @ gpa.rotations_[0].T
                )
                pair = orthogonal_predict(available[anchors], missing[anchors], available[test])
                scores = {
                    "gpa": head.decision_function(mapping),
                    "pair": head.decision_function(pair),
                    "native": native.decision_function(available[test]),
                }
                scenarios = [(f"{name}_missing_series", None)]
                if name == "adc":
                    scenarios.append(("triage", 0.2))
                for scenario, capacity in scenarios:
                    entries = {}
                    for method, p in scores.items():
                        saved[f"{site}_{name}_{method}"] = p
                        point = fraction_found(p, target, capacity)
                        samples = np.array(
                            [fraction_found(p[i], target[i], capacity) for i in boots]
                        )
                        entries[method] = point, samples
                    estimates.setdefault(scenario, {})[site] = entries
    result = {}
    for scenario, per_site in estimates.items():
        means = {k: float(np.mean([m[k][0] for m in per_site.values()])) for k in scores}
        contrasts = {}
        for baseline in ("pair", "native"):
            diff = np.mean([m["gpa"][1] - m[baseline][1] for m in per_site.values()], axis=0)
            contrasts[baseline] = {
                "difference": means["gpa"] - means[baseline],
                "ci95": np.quantile(diff, [0.025, 0.975]).tolist(),
            }
        result[scenario] = {
            "mean": means,
            "contrasts": contrasts,
            "sites": {c: {k: v[0] for k, v in m.items()} for c, m in per_site.items()},
        }
    write_json(args.output / "medical_operating.json", result)
    np.savez_compressed(args.output / "medical_operating_scores.npz", **saved)


if __name__ == "__main__":
    main()
