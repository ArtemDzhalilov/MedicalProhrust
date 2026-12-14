"""Preserve a frozen classifier's T2 logit when mapping ADC to its input space."""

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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("output", "adaptation", "context", "validation", "holdout", "previous"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    parser.add_argument("--validation-gate", action="store_true")
    args = parser.parse_args()
    protocol = args.adaptation / "protocol.json"
    plan = json.loads(protocol.read_text())
    records, features, _, _ = load_data(args, plan)
    ids = np.array([r["case"] for r in records])
    center = np.array([r["center"] for r in records])
    split = np.array([r["split"] for r in records])
    y = np.array([int(r["label"]) for r in records])
    test_all = split == "test"
    if (
        len({r["patient"] for r in records}) != len(records)
        or test_all.sum() != 295
        or y[test_all].sum() != 90
    ):
        raise ValueError("Unexpected or overlapping cohort")
    pool = np.isin(ids, sorted(set().union(*map(set, plan["pools"].values()))))
    sites = sorted(plan["sites"])
    quotas = allocate(72, np.array([y[test_all & (center == site)].sum() for site in sites]))
    rng = np.random.default_rng(20261226)
    totals, results, predictions = {}, {}, {}
    with threadpool_limits(limits=2):
        for i, (site, quota) in enumerate(zip(sites, quotas)):
            train = (center != site) & (split == "train")
            test = (center == site) & test_all
            pairs = rng.choice(np.flatnonzero(train & pool), 20, replace=False)
            t2, adc = (projected(features[name], train) for name in ("t2w", "adc"))
            hbv = projected(features["hbv"][pairs], np.arange(len(pairs)))
            old = np.stack((t2[pairs], hbv), axis=1)
            gpa = Alignment("GPA", standardize=False).fit(old)
            common = gpa.transform(old).mean(axis=1)
            to_t2 = gpa.rotations_[0].T
            head = logistic(0.01).fit(t2[train], y[train])
            mapped = orthogonal_predict(adc[pairs], common, adc[test]) @ to_t2
            mapped_train = orthogonal_predict(adc[pairs], common, adc[pairs]) @ to_t2
            residual = head.decision_function(t2[pairs]) - head.decision_function(mapped_train)
            correction = Ridge(alpha=1.0).fit(adc[pairs], residual)
            ready = head.decision_function(mapped)
            scores = {
                "directed": ready + correction.predict(adc[test]),
                "gpa": ready,
                "pair": head.decision_function(
                    orthogonal_predict(adc[pairs], t2[pairs], adc[test])
                ),
                "ridge": head.decision_function(
                    Ridge(alpha=1).fit(adc[pairs], t2[pairs]).predict(adc[test])
                ),
            }
            selected = None
            if args.validation_gate:
                val = (center != site) & (split == "val")
                val_mapped = orthogonal_predict(adc[pairs], common, adc[val]) @ to_t2
                val_base = head.decision_function(val_mapped)
                val_delta = correction.predict(adc[val])
                strengths = (0, 0.125, 0.25, 0.5, 1)
                val_labels = y[val]
                val_weights = np.ones((1, len(val_labels)), dtype=int)
                min_true = (int(val_labels.sum()) * 4 + 4) // 5
                selected = min(
                    strengths,
                    key=lambda strength: required_false_alerts(
                        val_base + strength * val_delta, val_labels, val_weights, min_true
                    )[0],
                )
                scores["gated"] = ready + selected * correction.predict(adc[test])
            labels = y[test]
            weights = np.vstack(
                (
                    np.ones(len(labels), dtype=int),
                    bootstrap_counts(labels, center[test], 20000, 20261227 + i),
                )
            )
            results[site] = {"true_positives": int(quota), "patients": int(test.sum())}
            if args.validation_gate:
                results[site]["selected_weight"] = float(selected)
            predictions[f"{site}_cases"] = ids[test]
            predictions[f"{site}_pairs"] = ids[pairs]
            for key, values in scores.items():
                false = required_false_alerts(values, labels, weights, quota)
                totals.setdefault(key, np.zeros(20001))[:] += false
                results[site][key] = float(false[0])
                predictions[f"{site}_{key}"] = values
    contrasts = {}
    for key in ("gpa", "pair", "ridge"):
        difference = totals["directed"] - totals[key]
        contrasts[key] = {
            "difference": float(difference[0]),
            "adjusted_ci": np.quantile(difference[1:], [0.05 / 6, 1 - 0.05 / 6]).tolist(),
        }
    name = "task_directed"
    protocol_name = "picai_task_directed_protocol"
    if args.validation_gate:
        name = "task_directed_gated"
        protocol_name = "picai_task_directed_followup"
        difference = totals["gated"] - totals["gpa"]
        contrasts = {
            "gpa": {
                "difference": float(difference[0]),
                "ci95": np.quantile(difference[1:], [0.025, 0.975]).tolist(),
            }
        }
    write_json(
        args.output / f"{name}.json",
        {
            "patients": 295,
            "true_positives": 72,
            "negative": 205,
            "false_alerts": {k: float(v[0]) for k, v in totals.items()},
            "contrasts": contrasts,
            "centers": results,
            "protocol_sha256": digest(Path(f"docs/{protocol_name}.md")),
        },
    )
    np.savez_compressed(args.output / f"{name}_predictions.npz", **predictions)


if __name__ == "__main__":
    main()
