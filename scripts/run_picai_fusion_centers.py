"""Evaluate source-trained T2 and ADC fusion in held-out centers."""

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits

from medicalprohrust.experiments.alignment import Alignment
from medicalprohrust.experiments.classical import logistic
from scripts.prepare_picai import write_json
from scripts.run_picai_article_evidence import SEED, estimates, load_data
from scripts.run_picai_center_adaptation import projected
from scripts.run_picai_t2_encoder_swap import orthogonal_predict


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("output", "adaptation", "context", "validation", "holdout", "previous"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    parser.add_argument("--adc-only", action="store_true")
    args = parser.parse_args()
    plan = json.loads((args.adaptation / "protocol.json").read_text())
    records, features, _, _ = load_data(args, plan)
    centers = np.array([row["center"] for row in records])
    splits = np.array([row["split"] for row in records])
    labels = np.array([int(row["label"]) for row in records])
    pool = set().union(*map(set, plan["pools"].values()))
    pooled = np.array([r["case"] in pool for r in records])
    metrics, draws, stored = {}, {}, {}
    rng = np.random.default_rng(SEED)
    with threadpool_limits(limits=2):
        for site in plan["sites"]:
            train = (centers != site) & (splits == "train")
            pairs = train & pooled
            test = np.flatnonzero((centers == site) & (splits == "test"))
            t2, adc = (projected(features[k], train) for k in ("t2w", "adc"))
            hbv = projected(features["hbv"][pairs], np.arange(pairs.sum()))
            old = np.stack((t2[pairs], hbv), axis=1)
            gpa = Alignment("GPA", standardize=False).fit(old)
            common = gpa.transform(old).mean(axis=1)
            aligned = orthogonal_predict(adc[pairs], common, adc[test]) @ gpa.rotations_[0].T
            pair = orthogonal_predict(adc[pairs], t2[pairs], adc[test])
            head = logistic(0.01).fit(t2[train], labels[train])
            t = head.decision_function(t2[test])
            a = logistic(0.01).fit(adc[train], labels[train]).decision_function(adc[test])
            scores = dict(
                t2=t,
                adc=a,
                native=(t + a) / 2,
                gpa=(t + head.decision_function(aligned)) / 2,
                pair=(t + head.decision_function(pair)) / 2,
            )
            if args.adc_only:
                ridge = Ridge(alpha=1.0).fit(adc[pairs], t2[pairs]).predict(adc[test])
                scores = dict(
                    gpa=head.decision_function(aligned),
                    pair=head.decision_function(pair),
                    ridge=head.decision_function(ridge),
                    no_map=head.decision_function(adc[test]),
                )
            metrics[site], samples = estimates(
                {k: v[None] for k, v in scores.items()},
                test,
                labels,
                centers,
                np.ones(len(test), bool),
            )
            perm = rng.permutation(5000)
            draws[site] = {k: v[perm] for k, v in samples.items()}
            stored.update({f"{site}_{k}": v for k, v in scores.items()})
            stored[f"{site}_cases"] = np.array([records[i]["case"] for i in test])
    means = {k: float(np.mean([m[k] for m in metrics.values()])) for k in scores}
    contrasts = {}
    comparisons = (
        (("gpa", "pair"), ("gpa", "ridge"), ("gpa", "no_map"))
        if args.adc_only
        else (("native", "t2"), ("gpa", "pair"))
    )
    tail = 0.05 / (2 * len(comparisons))
    for first, second in comparisons:
        diff = np.mean([d[first] - d[second] for d in draws.values()], axis=0)
        contrasts[f"{first}_minus_{second}"] = dict(
            delta=means[first] - means[second],
            **{
                "adjusted_ci" if args.adc_only else "ci975": np.quantile(
                    diff, [tail, 1 - tail]
                ).tolist()
            },
        )
    name = "matched_adc_mapping" if args.adc_only else "fusion_centers"
    write_json(args.output / f"{name}.json", dict(site=metrics, mean=means, contrasts=contrasts))
    np.savez_compressed(args.output / f"{name}_scores.npz", **stored)


if __name__ == "__main__":
    main()
