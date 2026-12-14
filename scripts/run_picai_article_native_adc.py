"""Compare a reused T2 classifier with a native ADC classifier at equal source label budget."""

import argparse
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from medicalprohrust.experiments.classical import logistic
from scripts.prepare_picai import write_json
from scripts.run_picai_article_evidence import estimates, load_data, macro
from scripts.run_picai_center_adaptation import projected
from scripts.run_picai_t2_pooling import read_csv


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("output", "adaptation", "context", "validation", "holdout", "previous"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    args = parser.parse_args()
    plan = json.loads((args.adaptation / "protocol.json").read_text())
    records, features, _, _ = load_data(args, plan)
    labels = np.array([int(r["label"]) for r in records])
    centers = np.array([r["center"] for r in records])
    splits = np.array([r["split"] for r in records])
    patient_index = read_csv(args.output / "patient_index.csv")
    counts, estimates_by_site, native_scores = {}, {}, {}
    with (
        np.load(args.output / "predictions.npz", allow_pickle=False) as archive,
        threadpool_limits(limits=2),
    ):
        for site in plan["sites"]:
            train = (centers != site) & (splits == "train")
            test = np.flatnonzero((centers == site) & (splits == "test"))
            expected = sorted(
                (r for r in patient_index if r["center"] == site), key=lambda r: int(r["column"])
            )
            if [r["case"] for r in expected] != [records[i]["case"] for i in test]:
                raise ValueError(f"Patient order changed in {site}")
            adc = projected(features["adc"], train)
            native = logistic(0.01).fit(adc[train], labels[train])
            scores = {
                "native_adc": native.predict_proba(adc[test])[:, 1][None],
                "source": archive[f"{site}__adaptation__source"],
                "conservative_20": archive[f"{site}__adaptation__conservative_20"],
            }
            native_scores[site] = scores["native_adc"]
            counts[site] = {
                "source_train": int(train.sum()),
                "source_positive": int(labels[train].sum()),
            }
            estimates_by_site[site] = estimates(
                scores, test, labels, centers, np.ones(len(test), bool)
            )
    write_json(
        args.output / "native_adc.json",
        dict(
            data_budget=counts,
            **macro(
                estimates_by_site, [("source", "native_adc"), ("conservative_20", "native_adc")]
            ),
        ),
    )
    np.savez_compressed(args.output / "native_adc_predictions.npz", **native_scores)


if __name__ == "__main__":
    main()
