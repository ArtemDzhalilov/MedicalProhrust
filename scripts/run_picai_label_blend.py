"""Compare a fixed blend with ready and local ADC predictors on saved splits."""

import csv
import json
from pathlib import Path

import numpy as np
from scipy.special import logit
from threadpoolctl import threadpool_limits

from scripts.prepare_picai import write_json
from scripts.run_picai_label_crossover import BUDGETS, concordance
from scripts.run_picai_t2_selection import digest


def main():
    output = Path("outputs/picai_article_evidence")
    protocol = Path("docs/picai_label_blend_protocol.md")
    predictions = output / "label_crossover_scores.npz"
    with (output / "patient_index.csv").open(newline="") as stream:
        index = {row["case"]: row for row in csv.DictReader(stream)}
    with (output.parent / "picai_center_adaptation/protocol.json").open() as stream:
        development = {row["case"]: row for row in json.load(stream)["development"]}

    rng = np.random.default_rng(20261214)
    draws = {"ready": [], "local": []}
    by_center, saved, seen = {}, {}, set()
    with np.load(predictions, allow_pickle=False) as scores, threadpool_limits(limits=2):
        for center in sorted({row["center"] for row in index.values()}):
            ids = scores[f"{center}_test"].tolist()
            orders = scores[f"{center}_orders"]
            if (
                len(set(ids)) != len(ids)
                or seen.intersection(ids)
                or seen.intersection(orders.ravel())
            ):
                raise ValueError("Overlapping cohorts")
            if any(index[case]["center"] != center for case in ids):
                raise ValueError("Unexpected test center")
            if any(
                case in index or development[case]["center"] != center for case in orders.ravel()
            ):
                raise ValueError("Unexpected development cohort")
            seen.update(ids)
            labels = np.array([int(index[case]["label"]) for case in ids])
            train_labels = np.array(
                [[int(development[case]["label"]) for case in order] for order in orders]
            )
            ready = logit(np.clip(scores[f"{center}_fixed"], 1e-6, 1 - 1e-6))
            ready_pairs = concordance(ready[None], labels)
            npos, nneg = ready_pairs.shape
            pos = rng.multinomial(npos, np.full(npos, 1 / npos), 20_000)
            neg = rng.multinomial(nneg, np.full(nneg, 1 / nneg), 20_000)
            by_center[center] = {}
            saved[f"{center}_test"] = np.array(ids)
            for budget in BUDGETS:
                local = scores[f"{center}_{budget}"]
                positives = train_labels[:, :budget].sum(axis=1)
                single_class = (positives == 0) | (positives == budget)
                blend = 0.75 * ready + 0.25 * logit(np.clip(local, 1e-6, 1 - 1e-6))
                blend[single_class] = ready
                local_pairs = concordance(local, labels)
                blend_pairs = concordance(blend, labels)
                by_center[center][budget] = {
                    "ready": float(ready_pairs.mean()),
                    "local": float(local_pairs.mean()),
                    "blend": float(blend_pairs.mean()),
                    "single_class_draws": int(single_class.sum()),
                }
                saved[f"{center}_{budget}"] = blend
                if budget == 20:
                    for key, baseline in (("ready", ready_pairs), ("local", local_pairs)):
                        delta = blend_pairs - baseline
                        draws[key].append(((pos @ delta) * neg).sum(axis=1) / (npos * nneg))
    if seen != set(index) or len(seen) != 295:
        raise ValueError("Incomplete test cohort")
    curve = {
        n: {
            key: float(np.mean([m[n][key] for m in by_center.values()]))
            for key in ("ready", "local", "blend")
        }
        for n in BUDGETS
    }
    write_json(
        output / "label_blend.json",
        {
            "patients": len(seen),
            "curve": curve,
            "centers": by_center,
            "primary_20": {
                key: {
                    "difference": curve[20]["blend"] - curve[20][key],
                    "ci975": np.quantile(np.mean(samples, axis=0), [0.0125, 0.9875]).tolist(),
                }
                for key, samples in draws.items()
            },
            "protocol_sha256": digest(protocol),
            "predictions_sha256": digest(predictions),
        },
    )
    np.savez_compressed(output / "label_blend_scores.npz", **saved)


if __name__ == "__main__":
    main()
