"""Patient-paired comparison of a frozen transfer model and a locally trained ADC head."""

import json
from argparse import Namespace
from pathlib import Path

import numpy as np
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from medicalprohrust.experiments.classical import logistic
from scripts.prepare_picai import write_json
from scripts.run_picai_article_evidence import load_data
from scripts.run_picai_t2_pooling import read_csv
from scripts.run_picai_t2_selection import digest

BUDGETS = (5, 10, 20, 30, 40, 50)
SEED = 20261213


def concordance(scores, labels):
    difference = scores[:, labels == 1, None] - scores[:, None, labels == 0]
    return (0.5 + 0.5 * np.sign(difference)).mean(axis=0)


def local_scores(features, labels, selected, test):
    if np.unique(labels[selected]).size == 1:
        return np.full(len(test), float(labels[selected[0]]))
    scaler = StandardScaler().fit(features[selected])
    head = logistic(0.01).fit(scaler.transform(features[selected]), labels[selected])
    return head.predict_proba(scaler.transform(features[test]))[:, 1]


def main():
    root = Path("outputs")
    args = Namespace(
        output=root / "picai_article_evidence",
        adaptation=root / "picai_center_adaptation",
        context=root / "picai_t2_sampling_context",
        validation=root / "picai_t2_operating_budget",
        holdout=root / "picai_t2_triplet_holdout",
        previous=root / "picai_t2_selection_diagnostic",
    )
    plan = json.loads((args.adaptation / "protocol.json").read_text())
    records, features, _, _ = load_data(args, plan)
    ids = np.array([r["case"] for r in records])
    y = np.array([int(r["label"]) for r in records])
    site = np.array([r["center"] for r in records])
    split = np.array([r["split"] for r in records])
    assert len({r["patient"] for r in records}) == len(records)
    index = read_csv(args.output / "patient_index.csv")
    rng = np.random.default_rng(SEED)
    boot = np.random.default_rng(SEED + 1)
    results, arrays, intervals = {}, {}, {n: [] for n in BUDGETS}
    with np.load(args.output / "predictions.npz") as predictions, threadpool_limits(limits=2):
        for center in plan["sites"]:
            test = np.flatnonzero((site == center) & (split == "test"))
            pool = np.flatnonzero((site == center) & (split != "test"))
            expected = sorted(
                (r for r in index if r["center"] == center), key=lambda r: int(r["column"])
            )
            assert list(ids[test]) == [r["case"] for r in expected]
            fixed = predictions[f"{center}__adaptation__source"]
            assert np.allclose(fixed, fixed[0])
            base = concordance(fixed[:1], y[test])
            npos, nneg = base.shape
            pos = boot.multinomial(npos, np.full(npos, 1 / npos), 20000)
            neg = boot.multinomial(nneg, np.full(nneg, 1 / nneg), 20000)
            orders = np.stack([rng.permutation(pool) for _ in range(100)])
            arrays[f"{center}_orders"] = ids[orders]
            arrays[f"{center}_test"] = ids[test]
            arrays[f"{center}_fixed"] = fixed[0]
            local = {}
            for n in (*BUDGETS, len(pool)):
                selected = orders[:1, :n] if n == len(pool) else orders[:, :n]
                scores = np.stack(
                    [local_scores(features["adc"], y, subset, test) for subset in selected]
                )
                pairs = concordance(scores, y[test])
                local[n] = float(pairs.mean())
                arrays[f"{center}_{n}"] = scores
                if n in BUDGETS:
                    intervals[n].append(((pos @ (pairs - base)) * neg).sum(axis=1) / (npos * nneg))
            results[center] = dict(ready=float(base.mean()), local=local, pool=len(pool))
    ready = np.mean([v["ready"] for v in results.values()])
    curve = {}
    for n in BUDGETS:
        mean = np.mean([v["local"][n] for v in results.values()])
        alpha = 0.05 / (2 * len(BUDGETS))
        curve[n] = dict(
            local=mean,
            delta=mean - ready,
            ci=np.quantile(np.mean(intervals[n], axis=0), [alpha, 1 - alpha]).tolist(),
        )
    write_json(
        args.output / "label_crossover.json",
        dict(
            ready=ready,
            curve=curve,
            centers=results,
            protocol_sha256=digest(Path("docs/picai_label_crossover_protocol.md")),
        ),
    )
    np.savez_compressed(args.output / "label_crossover_scores.npz", **arrays)


if __name__ == "__main__":
    main()
