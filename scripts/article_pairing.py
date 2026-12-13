"""Retrospective train-only pairing ablation for the T2W → ADC experiment."""

import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from scripts.article_analysis import SEED, Alignment, base, boot, ci, ranks, retrieval, score

OUT = Path("outputs/article_pairing/report.json")
N_TRAIN = 180
N_PERM = 199


def within_center_order(site, rng):
    order = np.arange(len(site))
    for center in np.unique(site):
        idx = np.flatnonzero(site == center)
        order[idx] = rng.permutation(idx)
    return order


def shuffled_train(x, order, views):
    out = x.copy()
    for j in views:
        out[:, j] = x[order, j]
    return out


def evaluate(x_fit, x, y, groups, method):
    n = len(x_fit)
    alg = Alignment(method, pca_dim=16 if method == "GPA" else None, seed=SEED).fit(x_fit)
    z = alg.transform(x).astype(float)
    pred = score(z, y, n)
    return {k: (pred[s], retrieval(z[n:][s], 0)) for k, (s, _, _) in groups.items()}


def point(y, pred):
    return np.array([roc_auc_score(y, pred[0]), pred[1].mean()])


def intervals(y, pred, b):
    return np.stack([ranks(y, pred[0], b), b @ pred[1] / len(y)])


def main():
    _, x, y, site = base()
    n = N_TRAIN
    groups = {"PI-CAI": (slice(None), y[n:], site[n:])}
    raw = evaluate(x[:n], x, y, groups, "RAW")
    matched = evaluate(x[:n], x, y, groups, "GPA")
    two = evaluate(x[:n, :2], x[:, :2], y, groups, "GPA")
    controls = {"shuffle_ADC_HBV": (1, 2), "shuffle_HBV": (2,)}
    values = {k: {name: [] for name in controls} for k in groups}
    rng = np.random.default_rng(SEED)
    for _ in range(N_PERM):
        order = within_center_order(site[:n], rng)
        for name, views in controls.items():
            fit = shuffled_train(x[:n], order, views)
            pred = evaluate(fit, x, y, groups, "GPA")
            for k, (_, labels, _) in groups.items():
                values[k][name].append(point(labels, pred[k]).tolist())

    paths = [Path(__file__), Path("docs/article_pairing_ablation.md")]
    report = {
        "status": "retrospective_exploratory",
        "n_train": n,
        "pca_dim": 16,
        "seed": SEED,
        "permutations": N_PERM,
        "metrics_order": ["auroc", "top1"],
        "sha256": {
            str(p.relative_to(Path.cwd()) if p.is_absolute() else p): hashlib.sha256(
                p.read_bytes()
            ).hexdigest()
            for p in paths
        },
        "cohorts": {},
    }
    for k, (_, labels, centers) in groups.items():
        b = boot(labels, centers)
        r, a, t = (intervals(labels, m[k], b) for m in (raw, matched, two))
        summary = {
            "n": len(labels),
            "positives": int(labels.sum()),
            "bootstrap_point_low_high": {
                name: [ci(v) for v in stats]
                for name, stats in {
                    "RAW": r,
                    "GPA3": a,
                    "GPA2": t,
                    "GPA3_minus_RAW": a - r,
                    "GPA3_minus_GPA2": a - t,
                }.items()
            },
            "permutation": {},
        }
        for name, results in values[k].items():
            null = np.array(results)
            reference = point(labels, matched[k])
            summary["permutation"][name] = {
                "low_median_high": np.quantile(null, [0.025, 0.5, 0.975], axis=0).T.tolist(),
                "upper_tail_fraction": ((1 + (null >= reference).sum(0)) / (N_PERM + 1)).tolist(),
                "values": results,
            }
        report["cohorts"][k] = summary
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(OUT)


if __name__ == "__main__":
    with threadpool_limits(1):
        main()
