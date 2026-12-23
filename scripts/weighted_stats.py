"""Average paired AUROCs, not probabilities. Same patients resampled for all arms."""

import csv

import numpy as np
from scipy.stats import rankdata
from threadpoolctl import threadpool_limits

from scripts.weighted_study import CENTERS, OUT, SETS, STRESS


def ranks(lab, scores, seed):
    rng = np.random.default_rng(seed)
    n = int(lab.sum())
    m = len(lab) - n
    assert min(n, m) > 0
    p = rng.multinomial(n, np.full(n, 1 / n), size=5000) / n
    q = rng.multinomial(m, np.full(m, 1 / m), size=5000) / m
    out = {}
    for k, s in scores.items():
        s = np.atleast_2d(s)
        assert s.shape[1] == len(lab) and np.isfinite(s).all()
        delta = s[:, lab == 1, None] - s[:, None, lab == 0]
        matrix = (0.5 + 0.5 * np.sign(delta)).mean(0)
        check = (rankdata(s, axis=1)[:, lab == 1].sum(1) - n * (n + 1) / 2) / (n * m)
        np.testing.assert_allclose(check.mean(), matrix.mean(), atol=1e-12)
        out[k] = np.r_[check.mean(), ((p @ matrix) * q).sum(1)]
    return out


def write(name, d):
    with open(OUT / (name + ".csv"), "w") as f:
        writer = csv.writer(f)
        writer.writerow(["method", *CENTERS, "mean", "low95", "high95"])
        for key, a in d.items():
            b = a.mean(0)
            writer.writerow(
                [key, *np.round(np.r_[a[:, 0], b[0], np.quantile(b[1:], [0.025, 0.975])], 7)]
            )


def summarize(name):
    data = dict(np.load(OUT / (name + ".npz")))
    y, site = data.pop("y"), data.pop("site")
    rows = []
    for i, c in enumerate(CENTERS):
        t = site == c
        rows.append(ranks(y[t], {k: v[:, t] for k, v in data.items()}, 198427 + i))
    d = {k: np.stack([r[k] for r in rows]) for k in data}
    scenarios = SETS.copy()
    groups = {"missing": SETS[1:]}
    if name == "stress":
        scenarios.extend(STRESS)
        groups["damaged"] = STRESS
    methods = [k[:-4] for k in data if k.endswith("_TAH")]
    for method in methods:
        for label, group in groups.items():
            d[method + "_" + label] = np.mean([d[method + "_" + s] for s in group], 0)
            d[method + "_loss_" + label] = d[method + "_TAH"] - d[method + "_" + label]
    for s in scenarios + list(groups) + ["loss_" + label for label in groups]:
        for left, right in [
            ("weighted", "gcpa"),
            ("weighted", "ensemble"),
            ("weighted", "gpa"),
            ("gcpa", "unit"),
            ("target_only", "gcpa"),
            ("fusion_only", "gcpa"),
            ("weighted_norm", "gcpa_norm"),
            ("gcpa_norm", "ensemble"),
            ("weighted_norm", "ensemble"),
            ("gcpa_norm", "gcpa"),
            ("weighted_norm", "weighted"),
            ("gpa", "ensemble"),
        ]:
            d[left + "-" + right + "_" + s] = d[left + "_" + s] - d[right + "_" + s]
    if name == "full":
        for row in csv.DictReader(open("outputs/final_missing/auc.csv")):
            if row["model"] in ["L" + s for s in SETS]:
                np.testing.assert_allclose(
                    d["ensemble_" + row["model"][1:]][:, 0],
                    [float(row[c]) for c in CENTERS],
                    atol=1e-6,
                )
    write(name, d)


if __name__ == "__main__":
    with threadpool_limits(1):
        for name in ["stress", "full"]:
            summarize(name)
            print(name, flush=True)
