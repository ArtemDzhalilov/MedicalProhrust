import csv

import numpy as np
from scipy.stats import rankdata
from threadpoolctl import threadpool_limits

from scripts.norm_gcpa import CENTERS, DRAWS, OUT


def summarize(study):
    d = dict(np.load(OUT / (study + ".npz")))
    site, y = d.pop("site"), d.pop("y")
    parts = []
    draws = {}
    for i, c in enumerate(CENTERS):
        t = site == c
        lab = y[t]
        n = lab.sum()
        m = len(lab) - n
        rng = np.random.default_rng(198427 + i)
        p = rng.multinomial(n, np.full(n, 1 / n), size=5000) / n
        q = rng.multinomial(m, np.full(m, 1 / m), size=5000) / m
        stats = {}
        for key, V in d.items():
            s = V[:, t]
            check = (rankdata(s, axis=1)[:, lab == 1].sum(1) - n * (n + 1) / 2) / (n * m)
            if key.startswith("shuffle"):
                draws.setdefault(key, []).append(check.reshape(DRAWS, 3).mean(1))
            concord = np.zeros((n, m))
            for row in s:
                concord += 0.5 + 0.5 * np.sign(row[lab == 1, None] - row[None, lab == 0])
            concord /= len(s)
            np.testing.assert_allclose(check.mean(), concord.mean(), atol=1e-12)
            stats[key] = np.r_[check.mean(), ((p @ concord) * q).sum(1)]
        parts.append(stats)
    a = {k: np.stack([r[k] for r in parts]) for k in d}
    a["chance"] = np.full_like(a["a0"], 0.5)
    for k in list(d):
        for ref in ("a0", "a100", "a0_matched", "mean_series", "chance"):
            if ref != k:
                a[k + "-vs-" + ref] = a[k] - a[ref]
    for k in ("gpa", "unit", "ensemble"):
        a["a100-vs-" + k] = a["a100"] - a[k]
    with open(OUT / (study + ".csv"), "w") as f:
        writer = csv.writer(f)
        writer.writerow(["method", *CENTERS, "mean", "low95", "high95", "low_adj3", "high_adj3"])
        for key, v in a.items():
            b = v.mean(0)
            writer.writerow(
                [
                    key,
                    *np.round(
                        np.r_[
                            v[:, 0],
                            b[0],
                            np.quantile(b[1:], [0.025, 0.975, 0.025 / 3, 1 - 0.025 / 3]),
                        ],
                        8,
                    ),
                ]
            )
    with open(OUT / (study + "_permutations.csv"), "w") as f:
        w = csv.writer(f)
        w.writerow(["draw", *draws])
        w.writerows(zip(range(DRAWS), *[np.mean(v, 0) for v in draws.values()]))
    prev = {r["method"]: r for r in csv.DictReader(open("outputs/weighted_gcpa/" + study + ".csv"))}
    for tag, r in [("a0", "gcpa_TAH"), ("a100", "gcpa_norm_TAH")]:
        np.testing.assert_allclose(a[tag][:, 0], [float(prev[r][c]) for c in CENTERS], atol=1e-7)
    print(study, "rank checks and reproduction OK")


if __name__ == "__main__":
    with threadpool_limits(1):
        for study in ("full", "stress"):
            summarize(study)
