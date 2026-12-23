import csv

import numpy as np
from scipy.stats import rankdata
from threadpoolctl import threadpool_limits

from scripts.gcpa_budget import CENTERS, OUT, SEED


def run():
    data = dict(np.load(OUT / "scores.npz"))
    site, y, fold = [data.pop(k) for k in ("site", "y", "folds")]
    assert np.array_equal(data["ADC_T2"], data["HBV_T2"])
    rows = []
    for i, c in enumerate(CENTERS):
        parts = []
        for j in range(5):
            idx = (site == c) & (fold == j)
            lab = y[idx]
            rng = np.random.default_rng(SEED + 100 + 5 * i + j)
            n = int(lab.sum())
            m = len(lab) - n
            assert min(n, m) > 0
            p = rng.multinomial(n, np.full(n, 1 / n), size=5000) / n
            q = rng.multinomial(m, np.full(m, 1 / m), size=5000) / m
            stats = []
            for key, all_scores in data.items():
                scores = all_scores[:, idx]
                diff = scores[:, lab == 1, None] - scores[:, None, lab == 0]
                concordance = (0.5 + 0.5 * np.sign(diff)).mean(0)
                check = (rankdata(scores, axis=1)[:, lab == 1].sum(1) - n * (n + 1) / 2) / (n * m)
                np.testing.assert_allclose(check.mean(), concordance.mean(), atol=1e-12)
                stats.append(np.r_[check.mean(), ((p @ concordance) * q).sum(1)])
            parts.append(stats)
        rows.append(np.mean(parts, 0))
    d = dict(zip(data, np.stack(rows, axis=1), strict=True))
    for view in ("ADC_", "HBV_"):
        for k in list(data):
            if k.startswith(view) and k != view + "gcpa":
                d[k + "-gcpa"] = d[k] - d[view + "gcpa"]
        for left, right in [
            ("gcpa", "gpa"),
            ("hgcpa", "hgpa"),
            ("gcpaunit", "unit"),
            ("gcpa", "T2"),
        ]:
            d[view + left + "-" + right] = d[view + left] - d[view + right]
    with open(OUT / "auc.csv", "w") as f:
        writer = csv.writer(f)
        writer.writerow(["method", *CENTERS, "mean", "low95", "high95", "low_adj6", "high_adj6"])
        for key, a in d.items():
            b = a.mean(0)
            writer.writerow(
                [
                    key,
                    *np.round(
                        np.r_[
                            a[:, 0],
                            b[0],
                            np.quantile(b[1:], [0.025, 0.975, 0.025 / 6, 1 - 0.025 / 6]),
                        ],
                        7,
                    ),
                ]
            )
    print("Verified", len(data), "methods in all 15 blocks")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
