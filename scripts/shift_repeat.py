"""Sensitivity to 20 local draws with identical evaluation folds."""

import csv

import numpy as np
from sklearn.metrics import roc_auc_score

from scripts.shift_missing import CENTERS, OUT, SEED, heads, inputs, masks, pca, threadpool_limits


def main():
    _, x, sites, _, _ = inputs("full")
    d = np.load(OUT / "scores.npz")
    assert np.array_equal(d["site"], sites)
    y = d["y"]
    results = []
    for i, c in enumerate(CENTERS):
        tr = np.where(sites != c)[0]
        z = pca(x, tr)
        for j in range(5):
            test = np.where((sites == c) & (d["split"] == j))[0]
            pool = np.where((sites == c) & (d["split"] != j))[0]
            for rep in range(20):
                rng = np.random.default_rng(SEED + 10 * i + j + 1000 * rep)
                local = rng.permutation(pool)[:100]
                mix = np.r_[rng.permutation(tr)[100:], local]
                assert not np.intersect1d(mix, test).size
                for n in [-1, 0, 5, 10, 25, 50, 100]:
                    a = (
                        heads(pca(x, mix), y, mix, test)
                        if n == -1
                        else heads(z, y, np.r_[tr, local[:n]], test)
                    )
                    if rep == 0:
                        name = {-1: "mixed", 0: "zero"}.get(n, "add" + str(n))
                        np.testing.assert_allclose(a.mean(0), d[name + "_TAH"][test])
                    auc = [roc_auc_score(y[test], a[m].mean(0)) for m in masks()]
                    results.append([i, j, rep, n, auc[0], auc[4], np.mean(auc[1:])])
    with open(OUT / "repeat.csv", "w") as f:
        writer = csv.writer(f)
        writer.writerow(["center_index", "fold", "repeat", "budget", "full", "T2", "incomplete"])
        writer.writerows(results)
    a = np.array(results).reshape(3, 5, 20, 7, 7)[:, :, :, :, 4:].mean((0, 1))
    print("full, T2, incomplete mean/min/max changes")
    for n, v in zip([-1, 0, 5, 10, 25, 50, 100], (a - a[:, 1:2]).transpose(1, 0, 2)):
        print(n, v.mean(0), v.min(0), v.max(0))
    u = a[:, 1] - a[:, 0]
    v = u[:, 0] - u[:, 1]
    print("interaction", v.mean(), v.min(), v.max())


if __name__ == "__main__":
    with threadpool_limits(1):
        main()
