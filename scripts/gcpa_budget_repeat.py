"""Post-hoc sensitivity to the disjoint pair/head allocation, keeping folds fixed."""

import csv

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from scripts.gcpa_budget import CENTERS, OUT, SEED, Alignment, branch, inputs, logit


def run():
    data = np.load(OUT / "scores.npz")
    keys, x, site, _, meta = inputs("full")
    folds = data["folds"]
    y = data["y"]
    assert np.array_equal(site, data["site"])
    assert np.array_equal(y, [int(meta[k]["case_ISUP"]) >= 2 for k in keys])
    with open(OUT / "repeat.csv", "w") as f:
        writer = csv.writer(f)
        writer.writerow(["draw", "center", "view", "gpa", "gcpa", "ridge"])
        from sklearn.linear_model import Ridge

        for rep in range(10):
            for ci, c in enumerate(CENTERS):
                idx = np.random.default_rng(SEED + ci + rep * 100).permutation(
                    np.flatnonzero(site != c)
                )
                pairs, tr, te = idx[:300], idx[300:], site == c
                z = Alignment("RAW", pca_dim=16).fit(x[pairs])._preprocess(x)
                a = z[pairs]
                head = logit().fit(z[tr, 0], y[tr])
                model = Alignment("GCPA", seed=13, standardize=False, gcpa_rescale=True).fit(a)
                for j, view in enumerate(["ADC", "HBV"], 1):
                    q = z[te, j]
                    vectors = [
                        q @ model.rotations_[j] @ model.rotations_[0].T,
                        branch(model, q, j) @ model.rotations_[0].T,
                        Ridge(alpha=10).fit(a[:, j], a[:, 0]).predict(q),
                    ]
                    values = []
                    for name, v in zip(["gpa", "gcpa", "ridge"], vectors):
                        p = head.decision_function(v)
                        if rep == 0:
                            np.testing.assert_allclose(p, data[view + "_" + name][0, te], atol=2e-6)
                        values.append(
                            np.mean(
                                [
                                    roc_auc_score(y[te][folds[te] == b], p[folds[te] == b])
                                    for b in range(5)
                                ]
                            )
                        )
                    writer.writerow([rep, c, view, *values])
            print(rep, flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    with threadpool_limits(1):
        run()
