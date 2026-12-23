"""Frozen T2 head. One target input per inference. Patient-level PI-CAI only."""

import csv
import hashlib
from pathlib import Path

import numpy as np
import torch
from scipy.linalg import orthogonal_procrustes
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from medicalprohrust.experiments.alignment import Alignment
from scripts.shift_missing import CENTERS, SEED, inputs, logit

OUT = Path("outputs/gcpa_budget")
BUDGETS = (5, 10, 25, 50, 100, 200)
SEEDS = (13, 37, 73)


def branch(model, v, j):
    # All other inputs are zero, even when the cached study is complete.
    x = np.zeros((len(v), *model.shape_))
    x[:, j] = v
    return model.transform(x)[:, j]


def run():
    keys, x, site, _, meta = inputs("full")
    y = np.array([int(meta[k]["case_ISUP"]) >= 2 for k in keys], int)
    assert len(set(k.split("_")[0] for k in keys)) == 1476 and y.sum() == 419
    pred = {}
    folds = np.full(len(y), -1)
    records = []

    def save(name, idx, val, r=0, n=1):
        a = pred.setdefault(view + "_" + name, np.full((n, len(y)), np.nan))
        assert np.isnan(a[r, idx]).all()
        a[r, idx] = val

    for ci, c in enumerate(CENTERS):
        source = np.random.default_rng(SEED + ci).permutation(np.flatnonzero(site != c))
        pairs, train = source[:300], source[300:]
        test = np.flatnonzero(site == c)
        assert len(np.unique(np.r_[train, pairs, test])) == len(y)
        prep = Alignment("RAW", pca_dim=16).fit(x[pairs])
        z = prep._preprocess(x)
        a = z[pairs]
        head = logit().fit(z[train, 0], y[train])
        score = head.decision_function
        gpa = Alignment("GPA", standardize=False).fit(a)
        first = Alignment("GPA", standardize=False).fit(a[:, 1:])
        block = np.stack([a[:, 0], first.transform(a[:, 1:]).mean(1)], axis=1)
        hgpa = Alignment("GPA", standardize=False).fit(block)
        records.append(
            [
                c,
                len(pairs),
                len(train),
                y[train].sum(),
                len(test),
                y[test].sum(),
                hashlib.sha256(source.tobytes()).hexdigest(),
            ]
        )
        for j, view in enumerate(["ADC", "HBV"], 1):
            v = z[test, j]
            save("T2", test, score(z[test, 0]))
            save("direct", test, logit().fit(z[train, j], y[train]).decision_function(v))
            save("ridge", test, score(Ridge(alpha=10).fit(a[:, j], a[:, 0]).predict(v)))
            save("pair", test, score(v @ orthogonal_procrustes(a[:, j], a[:, 0])[0]))
            mapped = branch(gpa, v, j) @ gpa.rotations_[0].T
            save("gpa", test, score(mapped))
            save("unit", test, score(mapped / np.linalg.norm(mapped, axis=1, keepdims=True)))
            bridge = branch(first, v, j - 1)
            save("hgpa", test, score(branch(hgpa, bridge, 1) @ hgpa.rotations_[0].T))
        for r, seed in enumerate(SEEDS):
            for name, data in [("gcpa", a), ("hgcpa", block)]:
                model = Alignment("GCPA", seed=seed, standardize=False, gcpa_rescale=True).fit(data)
                np.testing.assert_allclose(
                    model.rotations_, (gpa if name == "gcpa" else hgpa).rotations_
                )
                for j, view in enumerate(["ADC", "HBV"], 1):
                    v = z[test, j]
                    w = (
                        branch(model, v, j)
                        if name == "gcpa"
                        else branch(model, branch(first, v, j - 1), 1)
                    )
                    save(name, test, score(w @ model.rotations_[0].T), r, len(SEEDS))
                    if name == "gcpa":
                        save(
                            "gcpaunit",
                            test,
                            score(
                                (w / np.linalg.norm(w, axis=1, keepdims=True))
                                @ model.rotations_[0].T
                            ),
                            r,
                            len(SEEDS),
                        )
        for b, (left, right) in enumerate(
            KFold(5, shuffle=True, random_state=SEED + ci).split(test)
        ):
            te = test[right]
            folds[te] = b
            for r in range(20):
                pool = np.random.default_rng(SEED + 1000 * r + 10 * ci + b).permutation(test[left])
                assert len(pool) >= 200 and not np.intersect1d(pool, te).size
                for n in BUDGETS:
                    tr = pool[:n]
                    for j, view in enumerate(["ADC", "HBV"], 1):
                        raw = StandardScaler().fit(x[tr, j])
                        for key, u, v in [
                            ("raw", raw.transform(x[tr, j]), raw.transform(x[te, j])),
                            ("pca", z[tr, j], z[te, j]),
                        ]:
                            p = (
                                logit().fit(u, y[tr]).decision_function(v)
                                if np.unique(y[tr]).size > 1
                                else np.zeros(len(te))
                            )
                            save(key + str(n), te, p, r, 20)
        print(c, records[-1][1:6], flush=True)
    assert (folds >= 0).all() and all(np.isfinite(v).all() for v in pred.values())
    np.savez(OUT / "scores.npz", site=site, folds=folds, y=y, **pred)
    with open(OUT / "splits.csv", "w") as f:
        csv.writer(f).writerows(
            [
                [
                    "site",
                    "pairs",
                    "source",
                    "source_positive",
                    "test",
                    "test_positive",
                    "source_hash",
                ],
                *records,
            ]
        )


if __name__ == "__main__":
    torch.set_num_threads(1)
    with threadpool_limits(1):
        run()
