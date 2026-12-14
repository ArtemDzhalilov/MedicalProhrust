"""Exploratory paired analysis following the six-direction comparison."""

import json

import numpy as np
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits

from scripts.stitch_clinical import (
    BLOCKS,
    DIR,
    OUT,
    cohort,
    features,
    gpa,
    logistic,
    polar,
    projections,
)
from scripts.stitch_stats import CENTERS, bootstrap_counts, ci, weighted_rank_metrics


def main():
    _, cases, ids, site, y = cohort()
    x = features(cases)
    all_scores = {}
    for i, c in enumerate(CENTERS):
        tr = np.flatnonzero((site != c) & (np.arange(len(ids)) < 475))
        te = np.flatnonzero((site == c) & (np.arange(len(ids)) >= 180))
        data = x[np.r_[tr, te]]
        n = len(tr)
        z, raw, _ = projections(data, n, 16)
        heads = [logistic(0.01).fit(z[:n, j], y[tr]) for j in range(3)]
        rng = np.random.default_rng(20261214 + i)
        ps = []
        for rep in range(21):
            a = z[:n].copy()
            if rep:
                for center in np.unique(site[tr]):
                    s = np.flatnonzero(site[tr] == center)
                    a[s, 2] = a[rng.permutation(s), 2]
            r = gpa(a)
            ps.append(
                [
                    heads[j].predict_proba(z[n:, k] @ r[k] @ r[j].T)[:, 1]
                    for k, j in [(0, 1), (1, 0)]
                ]
            )
        for group, sl in BLOCKS.items():
            mask = (te >= sl.start) & (te < (sl.stop or len(ids)))
            with np.load(OUT / f"{group}_{c}.npz") as f:
                p = f["p"]
                yy = f["y"]
                vals = np.array(ps)[:, :, mask]
                np.testing.assert_allclose(vals[0], p[[0, 2], 3], atol=1e-8)
                counts = np.vstack(
                    [np.ones(len(yy)), bootstrap_counts(yy, site[te[mask]], 5000, 198427 + i)]
                )

                def auc(v):
                    return weighted_rank_metrics(yy, v, counts)[0]

                delta = [
                    np.mean([auc(p[k, 3]) - auc(p[k, 2]) for k in pair], 0)
                    for pair in [(0, 2), (1, 4), (3, 5)]
                ]
                matched = np.mean([auc(s) for s in vals[0]], 0)
                shuffled = np.mean([auc(s) for s in vals[1:].reshape(-1, len(yy))], 0)
                ridge = np.mean([auc(p[k, 1]) for k in (0, 2)], 0)
                full = []
                for k, j in DIR:
                    u = raw[:n, k]
                    v = raw[:n, j]
                    w = raw[n:, k][mask]
                    for_model = normalize(w @ polar(u.T @ v)) @ normalize(raw[n:, j][mask]).T
                    full.append((for_model.argmax(1) == np.arange(len(yy))).mean())
                all_scores.setdefault(group, []).append((delta, matched, shuffled, ridge, full))
                np.savez_compressed(OUT / f"shuffle_{group}_{c}.npz", p=vals, ids=ids[te[mask]])
    out = {}
    for group, items in all_scores.items():
        d, m, s, r, t = [np.mean(v, 0) for v in zip(*items, strict=True)]
        out[group] = dict(
            adjusted=[np.quantile(v[1:], [0.025 / 3, 1 - 0.025 / 3]).tolist() for v in d],
            matched=ci(m),
            shuffle=ci(s),
            vs_shuffle=ci(m - s),
            ridge=ci(r),
            vs_ridge=ci(m - r),
            full_pw=t.tolist(),
        )
    (OUT / "bridge.json").write_text(json.dumps(out, indent=2))
    print(out)


if __name__ == "__main__":
    with threadpool_limits(1):
        main()
