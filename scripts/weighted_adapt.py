"""Frozen source feature maps. Compare refitting on source + local vs local alone."""

import numpy as np
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from scripts.weighted_stats import ranks, write
from scripts.weighted_study import CENTERS, OUT, SEEDS, load, logit

BUDGETS = (5, 10, 25, 50, 100, 200)


def run():
    x, site, y, _, _ = load(True)
    ref = dict(np.load(OUT / "full.npz"))
    np.testing.assert_array_equal(y, ref["y"])
    np.testing.assert_array_equal(site, ref["site"])
    centers = []
    for i, c in enumerate(CENTERS):
        t = site == c
        raw = x[t].reshape(t.sum(), -1)
        labels = y[t]
        sources = []
        for seed in SEEDS:
            tr = dict(np.load(OUT / f"train_{c}_{seed}.npz"))
            te = dict(np.load(OUT / f"test_{c}_{seed}.npz"))
            np.testing.assert_array_equal(labels, te["y"])
            np.testing.assert_array_equal(y[~t], tr["y"])
            sources.append((tr, te))
        blocks = []
        for b, (pool, idx) in enumerate(KFold(5, shuffle=True, random_state=198427 + i).split(raw)):
            pred = {k + "0": ref[k + "_TAH"][:, t][:, idx] for k in ["gcpa", "weighted", "concat"]}
            for r in range(20):
                order = np.random.default_rng(198427 + 1000 * r + 10 * i + b).permutation(pool)
                assert len(order) >= 200 and not np.intersect1d(order, idx).size
                for n in BUDGETS:
                    chosen = order[:n]
                    target = labels[chosen]
                    z = StandardScaler().fit(raw[chosen]).transform(raw)
                    local = (
                        logit().fit(z[chosen], target).decision_function(z[idx])
                        if np.unique(target).size > 1
                        else np.zeros(len(idx))
                    )
                    pred.setdefault("local" + str(n), []).append(local)
                    for j, (tr, te) in enumerate(sources):
                        for name in ["weighted", "gcpa", "concat"]:
                            if name == "concat" and j:
                                continue
                            f = np.vstack((tr[name], te[name][chosen]))
                            a = (
                                logit()
                                .fit(f, np.r_[tr["y"], target])
                                .decision_function(te[name][idx])
                            )
                            pred.setdefault(name + str(n), []).append(a)
            block = ranks(labels[idx], pred, 198527 + 5 * i + b)
            blocks.append(block)
            print(c, b, flush=True)
        centers.append({k: np.mean([q[k] for q in blocks], 0) for k in blocks[0]})
    d = {k: np.stack([v[k] for v in centers]) for k in centers[0]}
    for n in BUDGETS:
        for name in ["gcpa", "weighted", "concat"]:
            d[name + str(n) + "-zero"] = d[name + str(n)] - d[name + "0"]
            d[name + str(n) + "-local"] = d[name + str(n)] - d["local" + str(n)]
        d["weighted-gcpa" + str(n)] = d["weighted" + str(n)] - d["gcpa" + str(n)]
    write("adapt", d)


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
