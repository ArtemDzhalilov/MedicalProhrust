"""Post-hoc mechanism check: replace one view by independent Gaussian features.
No cross-patient image mixing. Match training RMS norm, use 20 independent draws.
"""

import csv

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from scripts.weighted_stats import ranks, write
from scripts.weighted_study import (
    CENTERS,
    OUT,
    SEEDS,
    Alignment,
    WeightedGCPA,
    load,
    logit,
    representations,
)


def run():
    x, site, y, _, _ = load(True)
    ref = dict(np.load(OUT / "full.npz"))
    rows = []
    records = []
    methods = ["gcpa", "weighted", "gcpa_norm", "weighted_norm", "gpa"]
    for i, c in enumerate(CENTERS):
        t = site == c
        tr = ~t
        a = Alignment("GPA", pca_dim=16).fit(x[tr])
        z = np.einsum("nmd,mdr->nmr", a._preprocess(x), a.rotations_)
        clean = z[t]
        m = np.ones(3, bool)
        vals = {}
        for r, seed in enumerate(SEEDS):
            common = dict(pca_dim=16, seed=seed)
            pair = Alignment("GCPA", **common).fit(x[tr]), WeightedGCPA(**common).fit(x[tr])
            train, _ = representations(z[tr], m, pair)
            models = {name: logit().fit(train[name], y[tr]) for name in methods}
            true, w0 = representations(clean, m, pair)
            for name in methods:
                np.testing.assert_allclose(
                    models[name].decision_function(true[name]), ref[name + "_TAH"][r, t], atol=1e-6
                )
            for j, s in enumerate("TAH"):
                rng = np.random.default_rng(9981 + 10 * i + j)
                rms = np.sqrt(np.mean(z[tr, j] ** 2))
                for b in range(20):
                    q = clean.copy()
                    q[:, j] = rng.normal(size=q[:, j].shape) * rms
                    features, w = representations(q, m, pair)
                    if r == 0:
                        records.append(
                            [
                                c,
                                s,
                                b,
                                w0[:, j].mean(),
                                w[:, j].mean(),
                                (np.argmin(w, axis=1) == j).mean(),
                            ]
                        )
                    for name in methods:
                        vals.setdefault(name + "_" + s, []).append(
                            models[name].decision_function(features[name])
                        )
        for name in methods:
            vals[name + "_clean"] = ref[name + "_TAH"][:, t]
        rows.append(ranks(y[t], vals, 198427 + i))
        print(c, flush=True)
    d = {k: np.stack([v[k] for v in rows]) for k in rows[0]}
    for name in methods:
        d[name + "_failure"] = np.mean([d[name + "_" + s] for s in "TAH"], axis=0)
        d[name + "_loss"] = d[name + "_clean"] - d[name + "_failure"]
    for suffix in ["", "_norm"]:
        for s in ["T", "A", "H", "failure", "loss"]:
            d["delta" + suffix + "_" + s] = (
                d["weighted" + suffix + "_" + s] - d["gcpa" + suffix + "_" + s]
            )
    write("failure", d)
    with open(OUT / "failure_weights.csv", "w") as f:
        csv.writer(f).writerows(
            [["site", "series", "draw", "weight_clean", "weight_noise", "fraction_min"], *records]
        )


if __name__ == "__main__":
    torch.set_num_threads(1)
    with threadpool_limits(1):
        run()
