"""Diagnostic post-hoc check: do the image transformations damage ADC alone?"""

import csv

import numpy as np
from threadpoolctl import threadpool_limits

from scripts.weighted_stats import ranks, write
from scripts.weighted_study import CENTERS, OUT, STRESS, Alignment, agreement_weights, load, logit


def run():
    x, site, y, n, changes = load(False)
    ref = dict(np.load(OUT / "stress.npz"))
    rows = []
    weights = []
    for i, c in enumerate(CENTERS):
        tr = (site != c) & (np.arange(len(x)) < n)
        te = site[n:] == c
        model = Alignment("GPA", pca_dim=16).fit(x[tr])
        z = np.einsum("nmd,mdr->nmr", model._preprocess(x[tr]), model.rotations_)
        head = logit().fit(z[:, 1], y[tr])
        scores = {}
        for key in ["clean", *STRESS]:
            target = x[n:][te].copy()
            if key != "clean":
                target[:, 1] = changes[key][te]
            q = np.einsum("nmd,mdr->nmr", model._preprocess(target), model.rotations_)
            scores[key] = head.predict_proba(q[:, 1])[:, 1]
            w = agreement_weights(q)[:, 1]
            if key == "clean":
                clean = w
                np.testing.assert_allclose(scores[key], ref["ensemble_A"][0, te], atol=1e-10)
            weights.append([c, key, w.mean(), (w < clean).mean(), (w - clean).mean()])
        rows.append(ranks(y[n:][te], scores, 198427 + i))
    d = {k: np.stack([r[k] for r in rows]) for k in rows[0]}
    d["damaged"] = np.mean([d[k] for k in STRESS], 0)
    for k in [*STRESS, "damaged"]:
        d[k + "-clean"] = d[k] - d["clean"]
    write("adc_only", d)
    with open(OUT / "adc_weight_changes.csv", "w") as f:
        csv.writer(f).writerows(
            [["site", "scenario", "mean_weight", "fraction_decreased", "mean_change"], *weights]
        )


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
