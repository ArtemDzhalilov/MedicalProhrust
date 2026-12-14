"""Centres and directions receive equal weights. Resampling unit is the patient."""

import json

import numpy as np
from sklearn.metrics import roc_auc_score

from scripts.run_local_lesion_probe import bootstrap_counts, ci, weighted_rank_metrics
from scripts.stitch_clinical import BLOCKS, BUDGET, DIR, METHODS, NAMES, OUT, cohort

CENTERS = ["PCNN", "RUMC", "ZGT"]


def analyze(group):
    _, _, ids, site, labels = cohort()
    idx = np.arange(len(ids))[BLOCKS[group]]
    folds = []
    add = []
    retr = []
    oper = []
    centers = {}
    for i, c in enumerate(CENTERS):
        with np.load(OUT / f"{group}_{c}.npz") as f:
            y, p, nat, cut = f["y"], f["p"], f["native"], f["cuts"]
            target = idx[site[idx] == c]
            np.testing.assert_array_equal(f["ids"], ids[target])
            np.testing.assert_array_equal(y, labels[target])
            np.testing.assert_array_equal(f["source"], ids[:475][site[:475] != c])
            counts = np.vstack(
                [np.ones(len(y)), bootstrap_counts(y, site[target], 5000, 198427 + i)]
            )

            def auc(v):
                a = weighted_rank_metrics(y, v, counts)[0]
                assert abs(roc_auc_score(y, v) - a[0]) < 1e-10
                return a

            def table(v):
                assert np.isfinite(v).all() and v.min() >= 0 and v.max() <= 1
                return np.stack([auc(a) for a in v.reshape(-1, len(y))]).reshape(*v.shape[:-1], -1)

            native = table(nat)
            metrics = table(p)
            allv = table(f["add"]).mean(1)
            add.append(allv)
            retr.append(f["retrieval"])

            def miss(v, threshold):
                return [
                    int(np.sum((v < threshold) & (y == 1))),
                    int(np.sum((v >= threshold) & (y == 0))),
                ]

            op = np.array(
                [miss(nat[0], cut[0]), miss(nat[1], cut[1])] + [miss(v, cut[1]) for v in p[0]]
            )
            oper.append(op)
            centers[c] = dict(
                n=len(y),
                positive=int(y.sum()),
                aucs=metrics[..., 0].tolist(),
                native=native[:, 0].tolist(),
                ensemble=auc(nat.mean(0))[0],
                cuts=cut.tolist(),
                op=op.tolist(),
                retrieval=f["retrieval"].tolist(),
                add=allv[..., 0].tolist(),
            )
            folds.append((metrics, native, auc(nat.mean(0))))
    a, n, e = [np.mean(v, 0) for v in zip(*folds, strict=True)]
    m = a.mean(0)
    w = np.mean(add, 0)
    diffs = {k: ci(m[3] - m[j]) for j, k in enumerate(METHODS)}
    diffs["native"] = ci(m[3] - n.mean(0))
    diffs["GCPA-RAW"] = ci(m[5] - m[0])
    diffs["T2_ADC_vs_T2"] = ci(a[0, 3] - n[0])
    diffs["T2_ADC_vs_ADC"] = ci(a[0, 3] - n[1])
    diffs["T2_ADC_vs_PW"] = ci(a[0, 3] - a[0, 2])
    diffs["T2_ADC_vs_RAW"] = ci(a[0, 3] - a[0, 0])
    pairs = {}
    for i, j in [(0, 1), (0, 2), (1, 2)]:
        pair = a[[DIR.index((i, j)), DIR.index((j, i))]].mean(0)
        pairs[NAMES[i] + "-" + NAMES[j]] = [pair[2, 0], pair[3, 0], *ci(pair[3] - pair[2])]
    return dict(
        centers=centers,
        native=[ci(v) for v in n],
        ensemble=ci(e),
        directions=a[..., 0].tolist(),
        direction_ci=[[ci(z) for z in v] for v in a],
        macro={k: ci(m[j]) for j, k in enumerate(METHODS)},
        diff=diffs,
        pairs=pairs,
        op=np.sum(oper, 0).tolist(),
        retrieval=np.mean(retr, 0).tolist(),
        add={
            str(k): dict(
                average=w[j].mean(0)[:, 0].tolist(),
                per_direction=w[j, :, :, 0].tolist(),
                add_pw=ci((w[j, :, 1] - w[j, :, 0]).mean(0)),
                add_refit=ci((w[j, :, 1] - w[j, :, 2]).mean(0)),
            )
            for j, k in enumerate(BUDGET)
        },
    )


if __name__ == "__main__":
    r = {g: analyze(g) for g in BLOCKS}
    (OUT / "results.json").write_text(json.dumps(r, indent=2, allow_nan=False))
