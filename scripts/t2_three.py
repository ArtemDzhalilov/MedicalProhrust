"""One MRI encoder, three fixed heads; compare at matched false-positive counts."""

import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from scripts.stitch_clinical import (
    BLOCKS,
    DIR,
    NAMES,
    Alignment,
    cohort,
    digest,
    features,
    gpa,
    locked_threshold,
    logistic,
)
from scripts.stitch_clinical import OUT as REF
from scripts.stitch_stats import CENTERS, bootstrap_counts, ci, weighted_rank_metrics

OUT = Path("outputs/t2_three")
KEYS = ["native", "bag", "cross"]


def train(x, y, site, single_input, view=0):
    a = Alignment("RAW", pca_dim=16).fit(x)
    z = a._preprocess(x)
    w = ((single_input - a.standardizer_.mean_[view]) / a.standardizer_.scale_[view]) @ a.pca_[view]
    r = gpa(z)
    heads = [logistic(0.01).fit(z[:, j], y) for j in range(3)]
    cut = locked_threshold(y, heads[view].predict_proba(z[:, view])[:, 1])
    p = np.stack(
        [
            heads[j].predict_proba(w if j == view else w @ r[view] @ r[j].T)[:, 1]
            for j in [view] + [j for j in range(3) if j != view]
        ]
    )
    strata = [np.flatnonzero((site == c) & (y == k)) for c in np.unique(site) for k in [0, 1]]

    def single(seed):
        rng = np.random.default_rng(seed)
        idx = np.concatenate([rng.choice(s, len(s)) for s in strata])
        return logistic(0.01).fit(z[idx, view], y[idx]).predict_proba(w)[:, 1]

    bag = np.stack([single(s) for s in [13, 37, 73, *range(1000, 1090)]]).reshape(31, 3, -1).mean(1)
    return p, bag, cut


def matched(v, y, fp):
    neg = np.sort(v[y == 0])[::-1]
    assert 0 < fp < len(neg) and neg[fp - 1] > neg[fp]
    lo = v > neg[fp]
    hi = v >= neg[fp - 1]
    assert lo[y == 0].sum() == hi[y == 0].sum() == fp
    return lo, hi


def main(view=0, common=False, destination=None):
    out = destination or Path("outputs") / (
        NAMES[view].lower() + "_three" + ("_common" if common else "")
    )
    directions = [i for i, (source, _) in enumerate(DIR) if source == view]
    out.mkdir(exist_ok=True, parents=True)
    _, cases, ids, site, y = cohort()
    x = features(cases)
    scores = np.full((35, len(ids)), np.nan)
    cuts = {}
    for c in CENTERS:
        tr = np.flatnonzero(site[:475] != c)
        te = np.flatnonzero((site == c) & (np.arange(len(ids)) >= 180))
        p, bag, cut = train(x[tr], y[tr], site[tr], x[te, view], view)
        scores[:, te] = np.vstack([p[0], bag[0], p.mean(0), p[1:], bag[1:]])
        cuts[c] = float(cut)
    report = {
        "hashes": {
            str(f): digest(f)
            for f in [
                Path(__file__),
                Path("docs/t2_three_protocol.md"),
                Path("docs/adc_hbv_three_protocol.md"),
                REF / "run.json",
            ]
        }
    }
    for group, sl in BLOCKS.items():
        idx = np.arange(len(y))[sl]
        centers = {}
        aucs = []
        miss = []
        ranges = []
        sens = []
        decisions = np.zeros((3, len(idx)), bool)
        for i, c in enumerate(CENTERS):
            sel = site[idx] == c
            k = idx[sel]
            t = y[k]
            v = scores[:, k]
            with np.load(REF / f"{group}_{c}.npz") as prev:
                np.testing.assert_array_equal(prev["ids"], ids[k])
                np.testing.assert_allclose(
                    v[[0, 3, 4]],
                    np.vstack([prev["native"][view], prev["p"][directions, 3]]),
                    atol=1e-9,
                    rtol=0,
                )
                np.testing.assert_allclose(cuts[c], prev["cuts"][view], atol=1e-9)
                common_fp = int((prev["native"][0, t == 0] >= prev["cuts"][0]).sum())
            native = v[0] >= cuts[c]
            fp = common_fp if common else int(native[t == 0].sum())
            bounds = np.array([matched(a, t, fp) for a in v])
            d = bounds[:3, 0].copy()
            if not common:
                d[0] = native
            decisions[:, sel] = d
            assert np.all(d[:, t == 0].sum(1) == fp)
            m = (~d[:, t == 1]).sum(1)
            miss.append(m)
            ranges.append((~bounds[:3, :, t == 1]).sum(2))
            counts = np.vstack([np.ones(len(t)), bootstrap_counts(t, site[k], 5000, 198427 + i)])
            a = np.array([weighted_rank_metrics(t, u, counts)[0] for u in v[:3]])
            np.testing.assert_allclose(a[:, 0], [roc_auc_score(t, u) for u in v[:3]])
            aucs.append(a)
            sens.append(
                [
                    [roc_auc_score(t, u), int((~b[t == 1]).sum())]
                    for u, b in zip(v[5:], bounds[5:, 0], strict=True)
                ]
            )
            centers[c] = dict(fp=fp, miss=m.tolist(), auc=a[:, 0].tolist(), cut=cuts[c])
        macro = np.mean(aucs, 0)
        reps = np.stack(sens)
        alt = np.column_stack([reps[:, :, 0].mean(0), reps[:, :, 1].sum(0)])
        positives = decisions[:, y[idx] == 1]
        r = dict(
            centers=centers,
            fp=sum(v["fp"] for v in centers.values()),
            positive=int(y[idx].sum()),
            miss=np.sum(miss, 0).tolist(),
            ranges=np.sum(ranges, 0).tolist(),
            auc=[ci(a) for a in macro],
            delta=[ci(macro[2] - a) for a in macro[:2]],
            flips=[
                [int((~v & positives[2]).sum()), int((v & ~positives[2]).sum())]
                for v in positives[:2]
            ],
            bag_repeats=np.percentile(alt, [0, 50, 100], axis=0).tolist(),
        )
        report[group] = r
        print(
            NAMES[view],
            common,
            group,
            r["miss"],
            np.round(macro[:, 0], 4),
            r["fp"],
            r["bag_repeats"][1],
            r["ranges"],
            np.round(r["delta"][0], 4),
        )
        np.savez_compressed(
            out / f"{group}.npz",
            ids=ids[idx],
            y=y[idx],
            site=site[idx],
            decisions=decisions,
            keys=KEYS,
            scores=scores[:3, idx],
            transfers=scores[3:5, idx],
            repeats=scores[5:, idx],
        )
    (out / "report.json").write_text(
        json.dumps(
            dict(order=KEYS, input=NAMES[view], common_t2_budget=common, **report),
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    with threadpool_limits(1):
        import sys

        if len(sys.argv) == 1:
            main()
        else:
            for name in sys.argv[1:]:
                main(NAMES.index(name))
                main(NAMES.index(name), True)
