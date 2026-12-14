"""PI-CAI exploratory reanalysis. Run from MedicalProhrust via python -m scripts.final_series."""

import json
from itertools import permutations
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from scripts.stitch_clinical import gpa, logistic, polar, projections
from scripts.t2_six import CENTERS, bootstrap_counts, ci, inputs, weighted_rank_metrics

OUT = Path("outputs/final_series")
VIEWS = ["T", "A", "H", "TA", "TH", "AH", "TAH"]
PAIRS = ["".join(p) for p in permutations("TAH", 2)]


def predict(x, y, train, test, site):
    n = len(train)
    z, raw, pc = projections(np.vstack((x[train], x[test])), n, 16)
    r = gpa(z[:n])
    q = np.stack([z[:, j] @ r[j] for j in range(3)], axis=1)

    def fit(a):
        return logistic(0.01).fit(a[:n], y[train])

    def score(head, a):
        return head.predict_proba(a)[:, 1]

    heads = [fit(z[:, j]) for j in range(3)]
    shared = fit(q.mean(1))
    native = np.stack([score(h, z[:, j]) for j, h in enumerate(heads)], axis=1)
    pred = {}
    for v in VIEWS:
        sel = ["TAH".index(c) for c in v]
        a = z[:, sel].reshape(len(z), -1)
        pred["concat_" + v] = score(fit(a), a)
        pred["mean_" + v] = native[:, sel].mean(1)
        pred["shared_" + v] = score(shared, q[:, sel].mean(1))
    for p in PAIRS:
        i, j = map("TAH".index, p)
        u, w = z[:n, i], z[:n, j]
        pred["direct_" + p] = score(heads[j], raw[:, i] @ pc[j])
        pred["pair_" + p] = score(heads[j], z[:, i] @ polar(u.T @ w))
        pred["ridge_" + p] = score(
            heads[j], z[:, i] @ np.linalg.solve(u.T @ u + np.eye(16), u.T @ w)
        )
        pred["gpa_" + p] = score(heads[j], q[:, i] @ r[j].T)
    for i in "TAH":
        pred["cross_" + i] = np.mean(
            [pred["mean_" + i]] + [pred["gpa_" + i + j] for j in "TAH" if i != j], 0
        )
    strata = [
        train[(site[train] == c) & (y[train] == k)] for c in np.unique(site[train]) for k in (0, 1)
    ]
    idx = []
    for seed in [13, 37, 73]:
        rng = np.random.default_rng(seed)
        idx.append(np.searchsorted(train, np.concatenate([rng.choice(a, len(a)) for a in strata])))
    for i, c in enumerate("TAH"):
        pred["bag_" + c] = np.mean(
            [score(logistic(0.01).fit(z[j, i], y[train[j]]), z[:, i]) for j in idx], 0
        )
    return pred


def main(mode):
    OUT.mkdir(exist_ok=True, parents=True)
    keys, x, site, old, meta = inputs("full")
    grade = np.array([int(meta[k]["case_ISUP"]) for k in keys])
    y = (grade >= 2).astype(int)
    np.testing.assert_array_equal(y[:644], old)
    np.testing.assert_array_equal(y, [{"YES": 1, "NO": 0}[meta[k]["case_csPCa"]] for k in keys])
    assert x.shape == (1476, 3, 384) and set(site) == set(CENTERS)
    full = mode == "full"
    ix = np.arange(len(y))
    mask = (ix >= 0) if full else (ix >= 644)
    pool = (ix >= 0) if full else (ix < 475)
    print(mode, np.bincount(grade[mask]))
    out = {"centers": {}, "models": {}, "delta": {}, "transfer": {}}
    aucs = {}
    dec = {}
    locked = {}
    cuts = {}
    oof = {}
    for i, c in enumerate(CENTERS):
        tr = np.flatnonzero((site != c) & pool)
        te = np.flatnonzero((site == c) & mask)
        t = y[te]
        assert not set(tr) & set(te)
        pred = predict(x, y, tr, te, site)
        cnt = np.vstack([np.ones(len(t)), bootstrap_counts(t, site[te], 5000, 198427 + i)])
        out["centers"][c] = [
            len(te),
            int(t.sum()),
            int((grade[te] >= 3).sum()),
            int((t == 0).sum() // 5),
        ]
        for k, p in pred.items():
            a, s = p[: len(tr)], p[len(tr) :]
            assert np.isfinite(p).all()
            oof.setdefault(k, np.full(len(y), np.nan))[te] = s
            auc = weighted_rank_metrics(t, s, cnt)[0]
            np.testing.assert_allclose(auc[0], roc_auc_score(t, s))
            aucs.setdefault(k, []).append(auc)
            limit = int((t == 0).sum() // 5)
            b = np.sort(s[t == 0])[::-1][limit]
            h = np.sort(a[y[tr] == 0])[::-1][int((y[tr] == 0).sum() // 5)]
            assert (s[t == 0] > b).sum() == limit
            cuts.setdefault(k, []).append([float(b), float(h)])
            dec.setdefault(k, np.zeros(len(y), bool))[te] = s > b
            locked.setdefault(k, np.zeros(len(y), bool))[te] = s > h
    for mapping in (oof, dec, locked):
        for k in mapping:
            mapping[k] = mapping[k][mask]
            assert np.isfinite(mapping[k]).all()
    grade, y, site = grade[mask], y[mask], site[mask]
    with np.load(f"outputs/t2_six/{mode}.npz") as prev:
        np.testing.assert_array_equal(prev["ids"], np.array([k[:5] for k in keys])[mask])
        for k, j in [("mean_T", 0), ("bag_T", 1), ("cross_T", -1)]:
            np.testing.assert_allclose(oof[k], prev["pred"][j], atol=1e-10, rtol=0)
            np.testing.assert_array_equal(locked[k], prev["dec"][j])

    def stat(arr):
        a = np.array(arr)
        return dict(auc=ci(a.mean(0)), site=a[:, 0].tolist(), sd=float(a[:, 0].std(ddof=1)))

    def errors(d):
        return [int(d[y == 0].sum()), int((~d[y == 1]).sum()), int((~d[grade >= 3]).sum())]

    for k, arr in aucs.items():
        out["models"][k] = dict(
            **stat(arr), matched=errors(dec[k]), train=errors(locked[k]), thresholds=cuts[k]
        )

    def contrast(k, b):
        new = dec[k] & (y == 1) & ~dec[b]
        lost = dec[b] & (y == 1) & ~dec[k]
        out["delta"][k + " vs " + b] = dict(
            **stat(np.subtract(aucs[k], aucs[b])), gained=int(new.sum()), lost=int(lost.sum())
        )

    for v in VIEWS:
        for m in ["mean", "shared", "concat"]:
            contrast(m + "_" + v, m + "_TAH")
            contrast(m + "_" + v, "mean_" + v)
            contrast(m + "_" + v, "mean_TAH")
    for i in "TAH":
        contrast("cross_" + i, "mean_" + i)
        contrast("cross_" + i, "bag_" + i)
        contrast("cross_" + i, "mean_TAH")
    avg = {
        k: np.mean([aucs[k + "_" + p] for p in PAIRS], 0)
        for k in ["direct", "ridge", "pair", "gpa"]
    }
    avg["native"] = np.mean([aucs["mean_" + v] for v in "TAH"], 0)
    for k, a in avg.items():
        out["transfer"][k] = dict(**stat(a), gpa_minus=stat(avg["gpa"] - a))
    for p in PAIRS:
        contrast("gpa_" + p, "direct_" + p)
    (OUT / f"{mode}.json").write_text(json.dumps(out, indent=2, allow_nan=False))
    np.savez_compressed(OUT / f"{mode}.npz", site=site, grade=grade, **oof)


if __name__ == "__main__":
    with threadpool_limits(1):
        main("frozen")
        main("full")
