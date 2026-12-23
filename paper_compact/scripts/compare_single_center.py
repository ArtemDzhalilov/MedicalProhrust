"""Paired comparison of full-input transfer against frozen single-center GCPA runs."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from medicalprohrust.experiments import classical as cl
from medicalprohrust.experiments.alignment import Alignment
from scripts.loco_stats import estimate, metrics
from scripts.t2_six import inputs

base = Path("outputs/single_center_gcpa")
out = Path("outputs/single_center_comparison")
prev = Path(__file__).resolve().parents[1]


def sha(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()


def run():
    out.mkdir(exist_ok=True)
    hashes = dict(line.split() for line in (prev / "hashes.txt").read_text().splitlines())
    for f in [
        base / "pred.npz",
        base / "config.json",
        prev / "scripts/transfer.py",
        prev / "data/centers.csv",
    ]:
        assert sha(f) == hashes[f.name]
    cfg = json.loads((base / "config.json").read_text())
    z = np.load(base / "pred.npz")
    keys, x, s, _, meta = inputs("full")
    x = x[:, [0, 2, 1]]
    assert cfg["features"] == hashlib.sha256(x.tobytes()).hexdigest()
    assert len({k.split("_")[0] for k in keys}) == 1476
    y = z["y"]
    fold = z["fold"]
    sites = np.unique(s)
    np.testing.assert_array_equal(keys, z["case"])
    np.testing.assert_array_equal(s, z["site"])
    np.testing.assert_array_equal(y, [int(meta[k]["case_ISUP"]) >= 2 for k in keys])
    names = ["GCPA", "RAW", "Weighted", "Stacking"]
    preds = np.full((4, 3, len(y)), np.nan)
    preds[0] = z["p"][:, :, -1]
    for r in cfg["runs"]:
        c, k = r["center"], r["k"]
        i = list(sites).index(c)
        tr, va = np.array(r["train"]), np.array(r["val"])
        te = np.flatnonzero(fold == k)
        np.testing.assert_array_equal(
            np.sort(np.r_[tr, va]), np.flatnonzero((s == c) & (fold != k))
        )
        assert not np.intersect1d(te, np.r_[tr, va]).size and np.isnan(preds[1, i, te]).all()
        a, b, q = x[tr], x[va], x[te]
        ya, yb = y[tr], y[va]
        raw = Alignment("RAW", pca_dim=16).fit(a)
        head = cl.select_linear(raw.transform(a), ya, raw.transform(b), yb)
        preds[1, i, te] = head["model"].predict(raw.transform(q))[:, -1]
        probes = cl.UnimodalProbes().fit(a, ya, b, yb)
        weights, _ = cl.select_ensemble_weights(yb, probes.probabilities(b))
        preds[2, i, te] = cl.probability_ensemble(probes.probabilities(q), weights)[:, -1]
        r.update(
            raw_C=head["selected_C"], probe_C=probes.c_values, weights=weights.tolist(), stack=[]
        )
        ps = []
        for seed in cfg["seeds"]:
            oof, idx = cl.oof_probe_logits(a, ya, probes.c_values, seed)
            stack, _, grid = cl.select_stacking(oof, ya, probes.logits(b), yb)
            ps.append(stack.predict(probes.logits(q))[:, -1])
            r["stack"].append(dict(seed=seed, fold=idx.tolist(), C=stack.c, grid=grid))
        preds[3, i, te] = np.mean(ps, axis=0)
        print(c, k, flush=True)
    assert np.isfinite(preds).all() and 0 <= preds.min() <= preds.max() <= 1
    np.savez(
        out / "pred.npz", p=preds, models=names, sources=sites, case=keys, y=y, site=s, fold=fold
    )
    cfg.update(
        original=hashes,
        models=names,
        evaluation="full only",
        selection="original mean-missing protocol",
    )
    (out / "config.json").write_text(json.dumps(cfg))
    rng = np.random.default_rng(cfg["bootstrap"])
    n = cfg["B"]
    auc = np.zeros((3, 3, 4, n + 1))
    for j, c in enumerate(sites):
        for k in range(5):
            ix = (s == c) & (fold == k)
            yy = y[ix]
            w = np.ones((n + 1, len(yy)), dtype=np.int16)
            for t in (0, 1):
                count = sum(yy == t)
                w[1:, yy == t] = rng.multinomial(count, np.ones(count) / count, n)
            for i in range(3):
                for m in range(4):
                    auc[i, j, m] += metrics(yy, preds[m, i, ix], w)[0] / 5
    old = pd.read_csv(prev / "data/centers.csv")
    np.testing.assert_allclose(
        [estimate(auc[i, j, 0]) for i in range(3) for j in range(3)],
        old.iloc[:9][["auc", "lo", "hi"]].values,
        atol=1e-12,
    )
    rows = []
    tests = []
    pairs = [(i, j) for i in range(3) for j in range(3) if i != j]
    src = np.stack([auc[i, i] for i, j in pairs])
    dst = np.stack([auc[i, j] for i, j in pairs])
    for ix, (c, d) in enumerate([(sites[i], sites[j]) for i, j in pairs] + [("Mean", "Mean")]):
        a, b = (src[ix], dst[ix]) if ix < 6 else (src.mean(0), dst.mean(0))
        loss = a - b
        for m, name in enumerate(names):
            rows.append([c, d, name, *estimate(a[m]), *estimate(b[m]), *estimate(loss[m])])
            if m:
                diff = loss[m] - loss[0]
                p = (1 + sum(abs(diff[1:] - diff[0]) >= abs(diff[0]))) / (n + 1)
                tests.append([c, d, name, *estimate(diff), p, *estimate(b[0] - b[m])])
    df = pd.DataFrame(
        rows,
        columns="source target model internal int_lo int_hi external ext_lo ext_hi loss loss_lo loss_hi".split(),
    )
    df.to_csv(out / "transfer.csv", index=False)
    t = pd.DataFrame(
        tests,
        columns="source target other loss_advantage lo hi p external_advantage ext_lo ext_hi".split(),
    ).sort_values("p")
    t["holm"] = (t.p * np.arange(len(t), 0, -1)).cummax().clip(upper=1)
    t.to_csv(out / "paired.csv", index=False)
    print(
        df[["source", "target", "model", "internal", "external", "loss"]]
        .round(4)
        .to_string(index=False)
    )
    print(t[(t.source == "Mean") | (t.holm < 0.05)].round(5).to_string(index=False))
    files = [
        Path(__file__),
        Path("scripts/loco_stats.py"),
        *Path("medicalprohrust/experiments").glob("*.py"),
        out / "config.json",
        out / "pred.npz",
        *out.glob("*.csv"),
    ]
    (out / "hashes.json").write_text(json.dumps({str(f): sha(f) for f in files}, indent=2))


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
