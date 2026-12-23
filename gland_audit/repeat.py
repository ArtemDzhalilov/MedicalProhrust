"""Independent replication using fixed ProViCNet features and the original splits."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from medicalprohrust.experiments import classical as cl
from medicalprohrust.experiments.alignment import Alignment
from scripts.loco_stats import estimate, metrics
from audit import out as report,cache as out,features
import sys, torch

def run():
    torch.set_num_threads(1)
    base = Path("outputs/single_center_gcpa")
    cfg = json.loads((base / "config.json").read_text())
    z = np.load(base / "pred.npz")
    old = np.load("outputs/single_center_comparison/pred.npz")
    for field in ("case","site","fold","y"):
        np.testing.assert_array_equal(z[field],old[field])
    keys, s = z["case"], z["site"]
    control = "--control" in sys.argv
    if control:
        x = np.stack([np.load(features(k))["t"].mean(axis=1,dtype=float) for k in keys])[:,[0,2,1]]
        assert hashlib.sha256(x.tobytes()).hexdigest()==cfg["features"]
    else:
        views = ["t2w","hbv","adc"]
        data, counts = [], []
        for k in keys:
            with np.load(out / "masked" / (k+".npz")) as f:
                data.append([f[v] for v in views])
                counts.append([len(f[v+"_scores"]) for v in views])
                assert all(len(f[v+"_scores"])==min(f[v+"_n"],26) for v in views)
        x = np.stack(data)
        assert np.isfinite(x).all() and np.min(counts)>0
        cfg["features"]=hashlib.sha256(x.tobytes()).hexdigest()
        n = pd.DataFrame(counts,columns=views)
        n["site"]=s
        n.groupby("site").agg(["min","mean",lambda a: (a<26).sum()]).to_csv(report/"counts.csv")
        print(np.min(counts,0),(np.array(counts)<26).sum(0),flush=True)
    y,fold,sites = z["y"],z["fold"],np.unique(s)
    names = ["GCPA", "RAW", "Weighted", "Stacking"]
    np.testing.assert_array_equal(names,old["models"])
    np.testing.assert_array_equal(sites,old["sources"])
    preds = np.full((4, 3, len(y)), np.nan)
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
        u,v,w = [raw._preprocess(q0) for q0 in (a,b,q)]
        ps,cs = [],[]
        for seed in cfg["seeds"]:
            m = Alignment("GCPA",seed,standardize=False,max_iter=20,gcpa_rescale=True).fit(u)
            g = cl.select_linear(m.transform(u),ya,m.transform(v),yb)
            ps.append(g["model"].predict(m.transform(w)))
            cs.append(g["selected_C"])
        preds[0,i,te] = np.mean(ps,axis=0)[:,-1]
        r["C"]=cs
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
    if control:
        print("Largest prediction error",abs(preds-old["p"]).max())
        np.testing.assert_allclose(preds,old["p"],atol=1e-8)
        return
    baseline=old["p"]
    np.savez(
        out / "pred.npz", p=preds, models=names, sources=sites, case=keys, y=y, site=s, fold=fold
    )
    cfg.update(
        mask="Bosma22b AND Guerbet23, min(26,eligible)",
        models=names,
        evaluation="full only",
        selection="original mean-missing protocol",
    )
    (out / "config.json").write_text(json.dumps(cfg))
    rng = np.random.default_rng(cfg["bootstrap"])
    n = cfg["B"]
    auc = np.zeros((3, 3, 4, n + 1))
    orig = np.zeros_like(auc)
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
                    orig[i,j,m] += metrics(yy,baseline[m,i,ix],w)[0]/5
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
    df.to_csv(report / "transfer.csv", index=False)
    t = pd.DataFrame(
        tests,
        columns="source target other loss_advantage lo hi p external_advantage ext_lo ext_hi".split(),
    ).sort_values("p")
    t["holm"] = (t.p * np.arange(len(t), 0, -1)).cummax().clip(upper=1)
    t.to_csv(report / "paired.csv", index=False)
    before = np.stack([orig[i,j] for i,j in pairs])
    deltas=[]
    for ix,(c,d) in enumerate([(sites[i],sites[j]) for i,j in pairs]+[("Mean","Mean")]):
        a,b = (before[ix],dst[ix]) if ix<6 else (before.mean(0),dst.mean(0))
        for m,name in enumerate(names):
            deltas.append([c,d,name,a[m,0],b[m,0],*estimate(b[m]-a[m])])
    change=pd.DataFrame(deltas,columns="source target model before after delta lo hi".split())
    change.to_csv(report/"change.csv",index=False)
    print(change.round(4).to_string(index=False))
    print(df.tail(4).round(4).to_string(index=False))

if __name__=="__main__":
    with threadpool_limits(1):
        run()
