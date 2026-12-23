"""From MedicalProhrust run PYTHONPATH=. .venv/bin/python ../paper_short/scripts/transfer.py."""

import hashlib, json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits
from scripts.t2_six import inputs
from scripts.loco_stats import metrics, estimate
from medicalprohrust.experiments.alignment import Alignment
from medicalprohrust.experiments.classical import select_linear

out = Path("outputs/single_center_gcpa")
out.mkdir(exist_ok=True)
data = Path(__file__).resolve().parents[1] / "data"
cfg = dict(outer=8121, inner=8231, seeds=[11, 29, 47], B=5000, bootstrap=9231, runs=[])


def run():
    keys, x, s, _, meta = inputs("full")
    x = x[:, [0, 2, 1]]
    cfg["features"] = hashlib.sha256(x.tobytes()).hexdigest()
    assert (
        cfg["features"] == json.loads(Path("outputs/loco_gcpa/config.json").read_text())["features"]
    )
    assert len({k.split("_")[0] for k in keys}) == 1476
    y = np.array([int(meta[k]["case_ISUP"]) >= 2 for k in keys], int)
    sites = np.unique(s)
    fold = np.full(len(s), -1)
    for i, c in enumerate(sites):
        ix = np.flatnonzero(s == c)
        for k, (_, test) in enumerate(
            StratifiedKFold(5, shuffle=True, random_state=8121 + i).split(ix, y[ix])
        ):
            fold[ix[test]] = k
    assert min(fold) == 0
    p = np.full((3, len(s), 7), np.nan)
    for i, c in enumerate(sites):
        for k in range(5):
            src = np.flatnonzero((s == c) & (fold != k))
            te = np.flatnonzero(fold == k)
            tr, va = next(
                StratifiedKFold(5, shuffle=True, random_state=8231 + 5 * i + k).split(src, y[src])
            )
            tr, va = src[tr], src[va]
            assert len(np.unique(np.r_[tr, va, te])) == len(src) + len(te)
            prep = Alignment("RAW", pca_dim=16).fit(x[tr])
            u, v, w = [prep._preprocess(x[ix]) for ix in [tr, va, te]]
            ps = []
            cs = []
            for seed in cfg["seeds"]:
                m = Alignment("GCPA", seed, standardize=False, max_iter=20, gcpa_rescale=True).fit(
                    u
                )
                r = select_linear(m.transform(u), y[tr], m.transform(v), y[va])
                ps.append(r["model"].predict(m.transform(w)))
                cs.append(r["selected_C"])
            p[i, te] = np.mean(ps, axis=0)
            cfg["runs"].append(dict(center=c, k=k, train=tr.tolist(), val=va.tolist(), C=cs))
            print(c, k, flush=True)
    assert np.isfinite(p).all()
    np.savez(out / "pred.npz", p=p, y=y, case=keys, site=s, fold=fold)
    (out / "config.json").write_text(json.dumps(cfg))
    rng = np.random.default_rng(9231)
    a = np.zeros((3, 3, 4, 5001))
    for j, c in enumerate(sites):
        for k in range(5):
            ix = (s == c) & (fold == k)
            yy = y[ix]
            w = np.ones((5001, len(yy)), dtype=np.int16)
            for t in (0, 1):
                n = sum(yy == t)
                w[1:, yy == t] = rng.multinomial(n, np.ones(n) / n, 5000)
            for i in range(3):
                for m in range(4):
                    a[i, j, m] += metrics(yy, p[i, ix, m + 3], w)[0] / 5
    rows = []
    ext = []
    for i, c in enumerate(sites):
        for j, d in enumerate(sites):
            v = a[i, j]
            rows.append([c, d, *estimate(v[3]), *estimate(v[3] - a[i, i, 3])])
            if i != j:
                ext.append(v)
    inside = np.mean([a[i, i, 3] for i in range(3)], 0)
    e = np.mean(ext, 0)
    rows.append(["Mean", "internal", *estimate(inside), 0, 0, 0])
    rows.append(["Mean", "external", *estimate(e[3]), *estimate(e[3] - inside)])
    pd.DataFrame(rows, columns="train test auc lo hi delta dl dh".split()).to_csv(
        data / "centers.csv", index=False
    )
    rows = [
        [name, *estimate(v), *estimate(v - e[3])]
        for name, v in zip(["T+H", "T+A", "H+A", "All", "Pairs"], [*e, e[:3].mean(0)])
    ]
    pd.DataFrame(rows, columns="input auc lo hi delta dl dh".split()).to_csv(
        data / "series.csv", index=False
    )
    for f in [out / "pred.npz", out / "config.json", Path(__file__), *data.glob("*.csv")]:
        print(f.name, hashlib.sha256(f.read_bytes()).hexdigest())


if __name__ == "__main__":
    torch.set_num_threads(1)
    with threadpool_limits(1):
        run()
