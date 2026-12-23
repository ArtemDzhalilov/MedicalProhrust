"""PI-CAI LOCO on the volume cache. Run from repository root."""

import hashlib
import json
import platform
from pathlib import Path

import numpy as np
import scipy
import sklearn
import torch
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits

from medicalprohrust.experiments import classical as cl
from medicalprohrust.experiments import gcpa_fusion as fusion
from medicalprohrust.experiments.alignment import Alignment
from scripts.t2_six import OUT as CACHE
from scripts.t2_six import inputs

OUT = Path("outputs/loco_gcpa")
CFG = json.loads(Path("configs/gcpa_fusion.json").read_text())
SEED = 198427


def adapt(a, b, q, coral):
    def power(x, p):
        d, v = np.linalg.eigh(np.cov(x.T) + np.eye(x.shape[1]))
        return (v * d**p) @ v.T

    z = q - b.mean(0)
    if coral:
        z = z @ power(b, -0.5) @ power(a, 0.5)
    else:
        z = z * (a.std(0) / np.maximum(b.std(0), 1e-6))
    return z + a.mean(0)


def run():
    OUT.mkdir(exist_ok=True)
    keys, x, s, _, meta = inputs("full")
    x = x[:, [0, 2, 1]]
    y = np.array([int(meta[k]["case_ISUP"]) >= 2 for k in keys], int)
    assert y.sum() == 419 and len(set(k.split("_")[0] for k in keys)) == 1476
    assert all(len(np.unique(u, axis=0)) == len(x) for u in x.transpose(1, 0, 2))
    names = ["RAW", "GPA", "GCPA", "Weighted", "Stacking", "Fusion", "Norm", "CORAL"]
    pred = {k: np.full((len(x), 7), np.nan) for k in names}
    pool = np.zeros(len(y), bool)
    info = dict(
        seed=SEED,
        config=CFG,
        pca=16,
        ridge=1,
        adapt_n=100,
        variant="E4",
        versions=[
            platform.python_version(),
            np.__version__,
            torch.__version__,
            sklearn.__version__,
            scipy.__version__,
        ],
        features=hashlib.sha256(x.tobytes()).hexdigest(),
        folds={},
    )
    for i, c in enumerate(sorted(set(s))):
        print(c, flush=True)
        src = np.flatnonzero(s != c)
        tr, va = next(
            StratifiedKFold(5, shuffle=True, random_state=CFG["split_seed"] + i).split(
                src, np.char.add(s[src], y[src].astype(str))
            )
        )
        tr, va = src[tr], src[va]
        te = np.flatnonzero(s == c)
        ad = np.random.default_rng(SEED + i).permutation(te)[:100]
        pool[ad] = True
        ev = te[~pool[te]]
        assert np.array_equal(np.sort(np.r_[tr, va, ad, ev]), np.arange(len(y)))
        a, b, q = x[tr], x[va], x[te]
        ya, yb = y[tr], y[va]
        rec = info["folds"][c] = {
            k: v.tolist() for k, v in dict(train=tr, val=va, adapt=ad, eval=ev).items()
        }
        prep = Alignment("RAW", pca_dim=16).fit(a)
        u, v, w, h, e = [prep._preprocess(t) for t in (a, b, q, x[ad], x[ev])]
        extra = {
            name: np.stack([adapt(u[:, j], h[:, j], e[:, j], name == "CORAL") for j in range(3)], 1)
            for name in ["Norm", "CORAL"]
        }
        vals = {k: [] for k in names}
        for name in names[:3]:
            rec[name] = []
            for seed in CFG["seeds"] if name == "GCPA" else [11]:
                m = Alignment(name, seed, standardize=False, max_iter=20, gcpa_rescale=True).fit(u)
                r = cl.select_linear(m.transform(u), ya, m.transform(v), yb)
                rec[name].append(r["trials"])
                vals[name].append(r["model"].predict(m.transform(w)))
                if name == "GCPA":
                    for k, t in extra.items():
                        vals[k].append(r["model"].predict(m.transform(t)))
        p = cl.UnimodalProbes().fit(a, ya, b, yb)
        weights, _ = cl.select_ensemble_weights(yb, p.probabilities(b))
        rec.update(weights=weights.tolist(), probe_C=p.c_values, stack=[], fusion=[])
        vals["Weighted"].append(cl.probability_ensemble(p.probabilities(q), weights))
        g = Alignment("GPA", pca_dim=128, max_iter=20).fit(a)

        def tensors(t):
            return torch.Tensor(g.standardizer_.transform(t)), torch.Tensor(g.transform(t))

        ta, tb, tq = map(tensors, (a, b, q))
        for seed in CFG["seeds"]:
            oof, fold = cl.oof_probe_logits(a, ya, p.c_values, seed)
            stack, _, grid = cl.select_stacking(oof, ya, p.logits(b), yb)
            rec["stack"].append([fold.tolist(), grid])
            vals["Stacking"].append(stack.predict(p.logits(q)))
            net, log = fusion.train(
                "E4", CFG, seed, (*ta, torch.Tensor(ya)), (*tb, torch.Tensor(yb))
            )
            rec["fusion"].append(log)
            vals["Fusion"].append(fusion.predict(net, *tq))
        for k, t in vals.items():
            pred[k][ev if k in extra else te] = np.mean(t, axis=0, dtype=float)
        (OUT / "config.json").write_text(json.dumps(info, indent=1))
    for k, t in pred.items():
        assert np.isfinite(t[~pool] if k in extra else t).all()
    np.savez(OUT / "pred.npz", case=keys, site=s, y=y, pool=pool, **pred)
    np.savez(
        OUT / "audit.npz",
        norm=np.linalg.norm(x, axis=2),
        age=[meta[k]["patient_age"] for k in keys],
        year=[meta[k]["mri_date"][:4] for k in keys],
        centroids=[x[s == c].mean(0) for c in sorted(set(s))],
    )
    files = [
        CACHE / "inputs.json",
        *OUT.glob("*.npz"),
        OUT / "config.json",
        *Path("medicalprohrust/experiments").glob("*.py"),
        *map(
            Path,
            [
                "scripts/loco_gcpa.py",
                "scripts/t2_six.py",
                "scripts/stitch_clinical.py",
                "scripts/t2_expand.py",
            ],
        ),
    ]
    (OUT / "hashes.json").write_text(
        json.dumps({str(f): hashlib.sha256(f.read_bytes()).hexdigest() for f in files}, indent=2)
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    with threadpool_limits(1):
        run()
