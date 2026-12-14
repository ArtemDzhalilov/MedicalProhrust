"""PI-CAI frozen-head transfers. All arrows are input -> head."""

import itertools
import json
import platform
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits

from medicalprohrust.experiments.metrics import locked_threshold
from scripts.run_five_hypotheses import BLOCKS, cohort
from scripts.run_five_hypotheses import OUT as CACHE
from scripts.run_local_lesion_probe import Alignment, digest, logistic, polar
from scripts.run_picai_hierarchical_gcpa import correct_views

OUT = Path("outputs/stitch_clinical")
PLAN = Path("docs/stitch_clinical_protocol.md")
NAMES = ["T2", "ADC", "HBV"]
DIR = list(itertools.permutations(range(3), 2))
METHODS = ["RAW", "Ridge", "PW", "GPA", "GCCA", "GCPA"]
BUDGET = [10, 25, 50, 100, 200]


def features(cases):
    x = []
    h = []
    for k in cases:
        with np.load(CACHE / "volume" / (k + ".npz")) as f:
            assert f["t"].shape == (3, 26, 384)
            x.append(f["t"].mean(1, dtype=float))
            h.append(f["hashes"].tolist())
    assert h == json.loads((CACHE / "volumes.json").read_text())["hashes"]
    assert all(len(set(col)) == len(cases) for col in zip(*h, strict=True))
    return np.stack(x)


def gpa(z):
    a = Alignment("GPA", standardize=False, max_iter=500, tol=1e-7).fit(z)
    r = a.rotations_
    np.testing.assert_allclose(
        r.transpose(0, 2, 1) @ r, np.tile(np.eye(z.shape[2]), (z.shape[1], 1, 1)), atol=1e-8
    )
    return r


def projections(x, n, d):
    a = Alignment("RAW", pca_dim=d).fit(x[:n])
    return a._preprocess(x), a.standardizer_.transform(x), a.pca_


def learn(x, y):
    n = len(y)
    z, raw, pc = projections(x, n, 16)
    heads = [logistic(0.01).fit(z[:n, j], y) for j in range(3)]

    def score(v, j):
        return heads[j].predict_proba(v)[:, 1]

    cuts = [locked_threshold(y, score(z[:n, j], j)) for j in range(3)]
    native = np.stack([score(z[n:, j], j) for j in range(3)])
    r = gpa(z[:n])
    g = z.transpose(1, 0, 2) @ r
    g = g.transpose(1, 0, 2)
    a = Alignment("GCCA", standardize=False).fit(z[:n])
    e = a.transform(z[n:]).astype(float)
    corr = [correct_views(g, np.arange(len(g)) < n, seed, {})[0][n:] for seed in (13, 37, 73)]
    sim = []
    pred = []
    for i, j in DIR:
        u, v = z[:n, i], z[:n, j]
        w = z[n:, i]
        t = z[n:, j]
        ridge = np.linalg.solve(u.T @ u + np.eye(16), u.T @ v)
        maps = [
            raw[n:, i] @ pc[j],
            w @ ridge,
            w @ polar(u.T @ v),
            g[n:, i] @ r[j].T,
            e[:, i] @ np.linalg.pinv(a.maps_[j]),
        ]
        cos = [(normalize(m), normalize(t)) for m in maps[:4]] + [
            (normalize(e[:, i]), normalize(e[:, j]))
        ]
        cos.append(
            (
                np.concatenate([c[:, i] for c in corr], axis=1) / np.sqrt(3),
                np.concatenate([c[:, j] for c in corr], axis=1) / np.sqrt(3),
            )
        )
        sim.append(cos)
        corrected = [
            score(c[:, i] @ r[j].T * np.linalg.norm(w, axis=1, keepdims=True), j) for c in corr
        ]
        pred.append([score(m, j) for m in maps] + [np.mean(corrected, axis=0)])
    return np.array(pred), native, np.array(cuts), sim


def add(x, y, center):
    n = len(y)
    base = projections(x, n, 8)[0]
    heads = [logistic(0.01).fit(base[:n, j], y) for j in range(3)]
    out = np.zeros((len(BUDGET), 10, 6, 3, len(x) - n))
    for i in range(3):
        others = [j for j in range(3) if j != i]
        b = base[:n, others]
        r = gpa(b)
        common = sum(b[:, j] @ r[j] for j in range(2)) / 2
        for rep in range(10):
            perm = np.random.default_rng(141226 + 100 * center + rep).permutation(n)
            for k, size in enumerate(BUDGET):
                idx = perm[:size]
                a = x[idx, i]
                mu, sd = a.mean(0), a.std(0).clip(min=1e-9)
                p = np.linalg.svd((a - mu) / sd, full_matrices=False)[2][:8].T
                u = (a - mu) / sd @ p
                w = (x[n:, i] - mu) / sd @ p
                extra = polar(u.T @ common[idx])
                ref = gpa(np.concatenate([b[idx], u[:, None]], axis=1))
                for slot, j in enumerate(others):
                    transforms = [polar(u.T @ b[idx, slot]), extra @ r[slot].T, ref[2] @ ref[slot].T]
                    out[k, rep, DIR.index((i, j))] = [
                        heads[j].predict_proba(w @ v)[:, 1] for v in transforms
                    ]
    return out


def retrieval(sim, sel, y):
    rng = np.random.default_rng(73)
    idx = np.arange(len(y))

    def derange(groups):
        out = []
        for _ in range(20):
            p = idx.copy()
            for group in groups:
                order = rng.permutation(group)
                p[order] = np.roll(order, 1)
            assert np.all(p != idx)
            out.append(p)
        return np.stack(out)

    permutations = [derange([idx]), derange([idx[y == 0], idx[y == 1]])]
    metrics = np.zeros((6, 6, 4))
    for d, methods in enumerate(sim):
        for m, (q, t) in enumerate(methods):
            a = q[sel] @ t[sel].T
            ranks = 1 + (a > a.diagonal()[:, None]).sum(1)
            positive = a.diagonal()
            auc = [
                roc_auc_score(
                    np.repeat([1, 0], [len(y), 20 * len(y)]), np.r_[positive, a[idx, p].ravel()]
                )
                for p in permutations
            ]
            metrics[d, m] = [(ranks == 1).mean(), (ranks <= 5).mean(), *auc]
    return metrics


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(1)
    _, cases, ids, site, y = cohort()
    x = features(cases)
    for index, c in enumerate(np.unique(site)):
        tr = np.flatnonzero((site != c) & (np.arange(len(ids)) < 475))
        te = np.flatnonzero((site == c) & (np.arange(len(ids)) >= 180))
        assert not set(ids[tr]) & set(ids[te])
        data = x[np.r_[tr, te]]
        p, native, cuts, sim = learn(data, y[tr])
        new = add(data, y[tr], index)
        for group, sl in BLOCKS.items():
            sel = (te >= sl.start) & (te < (sl.stop or len(ids)))
            q = te[sel]
            metrics = retrieval(sim, sel, y[q])
            np.savez_compressed(
                OUT / f"{group}_{c}.npz",
                source=ids[tr],
                ids=ids[q],
                y=y[q],
                p=p[:, :, sel],
                native=native[:, sel],
                cuts=cuts,
                add=new[..., sel],
                retrieval=metrics,
            )
        print(c, len(tr), flush=True)
    sources = [
        PLAN,
        Path(__file__),
        CACHE / "volumes.json",
        Path("medicalprohrust/experiments/alignment.py"),
        Path("scripts/five_volume.py"),
        *Path("data/models/provicnet").glob("*.pth"),
    ]
    (OUT / "run.json").write_text(
        json.dumps(
            dict(
                hashes={str(f): digest(f) for f in sources},
                python=platform.python_version(),
                torch=torch.__version__,
                numpy=np.__version__,
                methods=METHODS,
                directions=DIR,
                budgets=BUDGET,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    with threadpool_limits(1):
        main()
