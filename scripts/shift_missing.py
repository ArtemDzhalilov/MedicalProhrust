"""PI-CAI only. Run from repository root with python -m scripts.shift_missing."""

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.linalg import orthogonal_procrustes
from sklearn.cross_decomposition import CCA
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import KFold
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from scripts.t2_six import CENTERS, gpa, inputs

OUT = Path("outputs/shift_missing")
SEED = 198427
SETS = ["TAH", "TA", "TH", "AH", "T", "A", "H"]


def logit():
    return LogisticRegression(C=0.01, tol=1e-6, max_iter=2000)


def prob(z, y, q):
    return logit().fit(z, y).predict_proba(q)[:, 1]


def pca(x, tr):
    columns = []
    for a in x.transpose(1, 0, 2):
        u = StandardScaler().fit(a[tr]).transform(a)
        v = np.linalg.eigh(u[tr].T @ u[tr])[1][:, -16:]
        columns.append(u @ v)
    return np.stack(columns, axis=1)


def matrix(a, p):
    d, v = np.linalg.eigh(np.cov(a.T) + np.eye(a.shape[1]))
    return (v * d**p) @ v.T


def coral(a, b, q):
    return (q - b.mean(0)) @ matrix(b, -0.5) @ matrix(a, 0.5) + a.mean(0)


def heads(z, y, tr, te):
    return np.stack([prob(a[tr], y[tr], a[te]) for a in z.transpose(1, 0, 2)])


def masks():
    return [np.array([j in s for j in "TAH"]) for s in SETS]


def run():
    keys, x, site, _, meta = inputs("full")
    y = np.array([int(meta[k]["case_ISUP"]) >= 2 for k in keys], int)
    assert len(set(k.split("_")[0] for k in keys)) == 1476 and y.sum() == 419
    pred = {}
    split = np.zeros(len(y), int) - 1

    def save(name, s, q):
        a = pred.setdefault(name + "_" + s, np.full(len(y), np.nan))
        assert np.isnan(a[te]).all() and np.isfinite(q).all()
        a[te] = q

    for ci, c in enumerate(CENTERS):
        tr = np.where(site != c)[0]
        target = np.where(site == c)[0]
        z = pca(x, tr)
        a = z[tr]
        r = gpa(a)
        h = [logit().fit(u, y[tr]) for u in a.transpose(1, 0, 2)]
        teacher = np.mean([m.predict_proba(a[:, j])[:, 1] for j, m in enumerate(h)], axis=0)

        # Uniform modality dropout integrated exactly over the seven nonempty masks.
        def masked(q, m):
            return (q * m[None, :, None]).reshape(len(q), -1)

        drop = logit().fit(
            np.vstack([masked(a, m) for m in masks()]),
            np.tile(y[tr], 7),
            sample_weight=np.full(7 * len(a), 1 / 7),
        )
        for b, (pool, idx) in enumerate(
            KFold(5, shuffle=True, random_state=SEED + ci).split(target)
        ):
            te = target[idx]
            split[te] = b
            rng = np.random.default_rng(SEED + 10 * ci + b)
            local = rng.permutation(target[pool])[:100]
            mix = np.r_[rng.permutation(tr)[100:], local]
            assert (
                len(local) == 100
                and len(np.unique(mix)) == len(tr)
                and not np.intersect1d(mix, te).size
            )
            p = {"zero": heads(z, y, tr, te), "mixed": heads(pca(x, mix), y, mix, te)}
            for n in (5, 10, 25, 50, 100):
                p["add" + str(n)] = heads(z, y, np.r_[tr, local[:n]], te)
            p["coral"] = np.stack(
                [h[j].predict_proba(coral(a[:, j], z[local, j], z[te, j]))[:, 1] for j in range(3)]
            )
            for s, m in zip(SETS, masks()):
                for key, val in p.items():
                    save(key, s, val[m].mean(0))
                save("drop", s, drop.predict_proba(masked(z[te], m))[:, 1])
            print(c, b, flush=True)
        te = target
        # Coefficients and scores below use source patients only.
        raw = np.stack([m.predict_proba(z[te, j])[:, 1] for j, m in enumerate(h)])
        for s, m in zip(SETS, masks()):
            u = a[:, m].reshape(len(a), -1)
            q = z[te][:, m].reshape(len(te), -1)
            save("separate", s, prob(u, y[tr], q))
            if s == "TAH":
                continue
            soft = 0.5 * y[tr] + 0.5 * teacher
            kd = logit().fit(
                np.vstack([u, u]), np.repeat([1, 0], len(a)), sample_weight=np.r_[soft, 1 - soft]
            )
            save("kd", s, kd.predict_proba(q)[:, 1])
            # Missing-series heads: direct prediction, rotation, or learned reconstruction.
            scaled = StandardScaler().fit(u)
            w = scaled.transform(u)
            test = scaled.transform(q)
            vals = {k: raw[m].sum(0) for k in ["ridge", "mlp", "cca", "pair", "gpa"]}
            for j in np.where(~m)[0]:
                std = StandardScaler().fit(a[:, j])
                v = std.transform(a[:, j])
                for name, model in [
                    ("ridge", Ridge(alpha=10)),
                    (
                        "mlp",
                        MLPRegressor(
                            hidden_layer_sizes=(32,),
                            max_iter=400,
                            early_stopping=True,
                            random_state=SEED,
                        ),
                    ),
                    ("cca", CCA(n_components=8, max_iter=2000)),
                ]:
                    mapped = std.inverse_transform(model.fit(w, v).predict(test))
                    vals[name] += h[j].predict_proba(mapped)[:, 1]
                for i in np.where(m)[0]:
                    for name, rot in [
                        ("pair", orthogonal_procrustes(a[:, i], a[:, j])[0]),
                        ("gpa", r[i] @ r[j].T),
                    ]:
                        vals[name] += h[j].predict_proba(z[te, i] @ rot)[:, 1] / m.sum()
            for name, val in vals.items():
                save(name, s, val / 3)
        # Remove the source centre mean contrast in each feature space.
        ca, cb = np.unique(site[tr])
        filtered = []
        for j in range(3):
            d = z[site == ca, j].mean(0) - z[site == cb, j].mean(0)
            d /= np.linalg.norm(d)
            f = z[:, j] - np.outer(z[:, j] @ d, d)
            filtered.append(prob(f[tr], y[tr], f[te]))
        for s, m in zip(SETS, masks()):
            save("remove", s, np.stack(filtered)[m].mean(0))
    assert all(np.isfinite(v).all() for v in pred.values())
    for row in csv.DictReader(open("outputs/final_missing/auc.csv")):
        if row["model"] in ["L" + s for s in SETS] + ["G" + s for s in SETS[1:]]:
            name = row["model"]
            score = pred[("zero_" if name[0] == "L" else "gpa_") + name[1:]]
            for c in CENTERS:
                t = site == c
                assert abs(roc_auc_score(y[t], score[t]) - float(row[c])) < 1e-5, (name, c)
    acc = {}
    for s, m in zip(SETS, masks()):
        f = x[:, m].reshape(len(x), -1)
        guess = site.copy()
        for b in range(5):
            test = split == b
            v = StandardScaler().fit(f[~test]).transform(f)
            guess[test] = logit().fit(v[~test], site[~test]).predict(v[test])
        acc[s] = balanced_accuracy_score(site, guess)
    (OUT / "probe.json").write_text(json.dumps(acc, indent=2))
    np.savez(OUT / "scores.npz", site=site, split=split, y=y, **pred)
    (OUT / "inputs.sha256").write_text(
        hashlib.sha256(x.tobytes() + site.tobytes() + y.tobytes()).hexdigest()
    )


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
