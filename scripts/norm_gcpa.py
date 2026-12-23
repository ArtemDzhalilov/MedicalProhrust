"""Exploratory norm ablations in three-view GCPA. Run from MedicalProhrust."""

from pathlib import Path

import numpy as np
import torch
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from scripts.weighted_study import CENTERS, SEEDS, Alignment, load, logit
from scripts.weighted_study import OUT as PRIOR

OUT = Path("outputs/norm_gcpa")
ALPHAS = (0, 0.25, 0.5, 0.75, 1)
MASKS = ("T", "A", "H", "TA", "TH", "AH")
DRAWS = 100


def shuffle_order(site, seed):
    rng = np.random.default_rng(seed)
    perm = np.arange(len(site))
    for c in np.unique(site):
        idx = np.flatnonzero(site == c)
        perm[idx] = rng.permutation(idx)
    assert np.array_equal(site, site[perm]) and len(np.unique(perm)) == len(site)
    return perm


def run(full):
    x, site, y, n, _ = load(full)
    study = "full" if full else "stress"
    prior = dict(np.load(PRIOR / (study + ".npz")))
    np.testing.assert_array_equal(prior["site"], site[n:])
    np.testing.assert_array_equal(prior["y"], y[n:])
    pred = {}

    def save(name, p, r=0, count=1):
        a = pred.setdefault(name, np.full((count, len(y) - n), np.nan))
        assert np.isnan(a[r, test]).all() and np.isfinite(p).all()
        a[r, test] = p

    for ci, c in enumerate(CENTERS):
        tr = (site != c) & ((np.arange(len(x)) < n) if n else True)
        test = site[n:] == c
        te = np.flatnonzero(test) + n
        assert not tr[te].any()
        nt = tr.sum()
        labels = y[tr]
        allx = np.concatenate([x[tr], x[te]])

        def fit(f):
            return logit().fit(f[:nt], labels)

        for r, seed in enumerate(SEEDS):
            model = Alignment("GCPA", pca_dim=16, seed=seed).fit(x[tr])
            z = np.einsum("nmd,mdr->nmr", model._preprocess(allx), model.rotations_)
            lengths = np.linalg.norm(z, axis=2, keepdims=True)
            assert lengths.min() > 0
            with torch.inference_mode():
                unit = model.corrector_(torch.tensor(z, dtype=torch.float32)).numpy().astype(float)
            np.testing.assert_allclose(np.linalg.norm(unit, axis=-1), 1, atol=2e-6)
            if r == 0:
                first = lengths.copy()
                for key in ["T", "A", "H", "TAH"]:
                    u = lengths[:, [j in key for j in "TAH"], 0]
                    s = StandardScaler().fit(u[:nt]).transform(u)
                    save("norm_" + key, fit(s).decision_function(s[nt:]))
            np.testing.assert_allclose(lengths, first)

            def fuse(scale):
                return (unit * scale).mean(1)

            def evaluate(key, f):
                h = fit(f)
                p = h.decision_function(f[nt:])
                save(key, p, r, 3)
                return h, p

            ref = fuse(lengths)
            rms = np.sqrt(np.mean(ref[:nt] ** 2))
            for alpha in ALPHAS:
                features = fuse(lengths**alpha)
                tag = "a" + str(round(alpha * 100))
                h, p = evaluate(tag, features)
                if alpha in (0, 1):
                    old = "gcpa_norm_TAH" if alpha else "gcpa_TAH"
                    np.testing.assert_allclose(p, prior[old][r, test], atol=1e-7)
                if alpha == 1:
                    head = h
                evaluate(tag + "_matched", features * rms / np.sqrt(np.mean(features[:nt] ** 2)))
            mu = lengths[:nt].mean(0, keepdims=True)
            evaluate("mean_series", fuse(mu))
            evaluate("mean_global", fuse(mu.mean()))
            for mask in MASKS:
                active = np.array([v in mask for v in "TAH"])[None, :, None]
                evaluate("only_" + mask, fuse(np.where(active, lengths, 1.0)))
                if len(mask) == 1:
                    evaluate("replace_" + mask, fuse(np.where(active, mu, lengths)))
                    evaluate("personal_" + mask, fuse(np.where(active, lengths, mu)))
            for b in range(DRAWS):
                rand = 294113 + 1000 * ci + b
                perm = np.r_[
                    shuffle_order(site[tr], rand), nt + shuffle_order(site[te], rand + 500)
                ]
                f = fuse(lengths[perm])
                save("shuffle", fit(f).decision_function(f[nt:]), 3 * b + r, 3 * DRAWS)
                save("shuffle_test", head.decision_function(f[nt:]), 3 * b + r, 3 * DRAWS)
            print(study, c, seed, flush=True)
    for k in ("gpa", "unit", "ensemble"):
        pred[k] = prior[k + "_TAH"]
    assert all(np.isfinite(v).all() for v in pred.values())
    np.savez(OUT / (study + ".npz"), **pred, site=site[n:], y=y[n:])


if __name__ == "__main__":
    torch.set_num_threads(1)
    OUT.mkdir(exist_ok=True, parents=True)
    with threadpool_limits(1):
        run(True)
        run(False)
