"""Patient-paired comparisons for the manuscript. Run from MedicalProhrust."""

import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import Ridge
from sklearn.metrics import balanced_accuracy_score, r2_score
from sklearn.metrics import roc_auc_score as auc
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler, normalize
from threadpoolctl import threadpool_limits

from medicalprohrust.experiments.alignment import Alignment
from medicalprohrust.experiments.classical import logistic
from medicalprohrust.experiments.metrics import bootstrap_counts
from scripts.article_volumes import BASE, cohort

ROOT = Path("outputs/article_2026")
AD = Path("outputs/picai_center_adaptation/features")
SEED = 13122026
N = 5000


def read(p):
    with p.open() as f:
        return list(csv.DictReader(f))


def base():
    records = cohort()
    rows = [r for r in records if r["split"] == "train"] + records[:295]
    assert len({r["patient"] for r in rows}) == len(rows) == 475
    meta = {
        r["patient_id"] + "_" + r["study_id"]: r
        for r in read(Path("data/picai_metadata/marksheet.csv"))
    }
    x = []
    for r in rows:
        k = r["case"]
        assert int(r["label"]) == int(int(meta[k]["case_ISUP"]) >= 2)
        r.update(meta[k])
        p = Path("outputs/picai_t2_sampling_context/features") / (k + ".npz")
        if p.exists():
            t = np.load(p)["context"]
        else:
            t = np.load("outputs/picai_t2_triplet_holdout/test_features/" + k + ".npz")["features"][
                1
            ]
        a, h = [
            np.load(
                next(
                    d / (k + suffix)
                    for d in (
                        AD,
                        BASE / "expansion_adc",
                        BASE / "picai_source_hbv",
                        BASE / "preservation_hbv",
                    )
                    if (d / (k + suffix)).exists()
                )
            )
            for suffix in ("_adc.npy", "_hbv.npy")
        ]
        x.append([t, a, h])
    return (
        rows,
        np.array(x, dtype=float),
        np.array([int(r["label"]) for r in rows]),
        np.array([r["center"] for r in rows]),
    )


def boot(y, site):
    return np.vstack([np.ones(len(y), dtype=np.int16), bootstrap_counts(y, site, N, SEED)])


def ranks(y, s, b):
    # Count positive-negative wins, including ties, for each bootstrap row.
    idx = np.argsort(s, kind="stable")
    starts = np.r_[0, np.flatnonzero(np.diff(s[idx])) + 1]
    pos = np.add.reduceat(b[:, idx] * y[idx], starts, axis=1)
    neg = np.add.reduceat(b[:, idx] * (1 - y[idx]), starts, axis=1)
    return ((np.cumsum(neg, 1) - 0.5 * neg) * pos).sum(1) / (pos.sum(1) * neg.sum(1))


def ci(v):
    return [float(v[0]), *np.quantile(v[1:], [0.025, 0.975]).tolist()]


def write(key, d, **arrays):
    (ROOT / (key + ".json")).write_text(json.dumps(d, indent=2, allow_nan=False))
    np.savez_compressed(ROOT / (key + ".npz"), **arrays)


def fit_views(x, n, method):
    alg = Alignment(
        {"PCA": "RAW", "Ridge": "RAW"}.get(method, method),
        pca_dim=None if method == "RAW" else 16,
        seed=SEED,
    )
    z = alg.fit(x[:n]).transform(x).astype(float)
    if method == "Ridge":
        z[:, 1] = Ridge(alpha=1).fit(z[:n, 1], z[:n, 0]).predict(z[:, 1])
    return z


def score(x, y, n, j=0, k=1):
    return logistic(0.01).fit(x[:n, j], y[:n]).decision_function(x[n:, k])


def retrieval(z, n):
    sim = normalize(z[n:, 0]) @ normalize(z[n:, 1]).T
    return (sim.argmax(1) == np.arange(len(sim))).astype(float)


METHODS = ["RAW", "PCA", "PW", "GPA", "GCPA", "Ridge"]


def probes(rows, x, y, site, n):
    import SimpleITK as sitk

    from scripts.article_volumes import CACHE

    depth = []
    for r in rows:
        rd = sitk.ImageFileReader()
        rd.SetFileName(str(CACHE / (r["case"] + ".mha")))
        rd.ReadImageInformation()
        depth.append(rd.GetSize()[2])
    volume = np.array([float(r["prostate_volume"] or "nan") for r in rows])
    high = np.array([int(r["case_ISUP"]) >= 3 for r in rows])
    b = boot(y[n:], site[n:])
    d = {"counts": {}, "models": {}, "cv": {}, "diff": {}}
    for key, sl in [("train", slice(n)), ("test", slice(n, None))]:
        d["counts"][key] = [
            len(y[sl]),
            int(y[sl].sum()),
            int(high[sl].sum()),
            int(np.isfinite(volume[sl]).sum()),
            {s: int((site[sl] == s).sum()) for s in np.unique(site)},
        ]
    pred = {"y": y[n:], "site": site[n:]}
    stats = {}
    for m in METHODS:
        z = fit_views(x, n, m)
        hit = retrieval(z, n)
        p = score(z, y, n)
        direct = score(z, y, n, 1, 1)
        pred.update({m: p, m + "_hit": hit, m + "_direct": direct})
        stats[m] = dict(
            transfer=ranks(y[n:], p, b), direct=ranks(y[n:], direct, b), hit=b @ hit / len(hit)
        )
        w = z[:, 1]
        res = d["models"][m] = {k: ci(v) for k, v in stats[m].items()}
        res["high"] = auc(high[n:], score(z, high, n, 1, 1))
        res["center"] = balanced_accuracy_score(
            site[n:], logistic(0.01).fit(w[:n], site[:n]).predict(w[n:])
        )
        for name, v in [("volume", volume), ("depth", np.array(depth))]:
            ok = np.isfinite(v)
            tr = ok & (np.arange(len(y)) < n)
            te = ok & ~tr
            res[name] = r2_score(v[te], Ridge(alpha=100).fit(w[tr], v[tr]).predict(w[te]))
        d["cv"][m] = []
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=SEED).split(x[:n], y[:n]):
            ii = np.r_[tr, te]
            cv = fit_views(x[ii], len(tr), m)
            d["cv"][m].append(auc(y[te], score(cv, y[ii], len(tr))))
    for a, c in [("GPA", "RAW"), ("GPA", "PCA"), ("GCPA", "GPA"), ("GPA", "PW")]:
        d["diff"][a + "-" + c] = {k: ci(stats[a][k] - stats[c][k]) for k in stats[a]}
    write("probes", d, **pred)


def stress(rows, x, y, site, n):
    feats = []
    for r in rows:
        with np.load(ROOT / "features" / (r["case"] + ".npz")) as z:
            feats.append(dict(z))

    def v(k):
        return np.stack([r[k] for r in feats])

    clean = v("clean").mean(1)
    d = {"max_abs": float(np.max(abs(clean - x[:, 1]))), "local": {}, "stress": {}}
    x[:, 1] = clean
    b = boot(y[n:], site[n:])
    pred = {"y": y[n:], "site": site[n:]}
    for k, f in dict(
        global_adc=clean,
        gland=v("gland"),
        local=v("local"),
        combined=np.c_[clean, v("local")],
        peak=v("peak")[:, None],
    ).items():
        z = StandardScaler().fit(f[:n]).transform(f)
        p = f[n:, 0] if k == "peak" else logistic(0.01).fit(z[:n], y[:n]).decision_function(z[n:])
        pred[k] = p
        st = ranks(y[n:], p, b)
        if k == "global_adc":
            reference = st
        rec = d["local"][k] = dict(auc=ci(st), delta=ci(st - reference))
        if k != "peak":
            # Compress each sequence independently, including 768-D concatenation.
            from sklearn.decomposition import PCA

            parts = []
            for a in (x[:, 0], f, x[:, 2]):
                a = StandardScaler().fit(a[:n]).transform(a)
                parts.append(PCA(16, svd_solver="full").fit(a[:n]).transform(a))
            u = np.stack(parts, 1)
            aligned = Alignment("GPA", standardize=False).fit(u[:n]).transform(u)
            p = score(aligned, y, n)
            pred[k + "_map"] = p
            rec["transfer"] = ci(ranks(y[n:], p, b))
    variants = {"clean": clean[n:], "drop": v("clean")[n:, [0, 2, 4]].mean(1)}
    for k in ("noise", "blur", "lowres", "shift"):
        variants[k] = np.stack([r[k] for r in feats[n:]])
    variants["absent"] = np.broadcast_to(clean[:n].mean(0), clean[n:].shape)
    for m in ["ensemble", "concat", "PW", "GPA", "GCPA"]:
        alg = Alignment(m if m not in ("ensemble", "concat") else "RAW", pca_dim=16, seed=SEED).fit(
            x[:n]
        )
        z = alg.transform(x[:n])[:, :2]

        def combine(z):
            return z.reshape(len(z), -1) if m == "concat" else z.mean(1)

        if m == "ensemble":
            heads = [logistic(0.01).fit(z[:, j], y[:n]) for j in range(2)]
        else:
            head = logistic(0.01).fit(combine(z), y[:n])
        d["stress"][m] = {}
        for k, f in variants.items():
            a = x[n:].copy()
            a[:, 1] = f
            t = alg.transform(a)[:, :2]
            if m == "ensemble":
                ps = [h.predict_proba(t[:, j])[:, 1] for j, h in enumerate(heads)]
                p = ps[0] if k == "absent" else np.mean(ps, 0)
            else:
                p = head.decision_function(
                    t[:, 0] if k == "absent" and m != "concat" else combine(t)
                )
            pred[m + "_" + k] = p
            st = ranks(y[n:], p, b)
            if k == "clean":
                ref = st
            d["stress"][m][k] = dict(auc=ci(st), loss=ci(ref - st))
    write("stress", d, **pred)


if __name__ == "__main__":
    torch.set_num_threads(1)
    with threadpool_limits(1):
        inputs = base()
        for key in sys.argv[1:] or ["probes", "stress"]:
            {"probes": probes, "stress": stress}[key](*inputs, 180)
