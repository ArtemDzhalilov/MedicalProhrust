"""Six T2-only checks. Run frozen before full."""

import csv
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from medicalprohrust.experiments.alignment import PairwiseMapping
from scripts.stitch_clinical import (
    Alignment,
    cohort,
    correct_views,
    digest,
    features,
    gpa,
    locked_threshold,
    logistic,
    polar,
)
from scripts.t2_expand import META, OUT, selection
from scripts.t2_three import CENTERS, bootstrap_counts, ci, weighted_rank_metrics
from scripts.t2_three import train as original

PLAN = Path("docs/t2_six_protocol.md")
KEYS = ["T2", "bag", "PW", "Ridge", "CCA", "GCPA", "ADC", "HBV", "GPA"]


def fit(x, y, site, t2):
    # No ADC or HBV inputs are passed for test patients.
    n = len(x)
    a = Alignment("RAW", pca_dim=16).fit(x)
    z = a._preprocess(x)
    u = z[:, 0]
    w = np.vstack([u, ((t2 - a.standardizer_.mean_[0]) / a.standardizer_.scale_[0]) @ a.pca_[0]])
    r = gpa(z)
    heads = [logistic(0.01).fit(z[:, j], y) for j in range(3)]

    def score(w, j):
        return heads[j].predict_proba(w)[:, 1]

    native = score(w, 0)
    cut = locked_threshold(y, native[:n])
    p, bag, _ = original(x, y, site, np.vstack([x[:, 0], t2]))
    np.testing.assert_allclose(native, p[0], atol=1e-10)
    corrected = []
    train_q = np.stack([z[:, j] @ r[j] for j in range(3)], axis=1)
    # Pad the corrector's batch with three copies of each T2 vector at inference.
    q = np.concatenate([train_q, np.repeat((w[n:] @ r[0])[:, None], 3, 1)])
    for seed in [13, 37, 73]:
        unit, _ = correct_views(q, np.arange(len(q)) < n, seed, {})
        corrected.append(unit[:, 0] * np.linalg.norm(w, axis=1, keepdims=True))
    models = {"T2": native, "bag": bag[0]}
    target = []
    for j in (1, 2):
        v = z[:, j]
        ridge = np.linalg.solve(u.T @ u + np.eye(16), u.T @ v)
        cca = PairwiseMapping("cca", regularization=0.001, rank=8).fit(u, v)
        target.append(
            dict(
                PW=score(w @ polar(u.T @ v), j),
                Ridge=score(w @ ridge, j),
                CCA=score(cca.transform(w, original_scale=True), j),
                GCPA=np.mean([score(h @ r[j].T, j) for h in corrected], 0),
                GPA=score(w @ r[0] @ r[j].T, j),
            )
        )
        np.testing.assert_allclose(target[-1]["GPA"], p[j], atol=1e-10)
    for k in target[0]:
        models[k] = (native + target[0][k] + target[1][k]) / 3
    models["ADC"] = (native + p[1]) / 2
    models["HBV"] = (native + p[2]) / 2
    mat = np.stack([models[k] for k in KEYS])
    thresholds = np.sort(mat[:, :n][:, y == 0], axis=1)[:, ::-1][:, int((y == 0).sum() // 5)]
    return mat[:, n:], bag[1:, n:], thresholds, cut


def score_group(pred, bag, dec, native, grade, site):
    y = (grade >= 2).astype(int)
    high = (grade >= 3).astype(int)
    assert np.isfinite(pred).all() and pred.min() >= 0 and pred.max() <= 1
    result = {"n": len(y), "positive": int(y.sum()), "high": int(high.sum()), "models": {}}
    for key, target, valid in [
        ("auc", y, y >= 0),
        ("high_auc", high, y >= 0),
        ("high_vs_low", high, grade != 2),
    ]:
        folds = []
        for i, c in enumerate(CENTERS):
            mask = valid & (site == c)
            t = target[mask]
            counts = np.vstack([np.ones(len(t)), bootstrap_counts(t, site[mask], 5000, 198427 + i)])
            v = np.stack([weighted_rank_metrics(t, row[mask], counts)[0] for row in pred])
            np.testing.assert_allclose(v[:, 0], [roc_auc_score(t, row[mask]) for row in pred])
            folds.append(v)
        m = np.mean(folds, 0)
        for j, k in enumerate(KEYS):
            entry = result["models"].setdefault(k, {})
            entry[key] = ci(m[j])
            entry[key + "_GPA_minus"] = ci(m[-1] - m[j])
            entry[key + "_centers"] = [float(v[j, 0]) for v in folds]

    def misses(d):
        return dict(
            fp=int(d[y == 0].sum()),
            miss=int((~d[y == 1]).sum()),
            high_miss=int((~d[high == 1]).sum()),
        )

    for j, k in enumerate(KEYS):
        result["models"][k]["train80"] = misses(dec[j])
    for spec in (70, 80, 90, 95, "prior"):
        d = np.zeros_like(pred, dtype=bool)
        for c in CENTERS:
            sel = site == c
            neg = sel & (y == 0)
            fp = int(native[neg].sum()) if spec == "prior" else int(neg.sum() * (100 - spec) // 100)
            assert fp < neg.sum()
            cutoff = np.sort(pred[:, neg], axis=1)[:, ::-1][:, fp]
            d[:, sel] = pred[:, sel] > cutoff[:, None]
            if spec == "prior":
                d[0, sel] = native[sel]
            assert np.all(d[:, neg].sum(1) == fp)
        for j, k in enumerate(KEYS):
            result["models"][k][str(spec)] = misses(d[j])
    bag_auc = np.mean(
        [[roc_auc_score(y[site == c], row[site == c]) for row in bag] for c in CENTERS], 0
    )
    result["bag_median"] = float(np.median(bag_auc))
    return result


def inputs(mode):
    _, cases, ids, site, y = cohort()
    data = features(cases)
    allcases = cases + sorted(set(selection()) - set(cases))
    if mode == "pilot":
        allcases = cases
    with open(META / "marksheet.csv") as f:
        meta = {r["patient_id"] + "_" + r["study_id"]: r for r in csv.DictReader(f)}
    centers = np.array([meta[k]["center"] for k in allcases])
    np.testing.assert_array_equal(centers[:644], site)
    assert len(set(k[:5] for k in allcases)) == len(allcases)
    if mode != "pilot":
        hashes = json.loads(Path("outputs/five_hypotheses/volumes.json").read_text())["hashes"]
        new = []
        for k in allcases[644:]:
            with np.load(OUT / "volume" / (k + ".npz")) as f:
                new.append(f["t"].mean(1, dtype=float))
                hashes.append(f["hashes"].tolist())
        for col in zip(*hashes, strict=True):
            assert len(set(col)) == len(allcases), "Repeated image hash"
        data = np.concatenate([data, new])
        assert len(data) == 1476 and np.isfinite(data).all()
        (OUT / "inputs.json").write_text(json.dumps(dict(zip(allcases, hashes, strict=True))))
    return allcases, data, centers, y, meta


def main(mode):
    torch.set_num_threads(1)
    start = time.monotonic()
    if mode == "full":
        assert (OUT / "frozen.json").exists()
    keys, x, site, old, meta = inputs(mode)
    ids = np.array([k[:5] for k in keys])
    ix = np.arange(len(ids))
    y = np.array([int(int(meta[k]["case_ISUP"]) >= 2) for k in keys]) if mode == "full" else old
    mask = {"pilot": (ix >= 180) & (ix < 644), "frozen": ix >= 644, "full": ix >= 0}[mode]
    pred = np.full((len(KEYS), len(ids)), np.nan)
    bag = np.full((30, len(ids)), np.nan)
    dec = np.zeros_like(pred, dtype=bool)
    native = np.zeros(len(ids), bool)
    cuts = {}
    for c in CENTERS:
        tr = np.flatnonzero((site != c) & (ix < (len(x) if mode == "full" else 475)))
        te = np.flatnonzero(mask & (site == c))
        assert not set(ids[tr]) & set(ids[te])
        p, b, t, cut = fit(x[tr], y[tr], site[tr], x[te, 0])
        cuts[c] = dict(n=len(tr), native=cut, thresholds=t.tolist())
        pred[:, te] = p
        bag[:, te] = b
        dec[:, te] = p > t[:, None]
        native[te] = p[0] >= cut
        print(mode, c, len(tr), len(te), flush=True)
    if mode == "pilot":
        for name, sl in [("old", slice(180, 475)), ("augmented", slice(475, 644))]:
            with np.load(Path("outputs/t2_three") / (name + ".npz")) as f:
                np.testing.assert_array_equal(ids[sl], f["ids"])
                np.testing.assert_allclose(pred[[0, 1, -1], sl], f["scores"], atol=1e-9, rtol=0)
    file = OUT / (mode + ".npz")
    np.savez_compressed(
        file,
        ids=ids[mask],
        site=site[mask],
        models=KEYS,
        pred=pred[:, mask],
        bag=bag[:, mask],
        dec=dec[:, mask],
        native=native[mask],
    )
    sha = digest(file)
    grade = np.array([int(meta[k]["case_ISUP"]) for k in keys])
    np.testing.assert_array_equal(grade[:644] >= 2, old)
    groups = (
        {"A": (ix >= 180) & (ix < 475), "B": (ix >= 475) & (ix < 644)}
        if mode == "pilot"
        else {mode: mask}
    )
    report = {
        k: score_group(pred[:, m], bag[:, m], dec[:, m], native[m], grade[m], site[m])
        for k, m in groups.items()
    }
    files = [
        PLAN,
        Path(__file__),
        Path("scripts/t2_expand.py"),
        Path("scripts/t2_three.py"),
        Path("scripts/five_volume.py"),
        META / "marksheet.csv",
        META / "selected_studies.csv",
        *Path("data/models/provicnet").glob("*.pth"),
    ]
    report["run"] = dict(
        seconds=time.monotonic() - start,
        cuts=cuts,
        sha=sha,
        hashes={str(f): digest(f) for f in files},
        versions=[platform.python_version(), torch.__version__, np.__version__],
    )
    (OUT / (mode + ".json")).write_text(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    with threadpool_limits(1):
        main(sys.argv[1])
