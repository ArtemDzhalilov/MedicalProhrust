"""Patient-paired PI-CAI hypotheses. See docs/five_hypotheses_protocol.md."""

import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from scripts.five_volume import OUT, REF, base
from scripts.run_local_lesion_probe import (
    bootstrap_counts,
    ci,
    digest,
    load_inputs,
    logistic,
    project,
    rotations,
    weighted_rank_metrics,
)

PLAN = Path("docs/five_hypotheses_protocol.md")
BLOCKS = {"old": slice(180, 475), "augmented": slice(475, None)}
PRIMARY = {
    "H1": ("negative", "baseline"),
    "H2": ("gpa25", "ensemble25"),
    "H3": ("iterative", "physical"),
    "H4": ("dual", "negative"),
    "H5": ("recon", "unaligned_recon"),
}


def cohort():
    rows, _, y, site = base()
    cases = [r["case"] for r in rows] + list(json.loads((REF / "augmented_lock.json").read_text()))
    ids = np.array([k.split("_")[0] for k in cases])
    assert len(set(ids)) == 644
    with np.load(REF / "augmented_predictions.npz") as f:
        site = np.r_[site, f["site"]]
    y = np.r_[y, np.load(REF / "augmented_labels.npy")]
    for tag, sl in BLOCKS.items():
        with np.load(REF / (tag + "_predictions.npz")) as f:
            np.testing.assert_array_equal(f["ids"], ids[sl])
            np.testing.assert_array_equal(f["site"], site[sl])
        np.testing.assert_array_equal(np.load(REF / (tag + "_labels.npy")), y[sl])
    return rows, cases, ids, site, y


def data(rows, cases):
    x = load_inputs(rows)[0]
    extra = []
    for k in cases[475:]:
        with np.load(REF / "extra" / (k + ".npz")) as f:
            extra.append(f["features"])
    return np.concatenate([x, extra])


def evaluate(pred, y, site, tests):
    auc, ap, centers, spread = {}, {}, {}, {}
    for k, scores in pred.items():
        estimates = []
        for i, c in enumerate(np.unique(site)):
            m = site == c
            t = y[m]
            cnt = np.vstack([np.ones(m.sum()), bootstrap_counts(t, site[m], 5000, 198427 + i)])
            samples = []
            for p in np.atleast_2d(scores)[:, m]:
                a, b = weighted_rank_metrics(t, p, cnt)
                np.testing.assert_allclose(
                    [a[0], b[0]], [roc_auc_score(t, p), average_precision_score(t, p)]
                )
                samples.append((a, b))
            estimates.append(samples)
        folds = np.asarray(estimates)
        macro = folds.mean(0)
        auc[k], ap[k] = macro.mean(0)
        centers[k] = folds[:, :, 0, 0].mean(1).tolist()
        spread[k] = float(macro[:, 0, 0].std())
    return dict(
        metrics={
            k: dict(auc=ci(v), ap=ci(ap[k]), centers=centers[k], sd=spread[k])
            for k, v in auc.items()
        },
        delta={k: {j: ci(v - u) for j, u in auc.items()} for k, v in auc.items()},
        primary={
            h: dict(
                pair=[k, j],
                delta=ci(auc[k] - auc[j]),
                adjusted=np.quantile((auc[k] - auc[j])[1:], [0.0025, 0.9975]).tolist(),
            )
            for h, (k, j) in tests.items()
        },
    )


def rotate(x):
    return rotations(x.reshape(-1, 3, x.shape[-1]))[0]


def apply(x, r):
    return np.einsum("npmd,mdk->npmk", x, r, optimize=True)


def describe(v):
    return np.concatenate([v.mean(1), v.std(1), np.sort(v, axis=1)[:, -5:].mean(1)], axis=1)


def distances(q):
    return np.stack(
        [np.linalg.norm(q[:, :, i] - q[:, :, j], axis=-1) for i, j in [(0, 1), (0, 2), (1, 2)]], 2
    )


def reconstruct(x, z, full=False):
    a = x.reshape(-1, 3, 16)
    mu = a.mean(0)
    a = a - mu
    b = z - mu
    result = []
    for j in range(3):
        others = [i for i in range(3) if i != j]
        if full:
            A = a[:, others].reshape(len(a), 32)
            B = b[:, :, others].reshape(*b.shape[:2], 32)
            coef = np.linalg.solve(A.T @ A + len(a) * 0.01 * np.eye(32), A.T @ a[:, j])
            fitted = B @ coef
        else:
            A = a[:, others].transpose(2, 0, 1)
            B = b[:, :, others]
            at = A.transpose(0, 2, 1)
            coef = np.linalg.solve(at @ A + len(a) * 0.01 * np.eye(2), at @ a[:, j].T[:, :, None])
            fitted = np.einsum("npmd,dm->npd", B, coef[:, :, 0])
        result.append(np.linalg.norm(b[:, :, j] - fitted, axis=-1))
    return np.stack(result, axis=-1)


def error_maps(x, y, z, seed):
    rng = np.random.default_rng(seed)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    k = min(len(pos), len(neg))
    selected = np.r_[rng.permutation(neg)[:k], rng.permutation(pos)[:k]]
    shuffle = rng.permutation(selected)
    r = rotate(x[neg])
    q = apply(z, r)
    allr = rotate(x)
    d = distances(q)
    result = {
        "negative": d,
        "positive": distances(apply(z, rotate(x[pos]))),
        "common": distances(apply(z, allr)),
        "unaligned": distances(z),
    }
    for name, p in [("dual", selected), ("shuffled", shuffle)]:
        dn, dp = [distances(apply(z, rotate(x[idx]))) for idx in np.split(p, 2)]
        result[name] = np.concatenate([dn, dp, dn - dp], 2)
        if name == "dual":
            result["direct"] = (np.square(dn) - np.square(dp)).mean(2, keepdims=True)
    result["recon"] = reconstruct(apply(x[neg], r), q)
    result["unaligned_recon"] = reconstruct(x[neg], z)
    result["all_recon"] = reconstruct(apply(x, allr), apply(z, allr))
    result["ridge"] = reconstruct(x[neg], z, True)
    np.testing.assert_allclose(result["ridge"], reconstruct(apply(x[neg], r), q, True), atol=1e-8)
    return result


def errors(z, y, n):
    out = {}
    train = np.arange(n)
    test = np.arange(n, len(z))
    inner = list(StratifiedKFold(3, shuffle=True, random_state=13).split(train, y))
    for j, (a, b) in enumerate(inner + [(train, test)]):
        assert not np.intersect1d(a, b).size
        maps = error_maps(z[a], y[a], z[b], 37 + j)
        for k, m in maps.items():
            f = describe(m)
            out.setdefault(k, np.full((len(z), f.shape[1]), np.nan))[b] = f

    def classify(f):
        scaled = StandardScaler().fit(f[:n]).transform(f)
        return logistic(0.1).fit(scaled[:n], y).predict_proba(scaled[n:])[:, 1]

    raw = z.mean(1).reshape(len(z), -1)
    p = {"baseline": classify(raw)}
    for k, v in out.items():
        p[k] = classify(np.c_[raw, v])
        p[k + "_only"] = classify(v)
    p["direct_score"] = maps["direct"].mean((1, 2))
    p["negative_score"] = maps["negative"].mean((1, 2))
    return p, {k: maps[k].mean(2) for k in ("negative", "recon", "unaligned_recon", "direct")}


def low_labels(z, y, n, center, budgets):
    g = apply(z, rotate(z[:n])).mean((1, 2))
    raw = z.mean(1)
    result = {}
    for count in budgets:
        batches = {k: [] for k in ("gpa", "concat", "ensemble")}
        for seed in range(20):
            idx, _ = next(
                StratifiedShuffleSplit(
                    n_splits=1, train_size=count, random_state=141226 + 1000 * center + seed
                ).split(np.zeros(n), y)
            )

            def predict(x):
                return logistic(0.01).fit(x[idx], y[idx]).predict_proba(x[n:])[:, 1]

            batches["gpa"].append(predict(g))
            batches["concat"].append(predict(raw.reshape(len(z), -1)))
            batches["ensemble"].append(np.mean([predict(raw[:, j]) for j in range(3)], 0))
        result.update({k + str(count): np.stack(v) for k, v in batches.items()})
    return result


def core(x, n, y, center, pooled=False):
    z = project(x.reshape(-1, 3, 384), np.arange(len(x) * 52) < n * 52).reshape(len(x), 52, 3, 16)
    if pooled:
        return low_labels(z, y, n, center, [400])
    p, maps = errors(z, y, n)
    p.update(low_labels(z, y, n, center, [10, 25, 50, 100, 200]))
    mean = z.mean(1)

    def pred(v):
        return logistic(0.01).fit(v[:n], y).predict_proba(v[n:])[:, 1]

    p["ensemble"] = np.mean([pred(mean[:, j]) for j in range(3)], 0)
    p["gpa"] = pred(apply(z, rotate(z[:n])).mean((1, 2)))
    return p, maps


def main(mode):
    start = time.monotonic()
    rows, cases, ids, site, y = cohort()
    if mode == "core":
        x = data(rows, cases)
    else:
        from scripts.five_matching import match, volumes

        x, xyz = volumes(cases)
    assert len(x) == 644 and np.isfinite(x).all()
    scores, local = {}, {}
    for i, c in enumerate(np.unique(site)):
        tr = np.flatnonzero((site != c) & (np.arange(len(site)) < 475))
        te = np.flatnonzero((site == c) & (np.arange(len(site)) >= 180))
        idx = np.r_[tr, te]
        assert not set(ids[tr]) & set(ids[te])
        if mode == "core":
            p, m = core(x[idx], len(tr), y[tr], i)
            with np.load(Path("outputs/local_lesion_probe/extended") / ("old.npz")) as old:
                from scipy.special import expit

                np.testing.assert_allclose(
                    p["gpa"][te < 475], expit(old["gpa16_patient"][old["site"] == c]), atol=1e-6
                )
        else:
            p, m = match(x[idx], xyz[idx], len(tr), y[tr])
        for table, batch in [(scores, p), (local, m)]:
            for k, v in batch.items():
                a = v.T if table is scores else v
                table.setdefault(k, np.full((len(ids), *a.shape[1:]), np.nan))[te] = a
        print(mode, c, len(tr), len(te), flush=True)
    result = {}
    tests = {h: v for h, v in PRIMARY.items() if (h == "H3") == (mode == "volume")}
    for tag, sl in BLOCKS.items():
        pred = {k: v[sl].T for k, v in scores.items()}
        assert all(np.isfinite(v).all() for v in pred.values())
        np.savez_compressed(
            OUT / f"{mode}_{tag}.npz",
            ids=ids[sl],
            site=site[sl],
            y=y[sl],
            **pred,
            **{"map_" + k: v[sl] for k, v in local.items()},
        )
        result[tag] = evaluate(pred, y[sl], site[sl], tests)
    if mode == "core":
        p = core(x, 475, y[:475], 3, True)
        np.savez_compressed(OUT / "mixed400.npz", ids=ids[475:], **p)
        result["mixed400"] = evaluate(p, y[475:], site[475:], {})
    files = [
        PLAN,
        Path(__file__),
        Path("scripts/run_local_lesion_probe.py"),
        REF / "augmented_lock.json",
        Path("scripts/five_volume.py"),
        *Path("data/models/provicnet").glob("*.pth"),
    ]
    if mode == "volume":
        files.append(Path("scripts/five_matching.py"))
    result["run"] = dict(
        seconds=time.monotonic() - start,
        python=platform.python_version(),
        hashes={str(p): digest(p) for p in files},
    )
    (OUT / f"{mode}.json").write_text(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    assert sys.argv[1] in ("core", "volume")
    OUT.mkdir(exist_ok=True, parents=True)
    with threadpool_limits(1):
        main(sys.argv[1])
