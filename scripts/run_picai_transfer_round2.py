"""Run source-axis, third-view, and regional ablations exclusively on PI-CAI."""

import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits

from medicalprohrust.experiments.alignment import Alignment
from medicalprohrust.experiments.classical import logistic
from scripts.article_analysis import ROOT, SEED, base, boot, ci, ranks
from scripts.article_pairing import within_center_order

OUT = Path("outputs/picai_transfer_round2/report.json")
WEIGHTS = (0, 0.1, 0.25, 0.5, 1)
ALPHAS = (1, 10, 100)


def project(train, query):
    pca = Alignment("RAW", pca_dim=16).fit(train)
    return pca._preprocess(train), pca._preprocess(query)


def rotations(train, weights):
    """Positive view weights affect consensus, not the per-view orthogonal update."""
    ix = np.flatnonzero(weights)
    z = train[:, ix]
    w = np.asarray(weights)[ix]

    def orth(a, b):
        u, _, vt = np.linalg.svd(a.T @ b, full_matrices=False)
        return u @ vt

    r = np.stack([orth(v, z[:, 0]) for v in z.transpose(1, 0, 2)])
    for _ in range(100):
        common = np.average(np.einsum("nmd,mdr->nmr", z, r), axis=1, weights=w)
        r = np.stack([orth(v, common) for v in z.transpose(1, 0, 2)])
        new = np.average(np.einsum("nmd,mdr->nmr", z, r), axis=1, weights=w)
        if np.linalg.norm(common - new) < 1e-8 * max(np.linalg.norm(common), 1e-12):
            break
    return r


def apply(z, r):
    return np.einsum("nmd,mdr->nmr", z[:, : len(r)], r).astype(np.float32).astype(float)


def standardized(train, test):
    return (test - train.mean()) / max(train.std(), 1e-10)


def folds(y, site):
    strata = np.array([f"{s}_{v}" for s, v in zip(site, y)])
    if np.unique(strata, return_counts=True)[1].min() < 4:
        strata = y
    return StratifiedKFold(4, shuffle=True, random_state=SEED).split(y, strata)


def source_oof(t, y, site):
    oof = np.empty(len(y))
    for tr, va in folds(y, site):
        # Fit T2-only PCA on the inner training rows; no ADC or validation inputs.
        fit, query = project(np.stack([t[tr]] * 2, axis=1), np.stack([t[va]] * 2, axis=1))
        h = logistic(0.01).fit(fit[:, 0], y[tr])
        oof[va] = standardized(h.decision_function(fit[:, 0]), h.decision_function(query[:, 0]))
    return oof


def axis_candidates(train, query, y, site):
    fit, q = project(train, query)
    transform = rotations(fit, [1, 1, 1])
    a, b = apply(fit, transform), apply(q, transform)
    h = logistic(0.01).fit(a[:, 0], y)
    g = standardized(h.decision_function(a[:, 1]), h.decision_function(b[:, 1]))
    oof = source_oof(train[:, 0], y, site)
    axis = {}
    for alpha in ALPHAS:
        ridge = Ridge(alpha=alpha).fit(fit[:, 1], oof)
        axis[alpha] = standardized(ridge.predict(fit[:, 1]), ridge.predict(q[:, 1]))
    return g, axis, fit, q


def evaluate_axis(train, query, y, site):
    options = [(w, a) for w in WEIGHTS for a in ALPHAS]
    scores = {o: [] for o in options}
    for tr, va in folds(y, site):
        g, axis, _, _ = axis_candidates(train[tr], train[va], y[tr], site[tr])
        for w, a in options:
            scores[w, a].append(roc_auc_score(y[va], (1 - w) * g + w * axis[a]))
    w, a = max(options, key=lambda o: np.mean(scores[o]))
    g, axis, fit, q = axis_candidates(train, query, y, site)
    raw = Alignment("RAW").fit(train)
    t, v = raw.transform(train).astype(float), raw.transform(query).astype(float)
    ridge = Ridge(alpha=1).fit(fit[:, 1], fit[:, 0])
    return {
        "RAW": logistic(0.01).fit(t[:, 0], y).decision_function(v[:, 1]),
        "GPA": g,
        "axis10": axis[10],
        "blend": (1 - w) * g + w * axis[a],
        "ridge_map": logistic(0.01).fit(fit[:, 0], y).decision_function(ridge.predict(q[:, 1])),
        "direct_ADC16": logistic(0.01).fit(fit[:, 1], y).decision_function(q[:, 1]),
    }, {"weight": w, "alpha": a, "fold_auroc": scores[w, a], "GPA_fold_auroc": scores[0, 1]}


def summary(y, site, predictions, contrasts):
    b = boot(y, site)
    r = {k: ranks(y, p, b) for k, p in predictions.items()}
    return {
        "n": len(y),
        "positive": int(y.sum()),
        "methods": {
            k: {"auroc": ci(r[k]), "auprc": average_precision_score(y, p)}
            for k, p in predictions.items()
        },
        "paired_auroc_delta": {
            name: ci(sum(w * r[k] for k, w in terms.items())) for name, terms in contrasts.items()
        },
    }


def third_view(train, query, y, site, yt, st):
    fit, q = project(train, query)
    b = boot(yt, st)
    rng = np.random.default_rng(SEED)
    methods = {
        "GPA2": 0,
        "HBV_025": 0.25,
        "HBV_05": 0.5,
        "HBV_1": 1,
        "ADC_copy": 1,
        "HBV_shuffle": 1,
    }
    all_stats = {}
    orders = [rng.permutation(len(y)) for _ in range(24)]
    for n in (20, 60, len(y)):
        collection = {k: [] for k in methods}
        for iteration, order in enumerate(orders):
            ids = order[:n] if n < len(y) else np.arange(n)
            anchor = fit[ids]
            shuffle = within_center_order(site[ids], rng)
            for name, w in methods.items():
                if n == len(y) and iteration and name != "HBV_shuffle":
                    continue
                views = anchor.copy()
                if name == "ADC_copy":
                    views[:, 2] = views[:, 1]
                if name == "HBV_shuffle":
                    views[:, 2] = views[shuffle, 2]
                r = rotations(views, [1, 1, w])
                t, v = apply(fit, r), apply(q, r)
                p = logistic(0.01).fit(t[:, 0], y).decision_function(v[:, 1])
                hits = (normalize(v[:, 0]) @ normalize(v[:, 1]).T).argmax(axis=1) == np.arange(
                    len(v)
                )
                collection[name].append(np.stack([ranks(yt, p, b), b @ hits / len(v)]))
        means = {k: np.mean(v, axis=0) for k, v in collection.items()}
        all_stats[n] = {
            "methods": {
                k: {
                    "auroc": ci(v[0]),
                    "top1": ci(v[1]),
                    "runs": len(collection[k]),
                    "draw_auc_range": [
                        float(f(z[0, 0] for z in collection[k])) for f in (min, max)
                    ],
                }
                for k, v in means.items()
            },
            "HBV_1_minus": {
                k: {
                    "auroc": ci((means["HBV_1"] - means[k])[0]),
                    "top1": ci((means["HBV_1"] - means[k])[1]),
                }
                for k in ("GPA2", "ADC_copy", "HBV_shuffle")
            },
        }
    return all_stats


def regional(rows, x, y, site, n):
    out = {}
    deltas = {}
    for feature in ("clean", "gland"):
        v = x.copy()
        for i, row in enumerate(rows):
            with np.load(ROOT / "features" / (row["case"] + ".npz")) as f:
                v[i, 1] = f[feature].mean(0) if feature == "clean" else f[feature]
        fit, query = project(v[:n], v[n:])
        raw = Alignment("RAW").fit(v[:n])
        a, q = raw.transform(v[:n]).astype(float), raw.transform(v[n:]).astype(float)
        r = rotations(fit, [1, 1, 1])
        models = {
            "RAW": (a, q, 0),
            "PCA16": (fit, query, 0),
            "GPA": (apply(fit, r), apply(query, r), 0),
            "direct_ADC16": (fit, query, 1),
        }
        for name, (t, q, src) in models.items():
            out[f"{feature}_{name}"] = (
                logistic(0.01).fit(t[:, src], y[:n]).decision_function(q[:, 1])
            )
            deltas[f"gland_minus_clean_{name}"] = {f"gland_{name}": 1, f"clean_{name}": -1}
    deltas["regional_x_GPA_vs_PCA16"] = {
        "gland_GPA": 1,
        "clean_GPA": -1,
        "gland_PCA16": -1,
        "clean_PCA16": 1,
    }
    return summary(y[n:], site[n:], out, deltas)


def main():
    rows, x, y, site = base()
    n = 180
    assert all(r["split"] == "train" for r in rows[:n]) and all(
        r["split"] == "test" for r in rows[n:]
    )
    ids = np.arange(len(y))
    panels = {"all": (ids[:n], ids[n:])}
    for s in np.unique(site):
        panels[str(s)] = (ids[(ids < n) & (site != s)], ids[(ids >= n) & (site == s)])
    report = {
        "dataset": "PI-CAI",
        "status": "retrospective_exploratory",
        "n_train": n,
        "seed": SEED,
        "protocol_sha256": hashlib.sha256(
            Path("docs/picai_transfer_round2_protocol.md").read_bytes()
        ).hexdigest(),
        "axis": {},
    }
    for key, (tr, te) in panels.items():
        p, selection = evaluate_axis(x[tr], x[te], y[tr], site[tr])
        contrasts = {f"blend_minus_{k}": {"blend": 1, k: -1} for k in ("RAW", "GPA")}
        report["axis"][key] = {"selection": selection, **summary(y[te], site[te], p, contrasts)}
        print("Axis:", key, selection, flush=True)
    report["third_view"] = third_view(x[:n], x[n:], y[:n], site[:n], y[n:], site[n:])
    print("Third-view controls done", flush=True)
    report["region"] = regional(rows, x, y, site, n)
    OUT.parent.mkdir(exist_ok=True, parents=True)
    OUT.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(OUT)


if __name__ == "__main__":
    with threadpool_limits(1):
        main()
