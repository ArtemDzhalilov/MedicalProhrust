"""Robust three-view GPA fusion for patient-level ISUP >=2 prediction."""

import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from medicalprohrust.experiments.alignment import Alignment
from medicalprohrust.experiments.metrics import bootstrap_counts, weighted_rank_metrics
from scripts.article_analysis import ROOT, base, ci, logistic
from scripts.run_picai_task_aware_gpa_followup import probability

OUT = Path("outputs/picai_robust_three_view_gpa")
PROTOCOL = Path("docs/picai_robust_three_view_gpa.md")
FACTORS = (2.0, 1.0, 0.5)
UNIFORM = (1, 1, 1)
DIFFUSION = (2, 1, 1)


def apply_rotation(z, rotation):
    return np.einsum("nmd,mdk->nmk", z, rotation)


def residuals(aligned, consensus):
    return np.linalg.norm(aligned - consensus[:, None], axis=-1)


def weights_from(residual, prior, threshold):
    return np.asarray(prior)[None, :] * np.minimum(1, threshold / np.maximum(residual, 1e-12))


def average(aligned, weights):
    return np.einsum("nm,nmd->nd", weights, aligned) / weights.sum(axis=1, keepdims=True)


def rotate(z, common, weights):
    cross = np.einsum("nmd,nm,nk->mdk", z, weights, common)
    u, _, vt = np.linalg.svd(cross, full_matrices=False)
    return u @ vt


def objective(aligned, common, prior, threshold):
    r = residuals(aligned, common)
    if np.isinf(threshold):
        return float(np.sum(prior * np.square(r) / 2))
    loss = np.where(r <= threshold, np.square(r) / 2, threshold * (r - threshold / 2))
    return float(np.sum(prior * loss))


def fit(z, prior, initial, threshold):
    rotation = initial.copy()
    aligned = apply_rotation(z, rotation)
    common = np.average(aligned, axis=1, weights=prior)
    # Start robust refinement from its own consensus for the initial rotations.
    common = consensus(aligned, prior, threshold)[0]
    history = [objective(aligned, common, prior, threshold)]
    for _ in range(200):
        weights = weights_from(residuals(aligned, common), prior, threshold)
        rotation = rotate(z, common, weights)
        aligned = apply_rotation(z, rotation)
        common = average(aligned, weights)
        value = objective(aligned, common, prior, threshold)
        assert np.isfinite(value) and value <= history[-1] + 1e-9 * max(1, history[-1])
        history.append(value)
        if history[-2] - value <= 1e-8 * max(1, history[-2]):
            break
    assert np.max(np.abs(rotation.transpose(0, 2, 1) @ rotation - np.eye(z.shape[-1]))) < 1e-8
    return rotation, dict(iterations=len(history) - 1, start=history[0], end=history[-1])


def consensus(aligned, prior, threshold):
    common = np.average(aligned, axis=1, weights=prior)
    weights = np.broadcast_to(np.array(prior, dtype=float), aligned.shape[:2]).copy()
    if np.isfinite(threshold):
        for _ in range(200):
            weights = weights_from(residuals(aligned, common), prior, threshold)
            new = average(aligned, weights)
            change = np.max(np.linalg.norm(new - common, axis=1))
            common = new
            if change < 1e-8:
                break
    return common, weights / weights.sum(1, keepdims=True)


def initial_rotation(z):
    return rotate(z, z[:, 0], np.ones(z.shape[:2]))


def robust_candidates(z, prior):
    standard, info = fit(z, prior, initial_rotation(z), np.inf)
    aligned = apply_rotation(z, standard)
    scale = np.median(residuals(aligned, np.average(aligned, axis=1, weights=prior)))
    assert np.isfinite(scale) and scale > 0
    return standard, info, scale


def tune(x, y, sites):
    scores = {
        name: {factor: [] for factor in FACTORS}
        for name in ("robust", "inference_only", "robust_balance")
    }
    for site in np.unique(sites):
        source = sites != site
        p = Alignment("RAW", pca_dim=16).fit(x[source])
        z, q = p.transform(x[source]), p.transform(x[~source])
        for prior, name in ((UNIFORM, "robust"), (DIFFUSION, "robust_balance")):
            ordinary, _, scale = robust_candidates(z, prior)
            for factor in FACTORS:
                threshold = scale * factor
                rotation, _ = fit(z, prior, ordinary, threshold)
                configurations = {name: rotation}
                if name == "robust":
                    configurations["inference_only"] = ordinary
                for key, r in configurations.items():
                    a = consensus(apply_rotation(z, r), prior, threshold)[0]
                    b = consensus(apply_rotation(q, r), prior, threshold)[0]
                    scores[key][factor].append(
                        roc_auc_score(y[~source], probability(a, y[source], b))
                    )
    chosen = {k: max(FACTORS, key=lambda factor: np.mean(v[factor])) for k, v in scores.items()}
    return chosen, scores


def models(x, y, sites):
    chosen, validation = tune(x, y, sites)
    p = Alignment("RAW", pca_dim=16).fit(x)
    z = p.transform(x)
    configs = {}
    for prior, ordinary, robust in (
        (UNIFORM, "gpa", "robust"),
        (DIFFUSION, "gpa_balance", "robust_balance"),
    ):
        r, info, scale = robust_candidates(z, prior)
        configs[ordinary] = (r, prior, np.inf, info)
        threshold = chosen[robust] * scale
        fitted, diagnostics = fit(z, prior, r, threshold)
        configs[robust] = (fitted, prior, threshold, diagnostics)
        if ordinary == "gpa":
            configs["inference_only"] = (r, prior, chosen["inference_only"] * scale, info)
    pair, info = fit(z[:, :2], (1, 1), initial_rotation(z[:, :2]), np.inf)
    configs["gpa_two"] = (pair, (1, 1), np.inf, info)
    heads = {}
    for name, (r, prior, threshold, _) in configs.items():
        a = apply_rotation(z[:, : len(prior)], r)
        heads[name] = logistic(0.01).fit(consensus(a, prior, threshold)[0], y)
    concat = logistic(0.01).fit(z.reshape(len(z), -1), y)
    late = [logistic(0.01).fit(z[:, m], y) for m in range(3)]
    return p, configs, heads, concat, late, chosen, validation


def predict(bundle, x):
    p, configs, heads, concat, late, _, _ = bundle
    q = p.transform(x)
    scores = {}
    weights = {}
    for name, (r, prior, threshold, _) in configs.items():
        common, w = consensus(apply_rotation(q[:, : len(prior)], r), prior, threshold)
        scores[name] = heads[name].predict_proba(common)[:, 1]
        weights[name] = w
    scores["concat"] = concat.predict_proba(q.reshape(len(q), -1))[:, 1]
    scores["ensemble"] = np.mean(
        [h.predict_proba(q[:, m])[:, 1] for m, h in enumerate(late)], axis=0
    )
    return scores, weights


def main():
    rows, x, y, site = base()
    assert x.shape == (475, 3, 384) and np.isfinite(x).all()
    ids = np.array([r["patient"] for r in rows])
    assert len(set(ids)) == 475
    dev = np.array([r["split"] == "train" for r in rows])
    assert dev.sum() == 180 and (~dev).sum() == 295 and y[~dev].sum() == 90
    stats, stored, details, parameters = {}, {}, {}, {}
    for index, center in enumerate(np.unique(site)):
        source = dev & (site != center)
        test = ~dev & (site == center)
        bundle = models(x[source], y[source], site[source])
        query = x[test].copy()
        adc = []
        for row in np.array(rows, dtype=object)[test]:
            with np.load(ROOT / "features" / f"{row['case']}.npz") as f:
                adc.append(f["lowres"])
        query[:, 1] = np.stack(adc)
        clean, clean_weights = predict(bundle, x[test])
        low, low_weights = predict(bundle, query)
        counts = np.vstack(
            [
                np.ones(test.sum(), dtype=int),
                bootstrap_counts(y[test], site[test], 5000, 66844 + index),
            ]
        )
        estimates = {}
        for condition, predictions in (("clean", clean), ("lowres_adc", low)):
            estimates[condition] = {}
            for name, p in predictions.items():
                auc, ap = weighted_rank_metrics(y[test], p, counts)
                assert np.isclose(roc_auc_score(y[test], p), auc[0])
                estimates[condition][name] = dict(auroc=auc, ap=ap)
                stored[f"{center}_{condition}_{name}"] = p
        stored[f"{center}_ids"] = ids[test]
        stored[f"{center}_source_ids"] = ids[source]
        stored[f"{center}_y"] = y[test]
        for name, (r, _, _, _) in bundle[1].items():
            parameters[f"{center}_{name}_rotation"] = r
            stored[f"{center}_weights_clean_{name}"] = clean_weights[name]
            stored[f"{center}_weights_lowres_{name}"] = low_weights[name]
        parameters[f"{center}_pca"] = np.stack(bundle[0].pca_)
        parameters[f"{center}_mean"] = bundle[0].standardizer_.mean_
        parameters[f"{center}_scale"] = bundle[0].standardizer_.scale_
        stats[center] = estimates
        details[center] = dict(
            n=int(test.sum()),
            positive=int(y[test].sum()),
            train=int(source.sum()),
            tuning=bundle[5],
            validation=bundle[6],
            fit={
                k: dict(threshold=float(v[2]) if np.isfinite(v[2]) else None, **v[3])
                for k, v in bundle[1].items()
            },
            clean_auroc={k: float(v["auroc"][0]) for k, v in estimates["clean"].items()},
            robust_weights_clean=clean_weights["robust"].mean(0).tolist(),
            robust_weights_lowres=low_weights["robust"].mean(0).tolist(),
        )
        print(center, details[center]["tuning"], details[center]["clean_auroc"], flush=True)
    macro = {
        condition: {
            name: {
                metric: np.mean([s[condition][name][metric] for s in stats.values()], axis=0)
                for metric in ("auroc", "ap")
            }
            for name in clean
        }
        for condition in ("clean", "lowres_adc")
    }
    pairs = [
        ("robust", "gpa"),
        ("robust", "ensemble"),
        ("robust", "concat"),
        ("robust", "gpa_two"),
        ("robust", "inference_only"),
        ("robust_balance", "gpa_balance"),
        ("robust_balance", "robust"),
    ]
    report = dict(
        protocol_sha256=hashlib.sha256(PROTOCOL.read_bytes()).hexdigest(),
        centers=details,
        macro={
            condition: {name: {k: ci(v) for k, v in metrics.items()} for name, metrics in m.items()}
            for condition, m in macro.items()
        },
        delta={
            condition: {
                f"{a}_minus_{b}": {k: ci(m[a][k] - m[b][k]) for k in ("auroc", "ap")}
                for a, b in pairs
            }
            for condition, m in macro.items()
        },
    )
    report["difference_in_robustness"] = ci(
        (macro["lowres_adc"]["robust"]["auroc"] - macro["clean"]["robust"]["auroc"])
        - (macro["lowres_adc"]["gpa"]["auroc"] - macro["clean"]["gpa"]["auroc"])
    )
    OUT.mkdir(exist_ok=True, parents=True)
    (OUT / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    np.savez_compressed(OUT / "predictions.npz", **stored)
    np.savez_compressed(OUT / "rotations.npz", **parameters)


if __name__ == "__main__":
    with threadpool_limits(2):
        main()
