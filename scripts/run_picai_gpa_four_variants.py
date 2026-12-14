"""Compare four GPA modifications with common patient and center splits."""

import hashlib
import json
from itertools import product
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from medicalprohrust.experiments.alignment import Alignment
from medicalprohrust.experiments.metrics import bootstrap_counts, weighted_rank_metrics
from scripts.article_analysis import base, ci, logistic
from scripts.picai_lesion_gpa_extract import OUT as LOCAL
from scripts.run_picai_adc_level_head import slice_heads
from scripts.run_picai_robust_three_view_gpa import apply_rotation, fit, initial_rotation
from scripts.run_picai_task_aware_gpa import probability

OUT = Path("outputs/picai_gpa_four_variants")
PROTOCOL = Path("docs/picai_gpa_four_variants_protocol.md")
VARIANTS = ("partial", "hierarchy", "local_top2", "shared_head")
OPTIONS = tuple(product((12, 8, 4, 2), (0, 0.25, 0.5, 1)))


def project(x, source):
    return Alignment("RAW", pca_dim=16).fit(x[source]).transform(x).astype(float)


def aligned(z, source, prior):
    data = z[source]
    matrix, _ = fit(data, prior, initial_rotation(data), np.inf)
    return apply_rotation(z, matrix)


def partial_axes(values, source):
    vectors = values[source] - values[source].mean(axis=0)
    cross = np.einsum("nmd,nqk->mqdk", vectors, vectors)
    covariance = sum(cross[i, j] for i in range(3) for j in range(3) if i != j)
    _, basis = np.linalg.eigh((covariance + covariance.T) / 2)
    return values @ basis[:, ::-1]


def hierarchical_views(z, source, first_pair=(1, 2)):
    remaining = next(i for i in range(3) if i not in first_pair)
    merged = aligned(z[:, first_pair], source, (1, 1)).mean(1)
    return aligned(np.stack([z[:, remaining], merged], 1), source, (1, 1))


def partial_features(z, k, scale):
    shared = z[:, :, :k].mean(axis=1)
    if scale == 0:
        return shared
    return np.c_[shared, scale * z[:, :, k:].reshape(len(z), -1)]


def tune(x, y, site):
    scores = {choice: [] for choice in OPTIONS}
    for center in np.unique(site):
        source = site != center
        z = project(x, source)
        q = partial_axes(aligned(z, source, (1, 1, 1)), source)
        for choice in OPTIONS:
            features = partial_features(q, *choice)
            p = probability(features[source], y[source], features[~source])
            scores[choice].append(roc_auc_score(y[~source], p))
    return max(OPTIONS, key=lambda k: np.mean(scores[k])), scores


def shared_head(q, y, source, test):
    train = q[source].reshape(-1, q.shape[-1])
    head = logistic(0.01).fit(
        train, np.repeat(y[source], 3), sample_weight=np.full(len(train), 1 / 3)
    )
    return head.predict_proba(q[test].reshape(-1, q.shape[-1]))[:, 1].reshape(-1, 3).mean(1)


def evaluate(x, patches, y, site, source, test):
    choice, validation = tune(x[source], y[source], site[source])
    z = project(x, source)
    q = aligned(z, source, (1, 1, 1))
    axes = partial_axes(q, source)
    with_residual = max(
        (option for option in OPTIONS if option[1] > 0),
        key=lambda option: np.mean(validation[option]),
    )
    hierarchy = hierarchical_views(z, source).mean(1)
    features = {
        "partial": partial_features(axes, *choice),
        "partial_no_residual": partial_features(axes, choice[0], 0),
        "partial_with_residual": partial_features(axes, *with_residual),
        "hierarchy": hierarchy,
        "gpa": q.mean(1),
        "gpa_balanced": np.average(aligned(z, source, (2, 1, 1)), axis=1, weights=(2, 1, 1)),
        "gpa_two": aligned(z[:, :2], source, (1, 1)).mean(1),
        "concat": z.reshape(len(z), -1),
    }
    scores = {k: probability(v[source], y[source], v[test]) for k, v in features.items()}
    scores["shared_head"] = shared_head(q, y, source, test)
    scores["shared_head_unaligned"] = shared_head(z, y, source, test)
    scores["ensemble"] = np.mean(
        [probability(z[source, m], y[source], z[test, m]) for m in range(3)], axis=0
    )
    raw = Alignment("RAW", pca_dim=16).fit(patches[source].reshape(-1, 2, 384))
    pa = raw.transform(patches.reshape(-1, 2, 384)).astype(float).reshape(len(x), 52, 2, 16)
    pair_training = pa[source].reshape(-1, 2, 16)
    r, _ = fit(pair_training, (1, 1), initial_rotation(pair_training), np.inf)
    local = apply_rotation(pa.reshape(-1, 2, 16), r).reshape(len(x), 52, 2, 16).mean(2)
    scores["local_mean"], scores["local_top2"] = slice_heads(local, y, source, test)
    _, scores["local_concat_top2"] = slice_heads(pa.reshape(len(x), 52, 32), y, source, test)
    return (
        scores,
        choice,
        with_residual,
        [dict(k=k, scale=s, auroc=v) for (k, s), v in validation.items()],
    )


def main():
    rows, x, y, site = base()
    dev = np.array([row["split"] == "train" for row in rows])
    ids = np.array([r["patient"] for r in rows])
    assert len(set(ids)) == 475 and dev.sum() == 180 and y[~dev].sum() == 90
    samples = []
    hashes = []
    for row in rows:
        path = LOCAL / "pairs" / f"{row['case']}.npz"
        with np.load(path) as f:
            samples.append(f["features"])
        hashes.append(hashlib.sha256(path.read_bytes()).hexdigest())
    patches = np.stack(samples)
    assert (
        patches.shape == (475, 52, 2, 384) and np.isfinite(patches).all() and np.isfinite(x).all()
    )
    stats, details, stored = {}, {}, {}
    for i, center in enumerate(np.unique(site)):
        source = dev & (site != center)
        test = ~dev & (site == center)
        scores, choice, with_residual, validation = evaluate(x, patches, y, site, source, test)
        c = bootstrap_counts(y[test], site[test], 5000, 198427 + i)
        counts = np.vstack([np.ones(test.sum(), dtype=int), c])
        stats[center] = {
            k: dict(zip(("auroc", "ap"), weighted_rank_metrics(y[test], p, counts), strict=True))
            for k, p in scores.items()
        }
        for name, p in scores.items():
            assert np.isclose(roc_auc_score(y[test], p), stats[center][name]["auroc"][0])
            stored[f"{center}_{name}"] = p
        stored[f"{center}_ids"] = ids[test]
        stored[f"{center}_y"] = y[test]
        stored[f"{center}_source_ids"] = ids[source]
        details[center] = dict(
            n=int(test.sum()),
            positive=int(y[test].sum()),
            train=int(source.sum()),
            partial=dict(
                k=choice[0],
                residual_scale=choice[1],
                validation=validation,
                best_positive_scale=with_residual,
            ),
            auroc={k: float(v["auroc"][0]) for k, v in stats[center].items()},
        )
    macro = {
        name: {
            metric: np.mean([s[name][metric] for s in stats.values()], axis=0)
            for metric in ("auroc", "ap")
        }
        for name in scores
    }
    winner = max(VARIANTS, key=lambda k: macro[k]["auroc"][0])
    controls = set(scores) - set(VARIANTS) - {"partial_with_residual"}
    control = max(sorted(controls), key=lambda k: macro[k]["auroc"][0])
    peers = {
        "partial": ["partial_no_residual", "concat"],
        "hierarchy": ["gpa_balanced", "gpa_two"],
        "local_top2": ["local_mean", "local_concat_top2"],
        "shared_head": ["shared_head_unaligned"],
    }
    contrasts = {
        name: {
            k: ci(macro[name]["auroc"] - macro[k]["auroc"])
            for k in dict.fromkeys(["gpa", "ensemble", control, *peers[name]])
        }
        for name in VARIANTS
    }
    contrasts["partial_with_residual"] = {
        "partial": ci(macro["partial_with_residual"]["auroc"] - macro["partial"]["auroc"])
    }
    result = dict(
        protocol_sha256=hashlib.sha256(PROTOCOL.read_bytes()).hexdigest(),
        sample_sha256=hashlib.sha256(x.tobytes()).hexdigest(),
        centers=details,
        macro={k: {m: ci(v) for m, v in metrics.items()} for k, metrics in macro.items()},
        delta=contrasts,
        winner=winner,
        best_control=control,
    )
    OUT.mkdir(exist_ok=True, parents=True)
    (OUT / "report.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    (OUT / "inputs.json").write_text(
        json.dumps(dict(zip((r["case"] for r in rows), hashes, strict=True)), indent=2)
    )
    np.savez_compressed(OUT / "predictions.npz", **stored)


if __name__ == "__main__":
    torch.set_num_threads(1)
    with threadpool_limits(2):
        main()
