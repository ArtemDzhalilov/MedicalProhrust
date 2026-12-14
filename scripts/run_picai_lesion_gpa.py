"""Evaluate paired patch alignment with held-out centers on two PI-CAI blocks."""

import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from medicalprohrust.experiments.alignment import Alignment
from medicalprohrust.experiments.metrics import bootstrap_counts
from scripts.article_analysis import ci, logistic, ranks
from scripts.picai_lesion_gpa_extract import OUT
from scripts.run_picai_level_replication import panel

PROTOCOL = Path("docs/picai_lesion_gpa_protocol.md")
SEED = 130426


def fit_heads(features, y, source, test, seed):
    patches = features[source]
    transform = Alignment("GPA", pca_dim=16).fit(patches.reshape(-1, 2, 384))
    # PCA and rotations are linear after centering, so pooling can precede projection.
    means = features.mean(1, dtype=float)
    raw = transform._preprocess(means)
    aligned = transform.transform(means).astype(float)
    rng = np.random.default_rng(seed)
    projected = transform._preprocess(patches.reshape(-1, 2, 384)).reshape(-1, 52, 2, 16)
    shuffled = projected.copy()
    for patient in shuffled:
        patient[:, 1] = patient[rng.permutation(52), 1]
    null = Alignment("GPA", standardize=False).fit(shuffled.reshape(-1, 2, 16))

    def predict(values):
        model = logistic(0.01).fit(values[source], y[source])
        return model.predict_proba(values[test])[:, 1]

    return {
        "gpa": predict(aligned.mean(1)),
        "concat": predict(raw.reshape(len(features), -1)),
        "ensemble": (predict(raw[:, 0]) + predict(raw[:, 1])) / 2,
        "shuffled": predict(null.transform(raw).astype(float).mean(1)),
    }


def distance_control(features, keep, y, source, test, native):
    eligible = keep.any(axis=1)
    train = source & eligible
    valid_test = test & eligible
    transform = Alignment("GPA", pca_dim=16).fit(features[train][keep[train]])
    means = np.einsum("np,npmd->nmd", keep.astype(float), features)
    means /= np.maximum(keep.sum(axis=1), 1)[:, None, None]
    vectors = transform.transform(means).mean(1).astype(float)
    model = logistic(0.01).fit(vectors[train], y[train])
    prediction = native[test].copy()
    if valid_test.any():
        prediction[eligible[test]] = model.predict_proba(vectors[valid_test])[:, 1]
    return prediction


def evaluate(extra):
    rows, _, y, site, _, decoder = panel(extra)
    patient = np.array([r["patient"] for r in rows])
    assert len(set(patient)) == len(rows)
    dev = np.arange(len(y)) < 180
    features, distances, scores = [], [], []
    for row in rows:
        with np.load(OUT / "pairs" / (row["case"] + ".npz")) as f:
            features.append(f["features"])
            distances.append(f["distances"])
            scores.append(f["scores"])
    level_scores = np.stack(scores)
    native = np.sort(level_scores, axis=2)[:, :, -2:].mean((1, 2))
    features = np.stack(features)
    keep = np.stack(distances) <= 5
    assert features.shape == (len(rows), 52, 2, 384) and np.isfinite(features).all()
    if extra:
        np.testing.assert_allclose(native[~dev], decoder["native_top2"], rtol=0, atol=2e-5)
    results, sites, stored = {}, {}, {}
    for index, center in enumerate(np.unique(site)):
        source = dev & (site != center)
        test = ~dev & (site == center)
        pred = fit_heads(features, y, source, test, SEED + index)
        pred["near"] = distance_control(features, keep, y, source, test, native)
        for key, value in list(pred.items()):
            pred["blend_" + key] = 0.75 * native[test] + 0.25 * value
        pred["decoder"] = native[test]
        pred["decoder_max"] = level_scores[test].max(2).mean(1)
        pred["decoder_t2"] = np.sort(level_scores[test, 0])[:, -2:].mean(1)
        pred["decoder_adc"] = np.sort(level_scores[test, 1])[:, -2:].mean(1)
        counts = bootstrap_counts(y[test], site[test], 5000, SEED + index + 10 * int(extra))
        draws = np.vstack([np.ones(test.sum(), dtype=int), counts])
        stats = {k: ranks(y[test], v, draws) for k, v in pred.items()}
        for k, v in stats.items():
            assert np.isclose(v[0], roc_auc_score(y[test], pred[k]))
        results[center] = stats
        sites[center] = dict(
            train=int(source.sum()),
            test=int(test.sum()),
            positive=int(y[test].sum()),
            auc={k: float(v[0]) for k, v in stats.items()},
        )
        stored[center + "_source"] = patient[source]
        stored[center + "_test"] = patient[test]
        stored[center + "_label"] = y[test]
        stored.update({center + "_" + k: v for k, v in pred.items()})
    macro = {k: np.mean([s[k] for s in results.values()], axis=0) for k in pred}
    comparisons = [("blend_gpa", "decoder"), ("blend_near", "decoder"), ("blend_near", "blend_gpa")]
    comparisons.extend(("decoder", key) for key in ("decoder_max", "decoder_t2", "decoder_adc"))
    for method in ("concat", "ensemble", "shuffled"):
        comparisons.extend([("gpa", method), ("blend_gpa", "blend_" + method)])
    np.savez_compressed(OUT / ("extra.npz" if extra else "base.npz"), **stored)
    summary = dict(
        n=int((~dev).sum()),
        positive=int(y[~dev].sum()),
        centers=sites,
        excluded_fraction=float(1 - keep[~dev].mean()),
        no_pairs=int((~keep[~dev].any(axis=1)).sum()),
        distance_median_p95_mm=np.quantile(np.stack(distances)[~dev], [0.5, 0.95]).tolist(),
        auroc={k: ci(v) for k, v in macro.items()},
        delta={a + "_minus_" + b: ci(macro[a] - macro[b]) for a, b in comparisons},
    )
    return summary, macro["blend_gpa"] - macro["decoder"]


if __name__ == "__main__":
    with threadpool_limits(2):
        report = dict(seed=SEED, protocol_sha256=hashlib.sha256(PROTOCOL.read_bytes()).hexdigest())
        effects = {}
        for block in ("extra", "base"):
            report[block], effects[block] = evaluate(block == "extra")
            print(block, report[block]["delta"], flush=True)
        report["exploratory_base_minus_extra"] = ci(effects["base"] - effects["extra"])
        (OUT / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + chr(10))
