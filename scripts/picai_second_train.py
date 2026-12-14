"""Cross-fitted local predictors and patient-level secondary review on PI-CAI."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import SimpleITK as sitk
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from scripts.article_analysis import logistic
from scripts.picai_discordance import LABELS_COMMIT, SEED, TE, TR, VA, data, signals, threshold
from scripts.picai_second_features import FEATURES, MM, OUT, SHAPE, digest

PROTOCOL = Path("docs/picai_second_read_protocol.md")
MODELS = ("joint", "adcmap", "linear")
CUT = 0.22193039071825055


def arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--tree", type=Path, required=True)
    a = parser.parse_args()
    d = json.loads(a.tree.read_text())
    assert d["sha"] == LABELS_COMMIT
    return a.labels, {r["path"]: r["sha"] for r in d["tree"]}


def load(key):
    with np.load(FEATURES / (key + ".npz")) as f:
        return f["features"]


def annotation(key, labels, hashes):
    path = next(
        labels / "csPCa_lesion_delineations/human_expert" / g / (key + ".nii.gz")
        for g in ["Pooch25", "resampled"]
        if (labels / "csPCa_lesion_delineations/human_expert" / g / (key + ".nii.gz")).exists()
    )
    raw = path.read_bytes()
    assert (
        hashlib.sha1(f"blob {len(raw)}\0".encode() + raw).hexdigest()
        == hashes[str(path.relative_to(labels))]
    )
    im = sitk.ReadImage(str(path))
    mask = sitk.GetArrayFromImage(im) >= (1 if path.parent.name == "Pooch25" else 2)
    assert mask.any()
    with np.load(FEATURES / (key + ".npz")) as f:
        points = MM[:, ::-1] @ f["direction"].T + f["center"]
    origin = np.array(im.GetOrigin())
    orientation = np.array(im.GetDirection()).reshape(3, 3)
    spacing = np.array(im.GetSpacing())
    positive = (np.argwhere(mask)[:, ::-1] * spacing) @ orientation.T + origin
    distances = cKDTree(positive).query(points, distance_upper_bound=3.00001)[0]
    vox = np.floor(((points - origin) @ orientation) / spacing + 0.5).astype(int)[:, ::-1]
    valid = np.all((vox >= 0) & (vox < np.array(mask.shape)), axis=1)
    strict = np.zeros(len(points), bool)
    strict[valid] = mask[tuple(vox[valid].T)]
    return strict | (distances <= 3.000001), strict, float(mask.sum() * spacing.prod() / 1000)


def peaks(scores):
    vals = gaussian_filter(scores.reshape(SHAPE), 0.75).ravel()
    available = vals.copy()
    selected = []
    for _ in range(3):
        i = available.argmax()
        selected.append(i)
        available[np.linalg.norm(MM - MM[i], axis=1) < 10] = -np.inf
    return selected, np.r_[
        vals[selected],
        np.partition(vals, -20)[-20:].mean(),
        np.quantile(vals, [0.9, 0.99]),
        vals.mean(),
    ]


def sampled(cases, y, labels, hashes):
    rng = np.random.default_rng(SEED)
    parts = []
    hits = np.zeros((len(TR), len(MM)), bool)
    for i in TR:
        if y[i]:
            hits[i] = annotation(cases[i], labels, hashes)[0]
        pos = np.flatnonzero(hits[i])
        neg = rng.choice(np.flatnonzero(~hits[i]), 700, replace=False)
        idx = np.r_[pos, neg]
        parts.append((load(cases[i])[idx], hits[i, idx]))
    return parts, hits


def train_maps(parts, idx, full):
    x, y = [np.concatenate([parts[i][col] for i in idx]) for col in (0, 1)]

    def tree(v):
        return HistGradientBoostingClassifier(
            learning_rate=0.08,
            max_iter=70,
            max_leaf_nodes=15,
            min_samples_leaf=40,
            l2_regularization=2,
            early_stopping=False,
            random_state=SEED,
        ).fit(v, y)

    assert x.shape[1] == 50
    models = {"joint": tree(x)}
    if full:
        models["adcmap"] = tree(x[:, :30])
        models["linear"] = make_pipeline(StandardScaler(), logistic(0.01)).fit(x, y)
    return models


def score_maps(keys, idx, models, loc, summary):
    for start in range(0, len(idx), 6):
        group = idx[start : start + 6]
        inputs = np.vstack([load(keys[i]) for i in group])
        for k, m in models.items():
            prob = m.predict_proba(inputs[:, :30] if k == "adcmap" else inputs)[:, 1].reshape(
                len(group), -1
            )
            for i, v in zip(group, prob, strict=True):
                loc[k][i], summary[k][i] = peaks(v)


def run():
    labels, hashes = arguments()
    cases, x, levels, _, y, _, _ = data()
    fingerprints = []
    for key in cases:
        with np.load(FEATURES / (key + ".npz")) as f:
            fingerprints.append(f["hashes"].tolist())
    for seq in zip(*fingerprints):
        for a, b in [(TR, TE), (TR, VA), (TE, VA)]:
            assert not set(np.array(seq)[a]) & set(np.array(seq)[b])
    parts, hit = sampled(cases, y, labels, hashes)
    print("Training cases with reachable lesions", hit.any(1).sum(), flush=True)
    n = len(cases)
    loc = {k: np.full((n, 3), -1, dtype=int) for k in MODELS}
    summary = {k: np.full((n, 7), np.nan) for k in MODELS}
    probs = {k: np.full(n, np.nan) for k in ["score", "t2", "adc", "hbv", "geo", "disagreement"]}
    folds = StratifiedKFold(5, shuffle=True, random_state=SEED)
    for step, (tr, hold) in enumerate([*folds.split(TR, y[TR]), (TR, np.r_[TE, VA])]):
        assert set(tr).isdisjoint(hold)
        p, _, _ = signals(x, levels, y, tr, hold)
        for k in probs:
            probs[k][hold] = p[k]
        models = train_maps(parts, tr, step == 5)
        score_maps(cases, hold, models, loc, summary)
        print("Scored block", step + 1, len(hold), flush=True)
    assert np.isclose(threshold(y[VA], probs["score"][VA], 0.8), CUT)
    assert np.isfinite(summary["joint"]).all()
    # The third series is absent in part of validation. Only use it for the fixed-size queue.
    probs["hbv"][VA] = np.nan
    common = np.column_stack([probs[k] for k in ("score", "t2", "adc", "disagreement")])
    maps = summary["joint"]
    combined = np.c_[common, maps]
    reachable = hit[TR, loc["joint"][TR, 0]].astype(int)
    targets = np.zeros(n, dtype=int)
    targets[TR] = reachable
    negative = TR[probs["score"][TR] < CUT]
    queue = {
        **probs,
        "peak": maps[:, 0],
        "adc_peak": summary["adcmap"][:, 0],
        "linear_peak": summary["linear"][:, 0],
    }
    stats = {}
    for k, z, idx, out in [
        ("primary", combined, TR, y),
        ("global", common, TR, y),
        ("local", maps, TR, y),
        ("negatives", combined, negative, y),
        ("target_hit", combined, TR, targets),
        ("plus_hbv", np.c_[combined, probs["hbv"]], TR, y),
    ]:
        fit = make_pipeline(StandardScaler(), logistic(0.1)).fit(z[idx], out[idx])
        predict = TE if k == "plus_hbv" else np.r_[TE, VA]
        queue[k] = np.full(n, np.nan)
        queue[k][predict] = fit.predict_proba(z[predict])[:, 1]
        stats[k] = [int(len(idx)), int(out[idx].sum())]
    assert all(np.isfinite(v[TE]).all() for v in queue.values())
    pred = OUT / "predictions.npz"
    np.savez_compressed(pred, cases=cases, **queue, **{"loc_" + k: v for k, v in loc.items()})
    record = dict(
        protocol=digest(PROTOCOL),
        features_code=digest(Path("scripts/picai_second_features.py")),
        code=digest(Path(__file__)),
        predictions=digest(pred),
        inputs=hashlib.sha256(json.dumps(fingerprints).encode()).hexdigest(),
        labels_commit=LABELS_COMMIT,
        fit_counts=stats,
        train_reachable=int(sum(hit.any(1))),
        seed=SEED,
    )
    (OUT / "record.json").write_text(json.dumps(record, indent=2))
    print(stats)


if __name__ == "__main__":
    with threadpool_limits(2):
        run()
