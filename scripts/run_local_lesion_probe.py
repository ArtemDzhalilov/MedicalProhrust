"""Full-dimensional local probes with lesion and patient supervision."""

import json
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from threadpoolctl import threadpool_limits

from medicalprohrust.experiments.alignment import Alignment
from scripts.local_confirmation import OUT as REF
from scripts.local_lesion_targets import OUT, PAIRS
from scripts.run_picai_pathology import (
    aligned,
    base,
    bootstrap_counts,
    ci,
    digest,
    load_inputs,
    logistic,
    mil,
    project,
    weighted_rank_metrics,
)
from scripts.run_picai_task_aware_contours import OUT as COORDS
from scripts.run_picai_task_aware_contours import contour


def polar(a):
    u, _, vt = np.linalg.svd(a, full_matrices=False)
    return u @ vt


def rotations(x, limit=100):
    _, m, d = x.shape
    mat = x.astype(float).reshape(len(x), -1)
    gram = mat.T @ mat
    r = polar(gram[:, :d].reshape(m, d, d)).reshape(m * d, d)

    def objective(r):
        return gram.trace() - np.sum(r * (gram @ r)) / m

    prev = objective(r)
    for it in range(200 if d == 16 else limit):
        r = polar((gram @ r).reshape(m, d, d)).reshape(m * d, d)
        loss = objective(r)
        assert loss <= prev + 1e-8 * prev
        if prev - loss <= 1e-8 * prev:
            break
        prev = loss
    rot = r.reshape(m, d, d)
    np.testing.assert_allclose(
        rot.transpose(0, 2, 1) @ rot, np.tile(np.eye(d), (m, 1, 1)), atol=1e-8
    )
    return rot, it + 1


def models(bag, y, t, n):
    def patient(f):
        return logistic(0.01).fit(f[:n], y).decision_function(f[n:])

    mean = bag.mean(1, dtype=float)
    result = {"patient": patient(mean), "moments": patient(np.c_[mean, bag.std(1)])}
    rng = np.random.default_rng(13)
    for key, labels in [("lesion", t), ("shuffle", np.stack([rng.permutation(row) for row in t]))]:
        valid = labels >= 0
        target = labels[valid]
        w = n / (2 * np.bincount(target)[target])
        model = logistic(0.01).fit(bag[:n][valid], target, sample_weight=w)
        logits = bag[n:] @ model.coef_[0] + model.intercept_[0]
        result[key] = np.sort(logits, axis=1)[:, -5:].mean(1)
    return result


def fold(patch, y, train, test, targets, limit, expanded):
    n = train.sum()
    idx = np.r_[np.flatnonzero(train), np.flatnonzero(test)]
    data = patch[idx].reshape(-1, 3, 384)
    source = np.arange(len(data)) < 52 * n
    result = {}
    diag = {}
    for dim in (16, 384):
        z = (
            project(data, source)
            if dim == 16
            else Alignment("RAW").fit(data[source]).transform(data)
        )
        rot, diag[str(dim)] = rotations(z[source], limit)
        g = sum(z[:, j] @ rot[j] for j in range(3)) / 3
        if dim == 16:
            np.testing.assert_allclose(g, aligned(z, source, (1, 1, 1)).mean(1), atol=1e-6)
        if expanded and dim == 16:
            result["expanded_mil"] = mil(
                z.reshape(len(idx), 52, 48),
                y[idx],
                np.arange(len(idx)) < n,
                np.arange(len(idx)) >= n,
            )[0].mean(0, dtype=float)
        for tag, v in [("gpa", g), ("raw", z)]:
            p = models(v.reshape(len(idx), 52, -1), y[train], targets[train[: len(targets)]], n)
            for name, pred in p.items():
                result[f"{tag}{dim}_{name}"] = pred
    return result, diag


def report(scores, site, y):
    metrics = {}
    for i, c in enumerate(np.unique(site)):
        sel = site == c
        t = y[sel]
        counts = np.vstack([np.ones(len(t)), bootstrap_counts(t, site[sel], 5000, 198427 + i)])
        for k, p in scores.items():
            a, b = weighted_rank_metrics(t, p[sel], counts)
            np.testing.assert_allclose(
                [a[0], b[0]], [roc_auc_score(t, p[sel]), average_precision_score(t, p[sel])]
            )
            metrics.setdefault(k, []).append([a, b])
    macro = {k: np.mean(v, 0) for k, v in metrics.items()}
    summary = {
        k: dict(auc=ci(v[0]), ap=ci(v[1]), centers=[float(x[0][0]) for x in metrics[k]])
        for k, v in macro.items()
    }
    delta = {k: {ref: ci(a[0] - b[0]) for ref, b in macro.items()} for k, a in macro.items()}
    return dict(summary=summary, delta=delta)


def extend(rows, y, t):
    tree = json.loads(Path("/tmp/picai-labels-pinned.json").read_text())
    hashes = {e["path"]: e["sha"] for e in tree["tree"] if e["type"] == "blob"}
    labels = np.zeros((475, 52), dtype=int)
    labels[:180] = t
    for i in np.flatnonzero(y[180:475]) + 180:
        name = rows[i]["case"] + ".npz"
        with np.load(PAIRS / "pairs" / name) as f, np.load(COORDS / "scores" / name) as h:
            _, first, inverse = np.unique(
                f["features"], axis=0, return_index=True, return_inverse=True
            )
            assert len(first) == len(h["coords"])
            valid, hit = contour(
                rows[i]["case"], h["coords"], Path("/tmp/picai-labels-audit"), hashes
            )
            labels[i] = np.where(valid, hit.astype(int), -1)[
                np.argsort(np.argsort(first))[inverse.flatten()]
            ]
    np.testing.assert_array_equal(labels[:180], t)
    return labels


def main():
    torch.set_num_threads(1)
    mode = sys.argv[1] if len(sys.argv) > 1 else "primary"
    assert mode in ("primary", "extended", "long")
    expanded = mode == "extended"
    limit = 100 if mode == "primary" else 500
    folder = OUT if mode == "primary" else OUT / mode
    folder.mkdir(exist_ok=True)
    rows, _, y, site = base()
    patch, _, _, hashes = load_inputs(rows)
    ids = [r["patient"] for r in rows]
    with np.load(OUT / "targets.npz") as f:
        np.testing.assert_array_equal(f["ids"], ids[:180])
        t = f["labels"]
    assert np.all(t[y[:180] == 0] == 0)
    extra = []
    for k in json.loads((REF / "augmented_lock.json").read_text()):
        with np.load(REF / "extra" / (k + ".npz")) as f:
            extra.append(f["features"])
        ids.append(k.split("_")[0])
    patch = np.concatenate([patch, np.stack(extra)])
    ids = np.array(ids)
    assert len(set(ids)) == 644 and all(r["split"] == "train" for r in rows[:180])
    with np.load(REF / "augmented_predictions.npz") as f:
        np.testing.assert_array_equal(f["ids"], ids[475:])
        site = np.r_[site, f["site"]]
    y = np.r_[y, np.load(REF / "augmented_labels.npy")]
    dev = np.arange(len(ids)) < 180
    if expanded:
        t = extend(rows, y, t)
    scores = {}
    plan = Path("docs/local_lesion_probe_protocol.md")
    result = {
        "files": {
            str(p): digest(p)
            for p in (
                plan,
                Path(__file__),
                Path("scripts/local_lesion_targets.py"),
                OUT / "targets.npz",
                REF / "augmented_lock.json",
                REF / "old.json",
            )
        }
    }
    for c in np.unique(site):
        train = (np.arange(len(ids)) < len(t)) & (site != c)
        test = ~dev & (site == c)
        p, result[c] = fold(patch, y, train, test, t, limit, expanded)
        for k, v in p.items():
            scores.setdefault(k, np.full(len(ids), np.nan))[test] = v
        print(c, result[c], flush=True)
    for tag, sel in [("old", slice(180, 475)), ("augmented", slice(475, None))]:
        predictions = {k: v[sel] for k, v in scores.items()}
        with np.load(REF / (tag + "_predictions.npz")) as prior:
            np.testing.assert_array_equal(prior["ids"], ids[sel])
            np.testing.assert_array_equal(prior["site"], site[sel])
            np.testing.assert_array_equal(np.load(REF / (tag + "_labels.npy")), y[sel])
            for k, ref in (
                [] if expanded else [("gpa16_patient", "gpa"), ("raw16_patient", "concat")]
            ):
                np.testing.assert_allclose(
                    1 / (1 + np.exp(-predictions[k])), prior[ref], atol=1e-6, rtol=0
                )
            for k in ("concat_mil", "raw_joint_mil"):
                predictions[k] = prior[k]
        assert np.isfinite(list(predictions.values())).all()
        np.savez_compressed(
            folder / (tag + ".npz"), ids=ids[sel], site=site[sel], y=y[sel], **predictions
        )
        result[tag] = report(predictions, site[sel], y[sel])
    (folder / "report.json").write_text(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    with threadpool_limits(1):
        main()
