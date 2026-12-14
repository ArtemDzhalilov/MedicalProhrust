"""Fixed three-arm Local GPA study on PI-CAI."""

import csv
import hashlib
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import sklearn
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from threadpoolctl import threadpool_limits

from medicalprohrust.experiments.alignment import Alignment
from scripts.local_confirmation import LOCK, META, OUT
from scripts.run_picai_pathology import OUT as OLD
from scripts.run_picai_pathology import (
    SEEDS,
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

PLAN = Path("docs/local_extensions_protocol.md")
PRIMARY = ("gcpa", "supervised", "joint_mil")


def supervised(x, y):
    # x: patients, patches, series, dimensions. Geometry computed via Gram matrices.
    n, _, m, d = x.shape
    a = torch.tensor(x, dtype=torch.float64)
    means = a.mean(1)
    flat = a.flatten(0, 1).flatten(1)
    gram = flat.T @ flat
    init = logistic(0.01).fit(means.mean(1).numpy(), y)
    coef = torch.tensor(init.coef_[0], requires_grad=True)
    bias = torch.tensor(init.intercept_[0], requires_grad=True)
    skew = torch.zeros((m - 1, d, d), dtype=a.dtype, requires_grad=True)
    target = torch.tensor(y, dtype=a.dtype)
    opt = torch.optim.LBFGS(
        [skew, coef, bias],
        max_iter=200,
        line_search_fn="strong_wolfe",
        tolerance_grad=1e-8,
        tolerance_change=1e-12,
    )

    def rotation():
        return torch.cat(
            [torch.eye(d, dtype=a.dtype)[None], torch.matrix_exp(skew - skew.transpose(1, 2))]
        )

    def closure():
        opt.zero_grad()
        r = rotation().reshape(m * d, d)
        loss = 1 - (r * (gram @ r)).sum() / (m * gram.trace())
        logits = (means.flatten(1) @ r / m) @ coef + bias
        loss = (
            loss
            + torch.nn.functional.binary_cross_entropy_with_logits(logits, target)
            + coef.square().sum() / (2 * 0.01 * n)
        )
        loss.backward()
        return loss

    start = closure().item()
    opt.step(closure)
    end = closure().item()
    r = rotation().detach().numpy()
    np.testing.assert_allclose(r.transpose(0, 2, 1) @ r, np.tile(np.eye(d), (m, 1, 1)), atol=1e-8)
    assert end <= start + 1e-8
    return r, [start, end]


def fit_fold(patch, y, train, test):
    n = len(patch)
    mask = train.repeat(52)
    z = project(patch.reshape(-1, 3, 384), mask).reshape(n, 52, 3, 16)
    q = aligned(z.reshape(-1, 3, 16), mask, (1, 1, 1)).reshape(z.shape)
    length = np.linalg.norm(q, axis=-1, keepdims=True)
    assert length.min() > 1e-10
    g = q.mean(2)
    raw = z.reshape(n, 52, 48)
    joint = np.concatenate([raw, g], axis=-1)

    def lr(bag):
        f = bag.mean(1)
        return logistic(0.01).fit(f[train], y[train]).predict_proba(f[test])[:, 1]

    result = dict(gpa=lr(g), unit=lr((q / length).mean(2)), concat=lr(raw), joint_lr=lr(joint))
    result["ensemble"] = np.mean([lr(z[:, :, i]) for i in range(3)], 0)
    diag = {}
    for name, target in [
        ("supervised", y[train]),
        ("shuffle", np.random.default_rng(13).permutation(y[train])),
    ]:
        r, diag[name] = supervised(q[train], target)
        result[name] = lr(np.einsum("npmd,mdk->npk", q, r) / 3)
    runs = {}
    for name, bag in [
        ("concat_mil", raw),
        ("joint_mil", joint),
        ("gpa_mil", g),
        ("raw_joint_mil", np.concatenate([raw, z.mean(2)], axis=-1)),
    ]:
        runs[name] = mil(bag, y, train, test)[0]
    unit, rescale = [], []
    for seed in SEEDS:
        model = Alignment("GCPA", seed=seed)
        model.diagnostics = {}
        model._fit_corrector(q[train].reshape(-1, 3, 16), rows_per_patient=52)
        diag[str(seed)] = model.diagnostics
        with torch.no_grad():
            h = (
                model.corrector_(torch.tensor(q.reshape(-1, 16), dtype=torch.float32))
                .numpy()
                .reshape(q.shape)
                .astype(float)
            )
        np.testing.assert_allclose(np.linalg.norm(h, axis=-1), 1, atol=1e-6)
        unit.append(lr(h.mean(2)))
        rescale.append(lr((h * length).mean(2)))
    runs.update(gcpa=np.stack(unit), gcpa_rescale=np.stack(rescale))
    for k, v in runs.items():
        result[k] = v.mean(0, dtype=float)
    return result, runs, diag


def score(y, site, preds):
    folds = {}
    aucs = {}
    for i, c in enumerate(np.unique(site)):
        sel = site == c
        t = y[sel]
        assert set(t) == {0, 1}
        counts = np.vstack([np.ones(len(t)), bootstrap_counts(t, site[sel], 5000, 198427 + i)])
        folds[c] = {}
        for k, v in preds.items():
            p = v[sel]
            a, b = weighted_rank_metrics(t, p, counts)
            np.testing.assert_allclose(
                [a[0], b[0]], [roc_auc_score(t, p), average_precision_score(t, p)]
            )
            folds[c][k] = (a, b)
    summary = {}
    for k in preds:
        a, b = np.mean([f[k] for f in folds.values()], axis=0)
        aucs[k] = a
        summary[k] = dict(auc=ci(a), ap=ci(b), centers=[float(f[k][0][0]) for f in folds.values()])
    diffs = {}
    for k, ref in [(k, r) for k in preds for r in ("concat_mil", "gpa") if k != r] + [
        ("gcpa", "unit"),
        ("supervised", "shuffle"),
        ("joint_mil", "raw_joint_mil"),
        ("joint_lr", "concat"),
    ]:
        v = aucs[k] - aucs[ref]
        diffs[k + "-" + ref] = ci(v)
        if k in PRIMARY and ref == "concat_mil":
            bounds = np.quantile(v[1:], [0.025 / 3, 1 - 0.025 / 3])
            summary[k]["adjusted"] = bounds.tolist()
            summary[k]["pass"] = bool(
                v[0] >= 0.02 and bounds[0] > 0 and summary[k]["ap"][0] >= summary[ref]["ap"][0]
            )
    return dict(
        summary=summary,
        deltas=diffs,
        counts={c: [int(sum(site == c)), int(y[site == c].sum())] for c in folds},
    )


def main(tag):
    extra = tag != "old"
    start = time.monotonic()
    torch.set_num_threads(1)
    rows, _, y, site = base()
    ids = np.array([r["patient"] for r in rows])
    dev = np.array([r["split"] == "train" for r in rows])
    patch, _, _, hashes = load_inputs(rows)
    assert json.loads((OLD / "inputs.json").read_text()) == dict(zip(ids, hashes, strict=True))
    cohort = OUT / "augmented_lock.json" if tag == "augmented" else LOCK
    log = {}
    if extra:
        lock = json.loads(cohort.read_text())
        data, dist = [], []
        for k in lock:
            with np.load(OUT / "extra" / (k + ".npz")) as f:
                data.append(f["features"])
                dist.append(np.stack([f["ta"], f["dist"]]))
                hashes.append([digest(OUT / "extra" / (k + ".npz")), *f["hashes"].tolist()])
        for col in (-1, -2):
            assert len(set(r[col] for r in hashes)) == len(hashes)
        assert len({hashlib.sha256(v.tobytes()).digest() for v in [*patch, *data]}) == len(hashes)
        log["geometry"] = np.quantile(dist, [0.5, 0.95, 1], axis=(0, 2)).T.tolist()
        log["input_hashes"] = hashes[475:]
        patch = np.concatenate([patch[dev], np.stack(data)])
        ids = np.r_[ids[dev], [k.split("_")[0] for k in lock]]
        site = np.r_[site[dev], list(lock.values())]
        y = np.r_[y[dev], np.full(len(lock), -1)]
        dev = y != -1
    assert len(set(ids)) == len(ids) and dev.sum() == 180
    preds = {}
    with threadpool_limits(1):
        for c in np.unique(site):
            train = dev & (site != c)
            test = ~dev & (site == c)
            p, runs, log[c] = fit_fold(patch, y, train, test)
            if not extra:
                with np.load(OLD / (c + ".npz")) as ref:
                    np.testing.assert_array_equal(ref["ids"], ids[test])
                    for k, old in [
                        ("concat_mil", "concat_mil"),
                        ("gpa", "local_flat_111"),
                        ("ensemble", "local_ensemble"),
                        ("concat", "local_concat"),
                    ]:
                        np.testing.assert_allclose(p[k], ref[old], atol=1e-6, rtol=0)
            for k, v in p.items():
                preds.setdefault(k, np.full(sum(~dev), np.nan))[site[~dev] == c] = v
            np.savez_compressed(
                OUT / f"{tag}_{c}.npz",
                ids=ids[test],
                source=ids[train],
                **p,
                **{"seed_" + k: v for k, v in runs.items()},
            )
            print(tag, c, flush=True)
    assert all(np.isfinite(p).all() and p.min() >= 0 and p.max() <= 1 for p in preds.values())
    frozen = OUT / f"{tag}_predictions.npz"
    np.savez_compressed(frozen, ids=ids[~dev], site=site[~dev], **preds)
    files = [
        frozen,
        PLAN,
        cohort,
        Path(__file__),
        Path("scripts/local_confirmation.py"),
        Path("scripts/run_picai_pathology.py"),
        Path("medicalprohrust/experiments/alignment.py"),
        OLD / "inputs.json",
        *Path("data/models/provicnet").glob("*.pth"),
    ]
    log["hashes"] = {str(p): digest(p) for p in files}
    if extra:
        with (META / "marksheet.csv").open() as f:
            meta = {r["patient_id"] + "_" + r["study_id"]: r for r in csv.DictReader(f)}
        assert all(meta[k]["center"] == lock[k] for k in lock)
        y[~dev] = [int(int(meta[k]["case_ISUP"]) >= 2) for k in lock]
    np.save(OUT / f"{tag}_labels.npy", y[~dev])
    if tag == "new" and len(np.unique(y[~dev])) < 2:
        print("Single class, AUROC undefined")
        return
    if tag == "augmented":
        with np.load(OUT / "new_predictions.npz") as prev:
            n = len(prev["ids"])
            np.testing.assert_array_equal(prev["ids"], ids[~dev][:n])
            for k, v in preds.items():
                np.testing.assert_allclose(prev[k], v[:n], atol=1e-6, rtol=0)
            log["verified_previous"] = n
    result = score(y[~dev], site[~dev], preds)
    result.update(
        log=log,
        seconds=time.monotonic() - start,
        versions=[
            platform.python_version(),
            torch.__version__,
            sklearn.__version__,
            np.__version__,
        ],
    )
    (OUT / f"{tag}.json").write_text(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    assert sys.argv[1] in ("new", "old", "augmented")
    main(sys.argv[1])
