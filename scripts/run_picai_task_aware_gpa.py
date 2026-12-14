"""Fit diagnosis-aware orthogonal maps on source centers and evaluate PI-CAI."""

import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from medicalprohrust.experiments.alignment import Alignment
from medicalprohrust.experiments.metrics import bootstrap_counts, weighted_rank_metrics
from scripts.article_analysis import ci, logistic
from scripts.picai_lesion_gpa_extract import OUT as LOCAL
from scripts.picai_lesion_gpa_extract import paths
from scripts.run_picai_level_replication import panel

OUT = Path("outputs/picai_task_aware_gpa")
PROTOCOL = Path("docs/picai_task_aware_gpa_protocol.md")
WEIGHTS = (0.01, 0.1, 1, 10)
C = 0.01


def prepare(patches):
    pre = Alignment("RAW", pca_dim=16).fit(patches.reshape(-1, 2, 384))
    t, a = pre._preprocess(patches.reshape(-1, 2, 384)).transpose(1, 0, 2)
    cross = a.T @ t
    u, _, vt = np.linalg.svd(cross, full_matrices=False)
    scale = np.square(t).sum() + np.square(a).sum()
    return pre, u @ vt, cross / scale


def coordinates(pre, means):
    return pre._preprocess(means).transpose(1, 0, 2)


def fit_rotation(t, a, y, start, cross, weight):
    t, a, y, start, cross = (torch.tensor(v, dtype=torch.float64) for v in (t, a, y, start, cross))
    init = logistic(C).fit((t + a @ start).numpy() / 2, y.numpy())
    skew = torch.zeros_like(start, requires_grad=True)
    coef = torch.tensor(init.coef_[0], requires_grad=True)
    bias = torch.tensor(init.intercept_[0], requires_grad=True)
    params = [skew, coef, bias]
    opt = torch.optim.LBFGS(
        params,
        max_iter=200,
        line_search_fn="strong_wolfe",
        tolerance_grad=1e-8,
        tolerance_change=1e-12,
    )

    def loss_and_rotation():
        rotation = start @ torch.matrix_exp(skew - skew.T)
        logits = ((t + a @ rotation) / 2) @ coef + bias
        diagnosis = torch.nn.functional.binary_cross_entropy_with_logits(logits, y)
        geometry = 1 - 2 * (cross * rotation).sum()
        penalty = coef.square().sum() / (2 * C * len(y))
        return geometry + weight * (diagnosis + penalty), rotation

    def closure():
        opt.zero_grad()
        loss, _ = loss_and_rotation()
        loss.backward()
        return loss

    initial = float(closure().detach())
    opt.step(closure)
    final = float(closure().detach())
    r = loss_and_rotation()[1].detach().numpy()
    grad = np.linalg.norm(np.concatenate([p.grad.detach().numpy().ravel() for p in params]))
    error = np.linalg.norm(r.T @ r - np.eye(r.shape[0]))
    assert np.isfinite([final, grad, error]).all() and error < 1e-6 and final <= initial + 1e-10
    return r, dict(
        initial_loss=initial,
        final_loss=final,
        gradient_norm=float(grad),
        orthogonality_error=float(error),
        iterations=opt.state[skew]["n_iter"],
    )


def representation(t, a, r, residual=False):
    a = a @ r
    shared = (t + a) / 2
    return np.concatenate([shared, (t - a) / 4], axis=1) if residual else shared


def probability(train, y, test):
    return logistic(C).fit(train, y).predict_proba(test)[:, 1]


def select_weight(patches, means, y, sites):
    scores = {w: {} for w in WEIGHTS}
    for site in np.unique(sites):
        train = sites != site
        pre, start, cross = prepare(patches[train])
        t, a = coordinates(pre, means)
        for weight in WEIGHTS:
            rotation, _ = fit_rotation(t[train], a[train], y[train], start, cross, weight)
            u = representation(t, a, rotation)
            scores[weight][site] = roc_auc_score(
                y[~train], probability(u[train], y[train], u[~train])
            )
    return max(WEIGHTS, key=lambda w: np.mean(list(scores[w].values()))), scores


def retrieval(t, a):
    t = t / np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-12)
    a = a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-12)
    order = np.argsort(-(t @ a.T), axis=1, kind="stable")
    return np.argmax(order == np.arange(len(t))[:, None], axis=1) + 1


def fit_center(patches, y, sites, rng):
    means = patches.mean(1, dtype=float)
    weight, validation = select_weight(patches, means, y, sites)
    pre, start, cross = prepare(patches)
    t, a = coordinates(pre, means)
    fitted, diagnostic = fit_rotation(t, a, y, start, cross, weight)
    shuffled = []
    null_diagnostics = []
    for _ in range(30):
        labels = y.copy()
        for site in np.unique(sites):
            group = sites == site
            labels[group] = rng.permutation(y[group])
        r, info = fit_rotation(t, a, labels, start, cross, weight)
        shuffled.append(r)
        null_diagnostics.append(info)
    info = dict(
        weight=weight,
        validation=validation,
        optimization=diagnostic,
        shuffled_optimization=null_diagnostics,
        source_n=len(y),
    )
    return pre, start, fitted, np.stack(shuffled), info


def evaluate_block(block, cases, labels, sites, means, native, models, reference, seed):
    stats, stored, details = {}, {}, {}
    for index, site in enumerate(sorted(models)):
        mask = sites == site
        pre, start, fitted, shuffled, _, train_means, train_y = models[site]
        t, a = coordinates(pre, means[mask])
        tr_t, tr_a = coordinates(pre, train_means)
        scores = {"decoder": native[mask]}
        for name, r in (("gpa", start), ("task", fitted), ("shuffled", shuffled)):
            rotations = r if name == "shuffled" else [r]
            scores[name] = np.stack(
                [
                    probability(
                        representation(tr_t, tr_a, rotation),
                        train_y,
                        representation(t, a, rotation),
                    )
                    for rotation in rotations
                ]
            )
            if name != "shuffled":
                scores[name + "_residual"] = probability(
                    representation(tr_t, tr_a, r, True), train_y, representation(t, a, r, True)
                )
                scores[name] = scores[name][0]
                scores["blend_" + name] = 0.75 * scores["decoder"] + 0.25 * scores[name]
                stored[site + "_" + name + "_rank"] = retrieval(t, a @ r)
        scores["concat"] = probability(
            np.concatenate([tr_t, tr_a], 1), train_y, np.concatenate([t, a], 1)
        )
        scores["ensemble"] = (probability(tr_t, train_y, t) + probability(tr_a, train_y, a)) / 2
        y = labels[mask]
        np.testing.assert_array_equal(cases[mask], reference[site + "_test"])
        assert (
            abs(roc_auc_score(y, scores["gpa"]) - roc_auc_score(y, reference[site + "_gpa"]))
            < 0.001
        )
        counts = np.vstack(
            [np.ones(len(y), dtype=int), bootstrap_counts(y, sites[mask], 5000, seed + index * 100)]
        )
        metrics = {}
        for name, p in scores.items():
            auc, ap = np.mean(
                [weighted_rank_metrics(y, row, counts) for row in np.atleast_2d(p)], axis=0
            )
            metrics[name] = {"auroc": auc, "ap": ap}
            stored[site + "_" + name] = p
        for name in ("gpa", "task"):
            rank = stored[site + "_" + name + "_rank"]
            for k in (1, 5):
                metrics[name][f"top{k}"] = counts @ (rank <= k).astype(float) / len(y)
        stats[site] = metrics
        details[site] = dict(
            n=len(y),
            positive=int(y.sum()),
            estimates={
                name: {k: float(v[0]) for k, v in values.items()}
                for name, values in metrics.items()
            },
        )
        stored[site + "_ids"], stored[site + "_y"] = cases[mask], y
    macro = {
        name: {k: np.mean([s[name][k] for s in stats.values()], axis=0) for k in vals}
        for name, vals in metrics.items()
    }
    comparisons = [("task", m) for m in ("gpa", "concat", "ensemble", "decoder", "shuffled")]
    comparisons += [("task_residual", m) for m in ("gpa_residual", "concat", "task")]
    comparisons += [("blend_task", m) for m in ("blend_gpa", "decoder")]
    delta = {
        f"{a}_minus_{b}": {k: ci(v - macro[b][k]) for k, v in macro[a].items() if k in macro[b]}
        for a, b in comparisons
    }
    np.savez_compressed(OUT / f"{block}.npz", **stored)
    return dict(
        n=len(labels),
        positive=int(labels.sum()),
        centers=details,
        delta=delta,
        macro={name: {k: ci(v) for k, v in vals.items()} for name, vals in macro.items()},
    )


def load_panel(extra, cache):
    rows, _, labels, sites, _, _ = panel(extra)
    keys = [r["case"] for r in rows]
    patients = np.array([r["patient"] for r in rows])
    assert len(set(patients)) == len(rows)
    for case in keys:
        if case in cache:
            continue
        path = LOCAL / "pairs" / f"{case}.npz"
        with np.load(path) as f:
            features = f["features"]
            score = np.sort(f["scores"], axis=1)[:, -2:].mean()
        cache[case] = (features, float(score), hashlib.sha256(path.read_bytes()).hexdigest())
    return keys, patients, labels, sites


def audit_images(keys, groups):
    seen = [{}, {}]
    result = {}
    for case, group in zip(keys, groups, strict=True):
        hashes = []
        for modality, path in enumerate(paths(case)):
            with path.open("rb") as f:
                digest = hashlib.file_digest(f, "sha256").hexdigest()
            previous = seen[modality].setdefault(digest, group)
            assert previous == group, f"Identical image across groups: {case}"
            hashes.append(digest)
        result[case] = hashes
    return result


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    cache = {}
    base, extra = (load_panel(e, cache) for e in (False, True))
    assert base[0][:180] == extra[0][:180]
    np.testing.assert_array_equal(base[1][:180], extra[1][:180])
    np.testing.assert_array_equal(base[2][:180], extra[2][:180])
    np.testing.assert_array_equal(base[3][:180], extra[3][:180])
    assert not set(base[1][180:]) & set(extra[1][180:])
    hashes = audit_images(base[0] + extra[0][180:], [0] * 180 + [1] * 295 + [2] * 235)
    (OUT / "inputs.json").write_text(
        json.dumps({k: dict(pairs=v[2], images=hashes[k]) for k, v in cache.items()}, indent=2)
    )
    dev = np.stack([cache[k][0] for k in base[0][:180]])
    y, sites = base[2][:180], base[3][:180]
    rng = np.random.default_rng(140426)
    models, parameters, training = {}, {}, {}
    for site in np.unique(sites):
        source = sites != site
        p, r0, r, null, info = fit_center(dev[source], y[source], sites[source], rng)
        means = dev[source].mean(1, dtype=float)
        models[site] = p, r0, r, null, info, means, y[source]
        training[site] = info
        print(site, info["weight"], info["optimization"], flush=True)
        for key, value in dict(
            start=r0, task=r, shuffled=null, pca=np.stack(p.pca_), source_ids=base[1][:180][source]
        ).items():
            parameters[site + "_" + key] = value
        for key, value in vars(p.standardizer_).items():
            if isinstance(value, np.ndarray):
                parameters[site + "_standardizer_" + key] = value
    np.savez_compressed(OUT / "parameters.npz", **parameters)
    (OUT / "training.json").write_text(json.dumps(training, indent=2, allow_nan=False))
    result = dict(
        protocol_sha256=hashlib.sha256(PROTOCOL.read_bytes()).hexdigest(), training=training
    )
    for block, data, seed in (("base", base, 140427), ("extra", extra, 140428)):
        keys, patients, labels, sites = data
        keys = keys[180:]
        means = np.stack([cache[k][0].mean(0, dtype=float) for k in keys])
        native = np.array([cache[k][1] for k in keys])
        with np.load(LOCAL / f"{block}.npz") as reference:
            result[block] = evaluate_block(
                block,
                patients[180:],
                labels[180:],
                sites[180:],
                means,
                native,
                models,
                reference,
                seed,
            )
        print(block, result[block]["delta"]["task_minus_gpa"], flush=True)
    (OUT / "report.json").write_text(json.dumps(result, indent=2, allow_nan=False) + chr(10))


if __name__ == "__main__":
    torch.set_num_threads(1)
    with threadpool_limits(2):
        main()
