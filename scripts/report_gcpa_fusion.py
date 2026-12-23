"""Paired, fold- and class-stratified patient bootstrap of fixed OOF predictions."""

import argparse
import csv
import json

import numpy as np

from medicalprohrust.experiments.data import sha256
from medicalprohrust.experiments.metrics import SUBSET_NAMES
from scripts.run_gcpa_fusion import ROOT, VARIANTS, partitions


def bootstrap_weights(y, draws, rng):
    w = np.ones((draws + 1, len(y)), dtype=np.int16)
    for label in [0, 1]:
        idx = np.flatnonzero(y == label)
        w[1:, idx] = rng.multinomial(len(idx), np.full(len(idx), 1 / len(idx)), size=draws)
    return w


def metrics(y, p, w):
    # Score ties are a single threshold for AP and half credit for AUROC.
    order = np.argsort(-p)
    starts = np.r_[0, np.flatnonzero(np.diff(p[order])) + 1]
    pos = np.add.reduceat((w * y)[:, order], starts, axis=1)
    neg = np.add.reduceat((w * (1 - y))[:, order], starts, axis=1)
    tp = pos.cumsum(1)
    fp = neg.cumsum(1)
    auc = ((tp - 0.5 * pos) * neg).sum(1) / (tp[:, -1] * fp[:, -1])
    ap = (pos * tp / np.maximum(tp + fp, 1)).sum(1) / tp[:, -1]
    return np.stack((auc, ap), 1)


def holm(p):
    order = np.argsort(p)
    out = np.empty(len(p))
    out[order] = np.minimum(
        1, np.maximum.accumulate(np.asarray(p)[order] * np.arange(len(p), 0, -1))
    )
    return out


def ci(z):
    return [z[0], *np.quantile(z[1:], [0.025, 0.975])]


def write(path, header, rows):
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)


def curves(path, variants):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(len(variants), 2, figsize=(10, len(variants) * 2.1), squeeze=False)
    for row, name in zip(axes, variants):
        for file in path.glob(f"[0-4]/{name}_*.json"):
            run = json.loads(file.read_text())
            h = np.array(run["history"])
            for ax, j in zip(row, [0, 3]):
                ax.plot(np.arange(1, len(h) + 1), h[:, j], alpha=0.35, color="#146874")
                ax.scatter(run["epoch"], h[run["epoch"] - 1, j], s=9, color="#ba4b27")
        row[0].set_ylabel(name)
    axes[0, 0].set_title("Train BCE")
    axes[0, 1].set_title("Inner Mean-Missing AUROC")
    for ax in axes[-1]:
        ax.set_xlabel("Epoch")
    fig.tight_layout()
    fig.savefig(path / "curves.png", dpi=150)
    plt.close(fig)


def report(path):
    run = json.loads((path / "run.json").read_text())
    if run["pilot"]:
        raise ValueError("Pilot is not OOF evaluation")
    for f, h in json.loads((path / "sha256.json").read_text()).items():
        if sha256(path / f) != h:
            raise ValueError(f)
    cfg = run["config"]
    data = np.load(path / "cohort.npz")
    y, center = data["y"], data["center"]
    rng = np.random.default_rng(cfg["stats_seed"])
    result = {}
    foldrows = []
    errors = []
    seeds = []
    for k, split in enumerate(partitions(y, center, cfg)):
        folder = path / str(k)
        actual = np.load(folder / "split.npz")
        for key, i in zip(("fit", "val", "evaluation"), split):
            np.testing.assert_array_equal(actual[key], i)
        idx = split[2]
        labels = y[idx]
        w = bootstrap_weights(labels, cfg["bootstrap"], rng)
        pred = np.load(folder / "predictions.npz")
        if k and set(result) != set(pred.files):
            raise ValueError("Missing model")
        for name, p in pred.items():
            if p.shape != (len(idx), 7) or not np.isfinite(p).all() or p.min() < 0 or p.max() > 1:
                raise ValueError(name)
            z = np.stack([metrics(labels, q, w) for q in p.T], 1)
            z = np.concatenate((z[:, :6].mean(1, keepdims=True), z), axis=1)
            result[name] = result.get(name, 0) + z / cfg["outer"]
            foldrows.append([name, k, *z[0, 0]])
            for file in sorted(folder.glob(name + "_*.npy")):
                prob = np.load(file)
                seeds.append(
                    [
                        name,
                        k,
                        int(file.stem.split("_")[-1]),
                        np.mean([metrics(labels, q, w[:1])[0, 0] for q in prob.T[:6]]),
                    ]
                )
            for site in np.unique(center):
                sel = center[idx] == site
                for j, subset in enumerate(SUBSET_NAMES):
                    yy = labels[sel]
                    pp = p[sel, j]
                    errors.append(
                        [
                            name,
                            k,
                            site,
                            subset,
                            len(yy),
                            sum(yy),
                            sum((pp < 0.5) & (yy == 1)),
                            sum((pp >= 0.5) & (yy == 0)),
                            np.square(pp - yy).sum(),
                            metrics(yy, pp, np.ones((1, len(yy)), int))[0, 0],
                        ]
                    )
        print("Bootstrap fold", k, flush=True)
    write(path / "folds.csv", ["model", "fold", "auc", "ap"], foldrows)
    write(path / "seeds.csv", ["model", "fold", "seed", "auc"], seeds)
    write(
        path / "errors.csv",
        ["model", "fold", "center", "subset", "n", "pos", "fn", "fp", "squared_error_sum", "auc"],
        errors,
    )
    table = []
    for name, z in result.items():
        for j, s in enumerate(("Mean-Missing", *SUBSET_NAMES)):
            table.append([name, s, *ci(z[:, j, 0]), *ci(z[:, j, 1])])
    write(
        path / "metrics.csv",
        ["model", "subset", "auc", "low", "high", "ap", "ap_low", "ap_high"],
        table,
    )
    pairs = [(name, "Weighted") for name in result if name != "Weighted"]
    pairs += list(zip(VARIANTS[1:4], VARIANTS[:3]))
    pairs += [("E2", name) for name in VARIANTS[4:7]]
    pairs.append(("E5", "E4"))
    comparisons = []
    for first, second in pairs:
        d = result[first][:, 0, 0] - result[second][:, 0, 0]
        p = (1 + np.sum(abs(d[1:] - d[0]) >= abs(d[0]))) / len(d)
        comparisons.append([first, second, *ci(d), p])
    for row, p in zip(comparisons, holm([r[-1] for r in comparisons])):
        row.append(p)
    write(
        path / "paired.csv",
        ["model", "reference", "delta", "low", "high", "p", "holm"],
        comparisons,
    )
    curves(path, VARIANTS)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run")
    report(ROOT / parser.parse_args().run)
