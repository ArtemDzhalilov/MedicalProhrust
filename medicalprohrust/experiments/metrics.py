"""Patient-level metrics, locked thresholds and paired block uncertainty."""

import numpy as np
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score

SUBSETS = ((0,), (1,), (2,), (0, 1), (0, 2), (1, 2), (0, 1, 2))
SUBSET_NAMES = ("t2w", "hbv", "adc", "t2w+hbv", "t2w+adc", "hbv+adc", "t2w+hbv+adc")


def validate_probabilities(y, p):
    y, p = np.asarray(y), np.asarray(p)
    if y.ndim != 1 or set(np.unique(y)) != {0, 1}:
        raise ValueError("Expected one binary label per patient, including both classes")
    if p.shape[0] != len(y) or not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError("Invalid patient probabilities")
    return y.astype(int), p


def mean_missing_auc(y, p):
    y, p = validate_probabilities(y, p)
    if p.shape != (len(y), 7):
        raise ValueError("Expected [patients,7] probabilities")
    return float(np.mean([roc_auc_score(y, p[:, j]) for j in range(6)]))


def locked_threshold(y, p, sensitivity=0.9):
    y, p = validate_probabilities(y, p)
    positives = np.sort(p[y == 1].reshape(-1))
    keep = int(np.ceil(sensitivity * len(positives)))
    return float(positives[len(positives) - keep])


def binary_metrics(y, p, threshold=0.5):
    y, p = validate_probabilities(y, p)
    if p.ndim != 1:
        raise ValueError("Expected scalar patient probabilities")
    predicted = p >= threshold
    return {
        "auroc": float(roc_auc_score(y, p)),
        "auprc": float(average_precision_score(y, p)),
        "brier": float(brier_score_loss(y, p)),
        "log_loss": float(log_loss(y, np.clip(p, 1e-7, 1 - 1e-7), labels=[0, 1])),
        "sensitivity": float(predicted[y == 1].mean()),
        "specificity": float((~predicted[y == 0]).mean()),
        "threshold": float(threshold),
    }


def subset_metrics(y, p, threshold=0.5):
    y, p = validate_probabilities(y, p)
    if p.shape != (len(y), 7):
        raise ValueError("Expected [patients,7] probabilities")
    return [
        {"available_set": name, **binary_metrics(y, p[:, j], threshold)}
        for j, name in enumerate(SUBSET_NAMES)
    ]


def bootstrap_counts(y, centers, repeats=5000, seed=20261031):
    """Each row resamples whole patients inside fixed label/center strata."""
    y, centers = np.asarray(y), np.asarray(centers)
    if centers.shape != y.shape:
        raise ValueError("One center per patient required")
    rng = np.random.default_rng(seed)
    counts = np.zeros((repeats, len(y)), dtype=np.int16)
    for center in np.unique(centers):
        for label in np.unique(y):
            indices = np.flatnonzero((centers == center) & (y == label))
            if len(indices):
                counts[:, indices] = rng.multinomial(
                    len(indices), np.ones(len(indices)) / len(indices), size=repeats
                )
    return counts


def weighted_rank_metrics(y, score, counts):
    """Tie-aware AUROC/AP for many bootstrap multiplicity rows, no refitting."""
    y, score, counts = np.asarray(y), np.asarray(score), np.asarray(counts)
    order = np.argsort(score, kind="stable")
    starts = np.r_[0, np.flatnonzero(np.diff(score[order])) + 1]
    ordered = counts[:, order].astype(np.float64)
    pos = np.add.reduceat(ordered * y[order], starts, axis=1)
    neg = np.add.reduceat(ordered * (1 - y[order]), starts, axis=1)
    n_pos, n_neg = pos.sum(1), neg.sum(1)
    auc = (pos * (np.cumsum(neg, axis=1) - 0.5 * neg)).sum(1) / (n_pos * n_neg)
    pos, neg = pos[:, ::-1], neg[:, ::-1]
    cum_pos, cum_neg = np.cumsum(pos, axis=1), np.cumsum(neg, axis=1)
    precision = np.divide(
        cum_pos, cum_pos + cum_neg, out=np.zeros_like(cum_pos), where=(cum_pos + cum_neg) > 0
    )
    ap = (pos * precision).sum(1) / n_pos
    return auc, ap


def bootstrap_predictions(y, predictions, counts):
    """Returns distributions, averaging METRICS over seeds (never predictions)."""
    p = np.asarray(predictions)
    if p.ndim == 2:
        p = p[None]
    if p.ndim != 3 or p.shape[1:] != (len(y), 7):
        raise ValueError("Expected [seeds,patients,7]")
    auc = np.zeros((len(counts), 7))
    ap = np.zeros_like(auc)
    for seed_p in p:
        for j in range(7):
            a, b = weighted_rank_metrics(y, seed_p[:, j], counts)
            auc[:, j] += a / len(p)
            ap[:, j] += b / len(p)
    return {
        "mean_missing_auroc": auc[:, :6].mean(1),
        "full_auroc": auc[:, 6],
        "macro7_auroc": auc.mean(1),
        "subset_auroc": auc,
        "subset_auprc": ap,
    }


def confidence_interval(samples):
    return [float(v) for v in np.quantile(samples, [0.025, 0.975])]


def _auc_many(y, p):
    # p [...,patients], all patients retained; rankdata handles exact score ties.
    ranks = rankdata(p, method="average", axis=-1)
    n_pos, n_neg = int(np.sum(y)), int(len(y) - np.sum(y))
    return (ranks[..., np.asarray(y) == 1].sum(-1) - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)


def paired_permutation(y, a, b, repeats=5000, seed=20261031, batch=32):
    """Swap entire patient prediction blocks across all seed/subset axes."""
    y, a, b = np.asarray(y), np.asarray(a), np.asarray(b)
    if a.ndim == 2:
        a = a[None]
    if b.ndim == 2:
        b = b[None]
    n_seeds = max(len(a), len(b))
    if len(a) not in (1, n_seeds) or len(b) not in (1, n_seeds):
        raise ValueError("Seeds must match, or one deterministic fit must be supplied")
    a = np.broadcast_to(a, (n_seeds, len(y), 7))[:, :, :6].transpose(0, 2, 1)
    b = np.broadcast_to(b, (n_seeds, len(y), 7))[:, :, :6].transpose(0, 2, 1)
    observed = float(_auc_many(y, a).mean() - _auc_many(y, b).mean())
    rng = np.random.default_rng(seed)
    null = []
    for start in range(0, repeats, batch):
        mask = rng.random((min(batch, repeats - start), 1, 1, len(y))) < 0.5
        left, right = np.where(mask, a, b), np.where(mask, b, a)
        null.extend((_auc_many(y, left).mean((1, 2)) - _auc_many(y, right).mean((1, 2))).tolist())
    p = (1 + np.sum(np.abs(null) >= abs(observed) - 1e-14)) / (repeats + 1)
    return {"difference": observed, "p_value": float(p), "permutations": repeats}


def holm_adjust(p_values):
    p_values = np.asarray(p_values, float)
    order = np.argsort(p_values)
    adjusted = np.maximum.accumulate((len(p_values) - np.arange(len(p_values))) * p_values[order])
    result = np.empty_like(p_values)
    result[order] = np.minimum(adjusted, 1)
    return result.tolist()
