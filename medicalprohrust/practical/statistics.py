"""Paired patient-block inference, averaging metrics across anchor replicates."""

import numpy as np
from scipy.stats import rankdata

from medicalprohrust.experiments.metrics import weighted_rank_metrics


def _validate(y, panel):
    y, panel = np.asarray(y), np.asarray(panel, dtype=np.float64)
    if y.ndim != 1 or set(np.unique(y)) != {0, 1}:
        raise ValueError("One binary endpoint with both classes is required")
    if panel.ndim != 2 or not len(panel) or panel.shape[1] != len(y):
        raise ValueError("Panel shape must be [anchor_replicates, patients]")
    if not np.isfinite(panel).all() or ((panel < 0) | (panel > 1)).any():
        raise ValueError("Finite probabilities in [0,1] are required")
    return y.astype(int), panel


def paired_distributions(y, panel, counts, repeat_weights=None):
    """Return AUROC/AP bootstrap draws for a fixed set of fitted predictors.

    `counts[B,N]` resamples entire patients. Optional nonnegative
    `repeat_weights[B,R]` resamples paired anchor replicates; each row is
    normalized to one. Omit it for patient-only uncertainty conditional on the
    R observed anchor draws. Use IDENTICAL counts and weights for comparisons.
    No probabilities are averaged before calculating AUROC/AP.
    """
    y, panel = _validate(y, panel)
    counts = np.asarray(counts)
    if counts.ndim != 2 or counts.shape[1] != len(y) or not len(counts):
        raise ValueError("Counts shape must be [bootstrap_draws, patients]")
    if not np.isfinite(counts).all() or (counts < 0).any():
        raise ValueError("Finite nonnegative patient multiplicities required")
    if (counts[:, y == 1].sum(1) == 0).any() or (counts[:, y == 0].sum(1) == 0).any():
        raise ValueError("Each bootstrap draw must retain both endpoint classes")
    if repeat_weights is None:
        weights = np.full((len(counts), len(panel)), 1 / len(panel))
    else:
        weights = np.asarray(repeat_weights, dtype=float)
        if weights.shape != (len(counts), len(panel)):
            raise ValueError("Repeat weights shape must be [bootstrap_draws, replicates]")
        if not np.isfinite(weights).all() or (weights < 0).any() or (weights.sum(1) <= 0).any():
            raise ValueError("Each draw needs finite nonnegative nonempty repeat weights")
        weights = weights / weights.sum(1, keepdims=True)
    auc, ap = np.zeros(len(counts)), np.zeros(len(counts))
    for index, probability in enumerate(panel):
        a, b = weighted_rank_metrics(y, probability, counts)
        auc += weights[:, index] * a
        ap += weights[:, index] * b
    return {"auroc": auc, "auprc": ap}


def _auroc_many(y, probabilities):
    ranks = rankdata(probabilities, method="average", axis=-1)
    n_pos, n_neg = int(y.sum()), int(len(y) - y.sum())
    return (ranks[..., y == 1].sum(-1) - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)


def paired_permutation_p(y, a, b, signs, batch=32):
    """Two-sided shared-patient swap test for one endpoint or a macro of heads.

    One endpoint: y[N], a/b[R,N]. Macro: y[N,T], a/b[R,N,T].
    `signs[B,N]` is a bool swap matrix (or {-1,+1}); all models, repeats and
    endpoints of one patient move together. Deterministic reference R=1 may
    broadcast against a repeated-anchor method. The observed statistic is the
    mean of endpoint AUROCs across repeats, never AUROC of averaged scores.
    """
    y, a, b, signs = map(np.asarray, (y, a, b, signs))
    if y.ndim == 1:
        y, a, b = y[:, None], a[:, :, None], b[:, :, None]
    if y.ndim != 2 or a.ndim != 3 or b.ndim != 3:
        raise ValueError("Expected [patients,tasks] and [replicates,patients,tasks]")
    if a.shape[1:] != y.shape or b.shape[1:] != y.shape:
        raise ValueError("Endpoint/patient dimensions differ")
    repeats = max(len(a), len(b))
    if not repeats or len(a) not in (1, repeats) or len(b) not in (1, repeats):
        raise ValueError("Replicates must match or one side must be deterministic")
    for task in range(y.shape[1]):
        _validate(y[:, task], a[:, :, task])
        _validate(y[:, task], b[:, :, task])
    if signs.ndim != 2 or signs.shape[1] != len(y) or not len(signs):
        raise ValueError("Swaps shape must be [permutations,patients]")
    if signs.dtype == bool or set(np.unique(signs)) <= {0, 1}:
        swaps = signs.astype(bool)
    elif set(np.unique(signs)) <= {-1, 1}:
        swaps = signs > 0
    else:
        raise ValueError("Swaps must be bool, 0/1, or -1/+1")
    if not isinstance(batch, int) or batch < 1:
        raise ValueError("Positive integer batch required")
    a = np.broadcast_to(a, (repeats, *y.shape)).transpose(0, 2, 1)
    b = np.broadcast_to(b, (repeats, *y.shape)).transpose(0, 2, 1)

    def macro(x):
        return np.mean(
            [_auroc_many(y[:, t], x[..., t, :]) for t in range(y.shape[1])], axis=0
        ).mean(-1)

    observed = float(macro(a) - macro(b))
    null = np.empty(len(swaps))
    for start in range(0, len(swaps), batch):
        mask = swaps[start : start + batch, None, None, :]
        null[start : start + batch] = macro(np.where(mask, a, b)) - macro(np.where(mask, b, a))
    p = (1 + np.sum(np.abs(null) >= abs(observed) - 1e-14)) / (len(null) + 1)
    return {"difference": observed, "p_value": float(p), "permutations": len(null), "null": null}
