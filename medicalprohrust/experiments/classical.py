"""Patient-weighted linear heads and honest out-of-fold ensembles."""

import time

import numpy as np
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

from .metrics import SUBSETS, mean_missing_auc

C_GRID = (0.001, 0.01, 0.1, 1.0, 10.0)
MASKS = np.array([[int(m in s) for m in range(3)] for s in SUBSETS], dtype=bool)


def scale_fit(x):
    return x.mean(0), np.maximum(x.std(0), 1e-6)


def scale_transform(x, scaler):
    return (np.asarray(x, dtype=np.float64) - scaler[0]) / scaler[1]


def view_features(x, kind="shared"):
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 3 or x.shape[1] != 3 or not np.isfinite(x).all():
        raise ValueError("Expected finite [patients,3,dimension]")
    masked = np.where(MASKS[None, :, :, None], x[:, None], 0.0)
    if kind == "shared":
        return masked.sum(2) / MASKS.sum(1)[None, :, None]
    if kind == "concat":
        masks = np.broadcast_to(MASKS, (len(x), 7, 3))
        return np.concatenate((masked.reshape(len(x), 7, -1), masks), axis=2)
    raise ValueError("Expected shared or concat head")


def logistic(c=1.0):
    return LogisticRegression(C=c, max_iter=2000, tol=1e-6, solver="lbfgs")


class LinearViews:
    """All subset rows of a patient carry total sample weight one."""

    def __init__(self, kind="shared", c=1.0):
        self.kind, self.c = kind, c

    def fit(self, x, y, observed_masks=None):
        x = view_features(x, self.kind)
        if observed_masks is None:
            weights = np.full(x.shape[:2], 1 / 7.0)
        else:
            observed = np.asarray(observed_masks, dtype=bool)
            if observed.shape != (len(x), 3) or not observed.any(1).all():
                raise ValueError("Nonempty observed sequences required for each patient")
            feasible = (~MASKS[None] | observed[:, None]).all(2)
            weights = feasible / feasible.sum(1, keepdims=True)
        self.model = logistic(self.c).fit(
            x.reshape(-1, x.shape[-1]), np.repeat(y, 7), sample_weight=weights.ravel()
        )
        return self

    def predict(self, x):
        views = view_features(x, self.kind)
        return self.model.predict_proba(views.reshape(-1, views.shape[-1]))[:, 1].reshape(len(x), 7)


def select_linear(
    x_train, y_train, x_val, y_val, kind="shared", c_grid=C_GRID, observed_masks=None
):
    started = time.monotonic()
    trials, best, best_score = [], None, -np.inf
    for c in c_grid:
        model = LinearViews(kind, c).fit(x_train, y_train, observed_masks)
        pred = model.predict(x_val)
        score = mean_missing_auc(y_val, pred)
        trials.append({"C": c, "validation_mean_missing_auroc": score})
        if score > best_score + 1e-12:
            best, best_score, best_pred = model, score, pred
    return {
        "model": best,
        "val_pred": best_pred,
        "trials": trials,
        "training_seconds": time.monotonic() - started,
        "selected_C": best.c,
    }


class UnimodalProbes:
    def fit(self, x_train, y_train, x_val, y_val):
        from sklearn.metrics import roc_auc_score

        self.scaler = scale_fit(x_train)
        a, b = scale_transform(x_train, self.scaler), scale_transform(x_val, self.scaler)
        self.models, self.c_values, self.trials = [], [], []
        for m in range(3):
            scored = []
            for c in C_GRID:
                model = logistic(c).fit(a[:, m], y_train)
                score = float(roc_auc_score(y_val, model.predict_proba(b[:, m])[:, 1]))
                scored.append((score, c, model))
                self.trials.append({"sequence": m, "C": c, "validation_auroc": score})
            best = max(scored, key=lambda v: (v[0], -v[1]))
            self.models.append(best[2])
            self.c_values.append(best[1])
        return self

    def fit_fixed(self, x, y, c_values):
        self.scaler, self.c_values = scale_fit(x), list(c_values)
        z = scale_transform(x, self.scaler)
        self.models = [logistic(c).fit(z[:, m], y) for m, c in enumerate(c_values)]
        return self

    def logits(self, x):
        z = scale_transform(x, self.scaler)
        return np.stack(
            [model.decision_function(z[:, m]) for m, model in enumerate(self.models)], axis=1
        )

    def probabilities(self, x):
        return expit(self.logits(x))


def probability_ensemble(probabilities, weights=None):
    probabilities = np.asarray(probabilities)
    weights = np.ones(3) if weights is None else np.asarray(weights, dtype=float)
    if weights.shape != (3,) or (weights < 0).any() or weights.sum() <= 0:
        raise ValueError("Expected three nonnegative weights, at least one positive")
    output = []
    for subset in SUBSETS:
        w = weights[list(subset)]
        # Uninformative zero-weight subset falls back to equal averaging;
        # this rule is fixed before validation/test, not inferred from outcomes.
        if w.sum() == 0:
            w = np.ones(len(subset))
        output.append((probabilities[:, subset] * w).sum(1) / w.sum())
    return np.stack(output, axis=1)


def select_ensemble_weights(y_val, p_val):
    trials, best, score_best = [], None, -np.inf
    for i in range(11):
        for j in range(11 - i):
            w = np.array([i, j, 10 - i - j]) / 10
            score = mean_missing_auc(y_val, probability_ensemble(p_val, w))
            trials.append({"weights": w.tolist(), "validation_mean_missing_auroc": score})
            if score > score_best + 1e-12:
                best, score_best = w, score
    return best, trials


def oof_probe_logits(x, y, c_values, seed=11, folds=5):
    output, fold_index = np.empty((len(x), 3)), np.full(len(x), -1)
    for fold, (train, holdout) in enumerate(
        StratifiedKFold(folds, shuffle=True, random_state=seed).split(x, y)
    ):
        model = UnimodalProbes().fit_fixed(x[train], y[train], c_values)
        output[holdout] = model.logits(x[holdout])
        fold_index[holdout] = fold
    if (fold_index < 0).any():
        raise RuntimeError("Incomplete out-of-fold predictions")
    return output, fold_index


class Stacking:
    def __init__(self, c=1.0):
        self.c = c

    def fit(self, oof_logits, y):
        x = view_features(oof_logits[:, :, None], "concat")
        self.model = logistic(self.c).fit(
            x.reshape(-1, 6), np.repeat(y, 7), sample_weight=np.full(7 * len(y), 1 / 7.0)
        )
        return self

    def predict(self, logits):
        x = view_features(logits[:, :, None], "concat")
        return self.model.predict_proba(x.reshape(-1, 6))[:, 1].reshape(len(x), 7)


def select_stacking(oof_logits, y_train, val_logits, y_val):
    trials, best, best_score = [], None, -np.inf
    for c in C_GRID:
        model = Stacking(c).fit(oof_logits, y_train)
        p = model.predict(val_logits)
        score = mean_missing_auc(y_val, p)
        trials.append({"C": c, "validation_mean_missing_auroc": score})
        if score > best_score + 1e-12:
            best, best_pred, best_score = model, p, score
    return best, best_pred, trials


class SubsetHeads:
    def fit(self, x_train, y_train, x_val, y_val):
        from sklearn.metrics import roc_auc_score

        self.models, self.c_values, self.trials = [], [], []
        for j, subset in enumerate(SUBSETS):
            a = x_train[:, subset].reshape(len(x_train), -1)
            b = x_val[:, subset].reshape(len(x_val), -1)
            best_score = -np.inf
            for c in C_GRID:
                model = logistic(c).fit(a, y_train)
                score = float(roc_auc_score(y_val, model.predict_proba(b)[:, 1]))
                self.trials.append({"subset": j, "C": c, "validation_auroc": score})
                if score > best_score + 1e-12:
                    best_score, best, best_c = score, model, c
            self.models.append(best)
            self.c_values.append(best_c)
        return self

    def predict(self, x):
        return np.stack(
            [
                model.predict_proba(x[:, subset].reshape(len(x), -1))[:, 1]
                for model, subset in zip(self.models, SUBSETS, strict=True)
            ],
            axis=1,
        )
