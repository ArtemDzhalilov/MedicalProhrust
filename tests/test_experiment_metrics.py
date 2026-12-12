import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from medicalprohrust.experiments.metrics import (
    bootstrap_counts,
    bootstrap_predictions,
    holm_adjust,
    locked_threshold,
    paired_permutation,
    weighted_rank_metrics,
)


def test_weighted_rank_handles_ties_and_duplicates():
    y = np.array([0, 1, 0, 1, 0, 1])
    score = np.array([0.1, 0.2, 0.2, 0.8, 0.9, 0.9])
    counts = np.array([[1, 1, 1, 1, 1, 1], [2, 0, 1, 2, 0, 1]])
    auc, ap = weighted_rank_metrics(y, score, counts)
    for j, c in enumerate(counts):
        ids = np.repeat(np.arange(len(y)), c)
        np.testing.assert_allclose(auc[j], roc_auc_score(y[ids], score[ids]))
        np.testing.assert_allclose(ap[j], average_precision_score(y[ids], score[ids]))


def test_bootstrap_preserves_patient_strata_and_seed_metric_average():
    y = np.array([0, 1, 0, 1, 0, 1, 0, 1])
    centers = np.array(["a"] * 4 + ["b"] * 4)
    counts = bootstrap_counts(y, centers, repeats=25)
    assert np.all(counts.sum(1) == 8)
    for label in [0, 1]:
        for center in ["a", "b"]:
            assert np.all(counts[:, (y == label) & (centers == center)].sum(1) == 2)
    perfect = np.broadcast_to(y[:, None], (8, 7))
    imperfect = 1 - perfect
    result = bootstrap_predictions(y, np.stack([perfect, imperfect]), counts)
    np.testing.assert_allclose(result["mean_missing_auroc"], 0.5)


def test_threshold_and_paired_null():
    y = np.array([0, 1, 0, 1, 0, 1, 0, 1])
    p = np.tile(np.linspace(0.1, 0.8, 8)[:, None], (1, 7))
    threshold = locked_threshold(y, p)
    assert (p[y == 1] >= threshold).mean() >= 0.9
    result = paired_permutation(y, p, p, repeats=50)
    assert result["difference"] == 0 and result["p_value"] == 1
    np.testing.assert_allclose(holm_adjust([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])
