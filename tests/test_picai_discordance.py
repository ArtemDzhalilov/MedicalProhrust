import numpy as np
from sklearn.metrics import roc_auc_score

from scripts.picai_discordance import qc_stats, take, threshold, vector_auc, wrong_pairs


def test_rank_bootstrap_variable_denominators_and_ties():
    y = np.array([0, 1, 1, 0, 1])
    score = np.array([1.0, 1.0, 0.0, 0.0, 1.0])
    b = np.array([[1, 1, 1, 1, 1], [0, 2, 1, 2, 0], [0, 0, 5, 0, 0]])
    v = vector_auc(y, score, b)
    for i in [0, 1]:
        assert np.isclose(v[i], roc_auc_score(y, score, sample_weight=b[i]))
    assert np.isnan(v[2])


def test_queue_respects_replicate_capacity():
    weights = np.array([[1, 1, 1], [1, 4, 0], [2, 0, 1]])
    selected = take(np.array([0.1, 0.9, 0.3]), weights, np.array([2, 3, 1]))
    np.testing.assert_array_equal(selected, [[0, 1, 1], [0, 3, 0], [0, 0, 1]])


def test_swaps_keep_strata_without_fixed_points():
    group = np.array([0, 0, 1, 1, 1, 1, 1])
    for perm in wrong_pairs(group):
        np.testing.assert_array_equal(group[perm], group)
        np.testing.assert_array_equal(np.sort(perm), np.arange(len(group)))
        assert np.all(perm != np.arange(len(group)))


def test_paired_qc_and_validation_cutoff():
    assert (
        threshold(np.array([0, 1, 1, 1, 1, 1]), np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6]), 0.8)
        == 0.3
    )
    r = qc_stats(np.zeros(4), np.ones((2, 4)), np.ones((3, 4)), 0.5)
    assert r["auc"] == [1, 1, 1] and r["detected"] == 1
