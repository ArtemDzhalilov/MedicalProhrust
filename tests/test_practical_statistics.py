import itertools

import numpy as np
import pytest
from sklearn.metrics import average_precision_score, roc_auc_score

from medicalprohrust.practical.statistics import paired_distributions, paired_permutation_p


def test_bootstrap_matches_explicit_patient_and_repeat_resampling_with_ties():
    y = np.array([0, 0, 1, 1])
    p = np.array([[0.1, 0.2, 0.2, 0.8], [0.9, 0.3, 0.7, 0.7]])
    counts = np.array([[1, 1, 1, 1], [2, 0, 1, 1], [0, 2, 2, 0]])
    weights = np.array([[1, 1], [0, 2], [2, 0]])
    actual = paired_distributions(y, p, counts, weights)
    for k, (c, w) in enumerate(zip(counts, weights, strict=True)):
        indices = np.repeat(np.arange(len(y)), c)
        for key, metric in [("auroc", roc_auc_score), ("auprc", average_precision_score)]:
            expected = sum(w[r] * metric(y[indices], p[r, indices]) for r in range(2)) / w.sum()
            assert actual[key][k] == pytest.approx(expected)


def test_patient_swap_macro_preserves_all_repeats_and_heads():
    y = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
    a = np.array(
        [
            [[0.1, 0.2], [0.3, 0.8], [0.7, 0.1], [0.9, 0.7]],
            [[0.2, 0.3], [0.4, 0.7], [0.6, 0.2], [0.8, 0.9]],
        ]
    )
    b = np.array([[[0.6, 0.8], [0.2, 0.4], [0.8, 0.6], [0.4, 0.2]]])
    swaps = np.array(list(itertools.product([False, True], repeat=4)))

    def statistic(x):
        return np.mean([roc_auc_score(y[:, t], x[r, :, t]) for r in range(2) for t in range(2)])

    reference = np.broadcast_to(b, a.shape)
    expected = []
    for swap in swaps:
        left = np.where(swap[None, :, None], a, reference)
        right = np.where(swap[None, :, None], reference, a)
        expected.append(statistic(left) - statistic(right))
    result = paired_permutation_p(y, a, b, swaps, batch=3)
    assert result["difference"] == pytest.approx(statistic(a) - statistic(reference))
    np.testing.assert_allclose(result["null"], expected)
    assert result["p_value"] == pytest.approx(
        (1 + sum(abs(v) >= abs(result["difference"]) - 1e-14 for v in expected)) / 17
    )


def test_single_endpoint_and_identical_predictors():
    y = np.array([0, 1, 0, 1])
    p = np.array([[0.2, 0.8, 0.4, 0.6]])
    swaps = np.ones((5, 4), dtype=bool)
    result = paired_permutation_p(y, p, p, swaps)
    assert result["p_value"] == 1
    assert result["difference"] == 0


def test_invalid_bootstraps_and_nonpaired_dimensions_rejected():
    y, p = np.array([0, 1]), np.array([[0.2, 0.8]])
    with pytest.raises(ValueError, match="both endpoint classes"):
        paired_distributions(y, p, [[2, 0]])
    with pytest.raises(ValueError, match="Repeat weights"):
        paired_distributions(y, p, [[1, 1]], [[1, 1]])
    with pytest.raises(ValueError, match="dimensions differ"):
        paired_permutation_p(y, p, np.ones((1, 3)), [[True, False]])
