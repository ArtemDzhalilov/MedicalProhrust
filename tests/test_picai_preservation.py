import numpy as np
from sklearn.metrics import roc_auc_score

from scripts.picai_early_exit import decide
from scripts.picai_preservation import paired_auc, thresholds


def test_cascade_matches_average_even_on_boundary():
    t, a = np.meshgrid(np.linspace(0, 1, 11), np.linspace(0, 1, 11))
    t, a = t.ravel(), a.ravel()
    for cut in np.linspace(0, 1, 21):
        seen = []

        def predict(keep):
            seen.extend(np.flatnonzero(keep))
            return a[keep]

        answer, need = decide(t, cut, predict)
        np.testing.assert_array_equal(answer, (t + a) / 2 >= cut)
        np.testing.assert_array_equal(need, (t / 2 < cut) & ((1 + t) / 2 >= cut))
        assert seen == list(np.flatnonzero(need))


def test_paired_auc_with_ties_and_repeats():
    y = np.array([0, 1, 0, 1, 0])
    p = np.array([[0, 1, 1, 1, 0], [1, 1, 1, 0, 0]])
    b = np.array([[1, 1, 1, 1, 1], [0, 2, 2, 0, 1]])
    results = paired_auc(y, p, b)
    for i, w in enumerate(b):
        expected = np.mean([roc_auc_score(y, row, sample_weight=w) for row in p])
        np.testing.assert_allclose(results[i], expected)


def test_cutpoints_only_from_positive_validation_scores():
    y = np.r_[np.ones(16), np.zeros(2)]
    p = np.r_[np.arange(1, 17) / 20, [0.001, 0.999]]
    assert thresholds(y, p) == {"90": 0.1, "95": 0.05}
