import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from scripts.loco_gcpa import adapt
from scripts.loco_stats import metrics


def test_paired_ties():
    y = np.array([0, 1, 1, 0, 1, 0])
    p = np.array([0.2, 0.2, 0.4, 0.4, 0.6, 0.8])
    w = np.array([[1] * 6, [0, 0, 2, 2, 1, 1], [3, 3, 0, 0, 0, 0]])
    a, b = metrics(y, p, w)
    for i, t in enumerate(w):
        j = np.repeat(np.arange(len(y)), t)
        np.testing.assert_allclose(
            [a[i], b[i]], [roc_auc_score(y[j], p[j]), average_precision_score(y[j], p[j])]
        )


def test_no_eval_statistics():
    rng = np.random.default_rng(42)
    a, b, q = [rng.normal(size=(n, 16)) for n in (30, 8, 7)]
    for coral in [True, False]:
        np.testing.assert_allclose(adapt(a, b, q, coral)[:1], adapt(a, b, q[:1], coral))
        np.testing.assert_allclose(adapt(a, a, q, coral), q, atol=1e-10)
