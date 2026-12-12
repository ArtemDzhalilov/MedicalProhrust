import numpy as np

from medicalprohrust.experiments.classical import (
    LinearViews,
    Stacking,
    oof_probe_logits,
    probability_ensemble,
    view_features,
)


def test_unavailable_features_do_not_influence_predictions():
    rng = np.random.default_rng(9)
    x = rng.normal(size=(40, 3, 4))
    y = np.array([0, 1] * 20)
    altered = x.copy()
    altered[:, 1:] = 1e6
    for kind in ["shared", "concat"]:
        model = LinearViews(kind, c=0.1).fit(x, y)
        np.testing.assert_allclose(model.predict(x)[:, 0], model.predict(altered)[:, 0])
    a = view_features(x, "shared")
    np.testing.assert_allclose(a[:, 6], x.mean(1))


def test_ensemble_and_stacking_subset_mask():
    rng = np.random.default_rng(8)
    logits = rng.normal(size=(40, 3))
    y = np.array([0, 1] * 20)
    model = Stacking().fit(logits, y)
    changed = logits.copy()
    changed[:, 1:] = 1e9
    np.testing.assert_allclose(model.predict(logits)[:, 0], model.predict(changed)[:, 0])
    p = np.array([[0.1, 0.4, 0.7]])
    np.testing.assert_allclose(probability_ensemble(p)[:, 6], 0.4)
    assert np.isfinite(probability_ensemble(p, [1, 0, 0])).all()


def test_oof_folds_are_complete():
    rng = np.random.default_rng(3)
    x = rng.normal(size=(50, 3, 4))
    y = np.array([0, 1] * 25)
    p, folds = oof_probe_logits(x, y, [0.1, 0.1, 0.1])
    assert p.shape == (50, 3) and np.isfinite(p).all()
    assert set(folds) == set(range(5))
