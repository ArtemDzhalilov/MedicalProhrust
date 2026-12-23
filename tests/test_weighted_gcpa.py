import unittest

import numpy as np

from medicalprohrust.experiments.alignment import Alignment
from medicalprohrust.experiments.weighted_gcpa import WeightedGCPA, agreement_weights


class TestWeighted(unittest.TestCase):
    def setUp(self):
        self.x = np.random.default_rng(42).normal(size=(30, 3, 8))
        self.params = dict(seed=42, pca_dim=4, gcpa_epochs=3)

    def test_outlier(self):
        x = np.array([[[1.0, 0.0], [1.0, 0.0], [-1.0, 0.0]]])
        w = agreement_weights(x)
        self.assertLess(w[0, 2], 0.001)
        np.testing.assert_allclose(w.sum(1), 1)
        np.testing.assert_allclose(w[:, ::-1], agreement_weights(x[:, ::-1]))

    def test_small(self):
        for k in (1, 2):
            np.testing.assert_allclose(agreement_weights(self.x[:, :k]), 1 / k)

    def test_no_hidden_series(self):
        a = WeightedGCPA(**self.params).fit(self.x[:20])
        x = self.x[20:].copy()
        orig = a.fuse(x, [1, 0, 1])
        x[:, 1] = np.nan
        np.testing.assert_allclose(orig, a.fuse(x, [1, 0, 1]))
        with self.assertRaises(ValueError):
            a.fuse(x, [0, 0, 0])

    def test_uniform_recovers_original(self):
        ref = Alignment("GCPA", **self.params).fit(self.x)
        w = WeightedGCPA(strength=0, **self.params).fit(self.x)
        np.testing.assert_allclose(w.fuse(self.x), ref.transform(self.x).mean(1), atol=1e-6)

    def test_no_batch_dependence(self):
        model = WeightedGCPA(**self.params).fit(self.x[:20])
        np.testing.assert_allclose(
            model.fuse(self.x[20:21]), model.fuse(self.x[20:])[:1], atol=1e-6
        )
