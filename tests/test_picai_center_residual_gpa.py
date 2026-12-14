import unittest

import numpy as np

from scripts.run_picai_center_residual_gpa import center_residuals, fit_projections


class ResidualGpaTest(unittest.TestCase):
    def test_center_offsets_do_not_change_residuals(self):
        z = np.random.default_rng(5).normal(size=(20, 3, 17))
        centers = np.repeat([0, 1], 10)
        shifted = z + centers[:, None, None] * np.arange(17)
        np.testing.assert_allclose(center_residuals(z, centers), center_residuals(shifted, centers))

    def test_unrelated_query_does_not_affect_projection(self):
        rng = np.random.default_rng(100)
        x = rng.normal(size=(35, 3, 17))
        centers = np.arange(30) % 2
        full = fit_projections(x[:30], centers, x[30:], residual=True)
        single = fit_projections(x[:30], centers, x[30:31], residual=True)
        np.testing.assert_allclose(full[:1], single, atol=1e-7)
