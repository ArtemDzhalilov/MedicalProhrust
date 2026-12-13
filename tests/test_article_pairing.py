import unittest

import numpy as np

from scripts.article_pairing import shuffled_train, within_center_order


class PairingControlsTest(unittest.TestCase):
    def test_permutation_is_reproducible_and_stays_within_centers(self):
        site = np.tile(["a", "b"], 25)
        order = within_center_order(site, np.random.default_rng(40))
        np.testing.assert_array_equal(np.sort(order), np.arange(len(site)))
        np.testing.assert_array_equal(site[order], site)
        np.testing.assert_array_equal(order, within_center_order(site, np.random.default_rng(40)))
        self.assertFalse(np.array_equal(order, np.arange(len(site))))

    def test_joint_permutation_preserves_diffusion_pairs(self):
        x = np.arange(24).reshape(4, 3, 2)
        original = x.copy()
        order = np.array([1, 0, 3, 2])
        shuffled = shuffled_train(x, order, (1, 2))
        np.testing.assert_array_equal(shuffled[:, 0], x[:, 0])
        np.testing.assert_array_equal(shuffled[:, 1:], x[order, 1:])
        np.testing.assert_array_equal(x, original)

    def test_hbv_only_leaves_primary_pairs_intact(self):
        x = np.arange(24).reshape(4, 3, 2)
        order = np.array([1, 0, 3, 2])
        shuffled = shuffled_train(x, order, (2,))
        np.testing.assert_array_equal(shuffled[:, :2], x[:, :2])
        np.testing.assert_array_equal(shuffled[:, 2], x[order, 2])
