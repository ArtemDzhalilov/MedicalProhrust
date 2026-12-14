import unittest

import numpy as np
from threadpoolctl import threadpool_limits

from medicalprohrust.experiments.alignment import Alignment
from scripts.run_picai_gland_matched_size import matched_indices
from scripts.run_picai_transfer_round2 import apply, rotations


class TransferRound2Test(unittest.TestCase):
    def test_unit_weight_reproduces_gpa(self):
        x = np.random.default_rng(2).normal(size=(40, 3, 8))
        with threadpool_limits(1):
            ref = Alignment("GPA", standardize=False).fit(x).transform(x)
            np.testing.assert_allclose(apply(x, rotations(x, [1, 1, 1])), ref, atol=1e-7)

    def test_copy_adc_preserves_two_view_relative_map(self):
        x = np.random.default_rng(8).normal(size=(40, 3, 8))
        x[:, 2] = x[:, 1]
        with threadpool_limits(1):
            r2 = rotations(x, [1, 1, 0])
            r3 = rotations(x, [1, 1, 1])
        np.testing.assert_allclose(r2[1] @ r2[0].T, r3[1] @ r3[0].T, atol=1e-7)

    def test_matched_draw_has_same_outcomes_and_only_training_rows(self):
        train = np.arange(30) < 20
        held = train & (np.arange(30) % 3 != 0)
        y = np.arange(30) % 2
        ids = matched_indices(train, held, y, np.random.default_rng(4))
        self.assertTrue(train[ids].all())
        self.assertEqual(len(set(ids)), held.sum())
        self.assertEqual(y[ids].sum(), y[held].sum())
