import numpy as np
import torch

from scripts.run_picai_gpa_four_variants import hierarchical_views
from scripts.run_picai_pathology import Bag, hierarchy, join, mil


def test_weighted_hierarchy_geometry():
    rng = np.random.default_rng(42)
    x = rng.normal(size=(80, 3, 7))
    train = np.arange(len(x)) < 60
    h = hierarchy(x, train, 0, (2, 1, 1))
    np.testing.assert_allclose(join(h)[:, :7], hierarchical_views(x, train).mean(1), atol=1e-10)
    np.testing.assert_allclose(np.linalg.norm(x, axis=2), np.linalg.norm(h, axis=2), atol=1e-10)
    for i in range(3):
        q = hierarchy(x, train, i, (1, 1, 1))
        t = hierarchy(x, train, i, (2, 1, 1))
        np.testing.assert_allclose(
            q.mean(1),
            hierarchical_views(x, train, tuple(j for j in range(3) if j != i))
            .transpose(0, 2, 1)
            @ np.array([1 / 3, 2 / 3]),
            atol=1e-9,
        )
        assert np.isfinite(t).all()


def test_holdout_isolation_and_bag_permutation():
    torch.set_num_threads(1)
    rng = np.random.default_rng(13)
    x = rng.normal(size=(20, 3, 4))
    train = np.arange(20) < 14
    original = hierarchy(x, train, 0, (2, 1, 1))
    x[~train] += 100
    np.testing.assert_allclose(original[train], hierarchy(x, train, 0, (2, 1, 1))[train])
    y = np.arange(20) % 2
    p, _ = mil(x, y, train, ~train)
    y[~train] = 1 - y[~train]
    q, _ = mil(x, y, train, ~train)
    np.testing.assert_array_equal(p, q)
    model = Bag(4, True)
    bag = torch.tensor(x[train], dtype=torch.float32)
    torch.testing.assert_close(model(bag), model(bag.flip(1)))
