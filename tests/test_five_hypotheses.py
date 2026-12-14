import numpy as np
from threadpoolctl import threadpool_limits

from scripts.five_matching import match, transport
from scripts.run_five_hypotheses import apply, error_maps, reconstruct, rotate


def test_transport_marginals():
    rng = np.random.default_rng(16)
    cost = rng.random((8, 26, 26)) * 9
    plan = transport(cost)
    np.testing.assert_allclose(plan.sum(2), 1, atol=1e-8)
    np.testing.assert_allclose(plan.sum(1), 1, atol=0.005)


def test_matching_no_pooling_across_test_cases():
    rng = np.random.default_rng(37)
    x = rng.normal(size=(24, 26, 3, 384))
    xyz = rng.normal(size=(24, 26, 3, 3)) * 10
    y = np.arange(20) % 2
    with threadpool_limits(1):
        p, _ = match(x, xyz, 20, y)
        x[-1] *= 4
        q, _ = match(x, xyz, 20, y)
        for k in p:
            np.testing.assert_allclose(p[k][:-1], q[k][:-1], atol=2e-5)


def test_negative_fit_and_orthogonal_control():
    rng = np.random.default_rng(13)
    x = rng.normal(size=(28, 52, 3, 16))
    y = np.arange(28) % 2
    z = rng.normal(size=(4, 52, 3, 16))
    with threadpool_limits(1):
        r = rotate(x)
        np.testing.assert_allclose(
            reconstruct(x, z, True), reconstruct(apply(x, r), apply(z, r), True), atol=1e-9
        )
        p = error_maps(x, y, z, 13)
        x[y == 1] *= -3
        q = error_maps(x, y, z, 13)
        for k in ("negative", "recon", "unaligned_recon"):
            np.testing.assert_allclose(p[k], q[k])
