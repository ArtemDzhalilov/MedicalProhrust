"""Distinguish paper GCCA whitening from the pinned author's omitted inverse."""

import numpy as np

from medicalprohrust.experiments.alignment import Alignment


def test_gcca_inverse_singular_values_align_anisotropic_heldout_views():
    rng = np.random.default_rng(19)
    latent = rng.normal(size=(100, 7))
    views = []
    for i in range(3):
        u, _, vt = np.linalg.svd(rng.normal(size=(7, 7)))
        deformation = u @ np.diag(np.geomspace(0.2, 8 * (i + 1), 7)) @ vt
        views.append(latent @ deformation)
    x = np.stack(views, axis=1)
    paper = Alignment("GCCA", standardize=False).fit(x[:75])
    author = Alignment("GCCA", standardize=False, gcca_whiten=False).fit(x[:75])
    aligned = paper.transform(x[75:])
    unwhitened = author.transform(x[75:])
    for m in (1, 2):
        np.testing.assert_allclose(aligned[:, 0], aligned[:, m], atol=1e-6)
    assert np.max(np.abs(unwhitened[:, 0] - unwhitened[:, 1])) > 1
