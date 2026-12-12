"""Mathematical alignment and held-out contract tests, without clinical labels."""

import pickle

import numpy as np
import pytest
import torch

from medicalprohrust.experiments.alignment import (
    Alignment,
    PairwiseMapping,
    SharedCorrector,
    Standardizer,
    gcpa_loss,
)


def rotated_data(n=80, dimension=8, spaces=3, seed=3):
    rng = np.random.default_rng(seed)
    latent = rng.normal(size=(n, dimension))
    rotations = [np.linalg.qr(rng.normal(size=(dimension, dimension)))[0] for _ in range(spaces)]
    return np.stack([latent @ rotation for rotation in rotations], axis=1)


def test_training_statistics_are_frozen_for_heldout():
    train = rotated_data()
    standardizer = Standardizer().fit(train)
    original_mean = standardizer.mean_.copy()
    heldout = train[:5] + 1000
    transformed = standardizer.transform(heldout)
    np.testing.assert_array_equal(standardizer.mean_, original_mean)
    assert transformed.mean() > 500
    np.testing.assert_allclose(standardizer.transform(train).mean(0), 0, atol=1e-14)


@pytest.mark.parametrize("method", ["PW", "GPA"])
def test_orthogonal_alignment_recovers_rotated_spaces_and_preserves_distances(method):
    x = rotated_data()
    model = Alignment(method, standardize=False).fit(x[:60])
    aligned = model.transform(x[60:])
    np.testing.assert_allclose(aligned[:, 0], aligned[:, 1], atol=1e-5)
    np.testing.assert_allclose(aligned[:, 0], aligned[:, 2], atol=1e-5)
    for m in range(3):
        np.testing.assert_allclose(
            model.rotations_[m].T @ model.rotations_[m], np.eye(8), atol=1e-12
        )
        np.testing.assert_allclose(
            np.linalg.norm(aligned[1:, m] - aligned[:-1, m], axis=-1),
            np.linalg.norm(x[61:, m] - x[60:-1, m], axis=-1),
            rtol=1e-6,
        )
    if method == "GPA":
        assert np.all(np.diff(model.objective_history_) <= 1e-10)


def test_gcca_paper_formula_gives_shared_heldout_coordinates():
    x = rotated_data()
    model = Alignment("GCCA", standardize=False).fit(x[:60])
    aligned = model.transform(x[60:])
    np.testing.assert_allclose(aligned[:, 0], aligned[:, 1], atol=1e-6)
    np.testing.assert_allclose(aligned[:, 0], aligned[:, 2], atol=1e-6)
    assert model.dimension == 8
    assert model.diagnostics["gcca_formula"] == "paper_appendix_E_V_Sigma_inverse_Phi"
    assert np.linalg.matrix_rank(aligned[:, 0]) == 8


def test_gcca_rank_reduction_and_pca_fit_only_on_training():
    x = rotated_data()
    model = Alignment("GCCA", pca_dim=5, rank=3).fit(x[:60])
    maps = model.maps_.copy()
    assert model.transform(x[60:]).shape == (20, 3, 3)
    model.transform(x[60:] + 100)
    np.testing.assert_array_equal(model.maps_, maps)
    assert all(p.shape == (8, 5) for p in model.pca_)


def test_rank_deficient_gcca_does_not_divide_by_zero():
    x = rotated_data(dimension=4)
    redundant = np.concatenate([x, x], axis=-1)
    model = Alignment("GCCA", standardize=False).fit(redundant)
    assert model.dimension == 4
    assert model.diagnostics["retained_ranks"] == [4, 4, 4]
    assert np.isfinite(model.transform(redundant)).all()
    with pytest.raises(ValueError, match="rank-zero"):
        Alignment("GCCA").fit(np.ones((20, 3, 4)))


def test_corrector_initialization_is_identity_direction_and_loss_is_hinged():
    torch.manual_seed(4)
    x = torch.randn(8, 12)
    corrector = SharedCorrector(12)
    expected = torch.nn.functional.normalize(x, dim=-1)
    torch.testing.assert_close(corrector(x), expected)
    assert sum(p.numel() for p in corrector.parameters()) > 100
    opposite = -expected
    loss, agreement, trust = gcpa_loss(opposite, expected, expected, tau=0.08, lam=0.7)
    torch.testing.assert_close(agreement, torch.tensor(2.0))
    torch.testing.assert_close(trust, torch.tensor(1.92))
    torch.testing.assert_close(loss, torch.tensor(3.344))
    identity_loss = gcpa_loss(expected, expected, expected)[0]
    assert abs(float(identity_loss)) < 1e-6
    gcpa_loss(corrector(x), x, expected)[0].backward()
    assert corrector.fc2.weight.grad is not None


def test_gcpa_training_reproducibility_no_labels_and_serialization():
    previous = torch.get_num_threads()
    torch.set_num_threads(2)
    try:
        x = rotated_data()
        x += np.random.default_rng(11).normal(scale=0.3, size=x.shape)
        settings = dict(
            gcpa_epochs=8,
            gcpa_batch_size=16,
            gcpa_hidden_mult=1.0,
            gcpa_patience_checks=20,
            standardize=False,
        )
        model = Alignment("GCPA", seed=11, **settings).fit(x[:60])
        second = Alignment("GCPA", seed=11, **settings).fit(x[:60])
        z = model.transform(x[60:])
        np.testing.assert_allclose(z, second.transform(x[60:]), atol=0, rtol=0)
        assert np.isfinite(z).all()
        np.testing.assert_allclose(np.linalg.norm(z, axis=-1), 1, atol=1e-6)
        assert model.diagnostics["gcpa_validation_patients"] == 6
        assert model.diagnostics["gcpa_sampling"] == "cohort"
        assert model.diagnostics["gcpa_steps_run"] == 8 * 4
        assert (
            model.diagnostics["corrected_consensus_cosine"]
            >= model.diagnostics["gpa_consensus_cosine"] - 0.01
        )
        assert all(not p.requires_grad for p in model.corrector_.parameters())
        restored = pickle.loads(pickle.dumps(model))
        np.testing.assert_array_equal(restored.transform(x[60:]), z)
    finally:
        torch.set_num_threads(previous)


@pytest.mark.parametrize("method", ["procrustes", "ridge", "cca"])
def test_pairwise_maps_transfer_heldout_without_refitting(method):
    x = rotated_data()
    mapping = PairwiseMapping(method, regularization=1e-6).fit(x[:60, 1], x[:60, 0])
    result = mapping.transform(x[60:, 1], original_scale=True)
    # Standardizing each coordinate before an orthogonal fit breaks exact rotational
    # equivalence; ridge and CCA may deform and therefore recover it exactly here.
    if method != "procrustes":
        np.testing.assert_allclose(result, x[60:, 0], atol=1e-4)
    else:
        assert np.square(result - x[60:, 0]).mean() < 0.05
    assert mapping.n_fit_ == 60
    if method == "cca":
        a, b = mapping.transform_pair(x[60:, 1], x[60:, 0])
        assert np.corrcoef(a[:, 0], b[:, 0])[0, 1] > 0.99


def test_alignment_rejects_bad_or_unfitted_input():
    model = Alignment()
    with pytest.raises(RuntimeError, match="fitted"):
        model.transform(rotated_data())
    with pytest.raises(ValueError, match="finite"):
        Alignment().fit(np.full((8, 3, 4), np.nan))
    model.fit(rotated_data())
    with pytest.raises(ValueError, match="dimensions"):
        model.transform(np.ones((10, 2, 8)))
