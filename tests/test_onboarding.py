"""Frozen-state, anchor-budget and mathematical onboarding contracts."""

import copy
import inspect
import pickle

import numpy as np
import pytest
from threadpoolctl import threadpool_limits

from medicalprohrust.practical.onboarding import FrozenUniverse


@pytest.fixture(autouse=True)
def bounded_blas():
    with threadpool_limits(limits=1):
        yield


def features(seed=4, n=100, dimension=12, old_spaces=2):
    rng = np.random.default_rng(seed)
    latent = rng.normal(size=(n, dimension))
    rotations = [
        np.linalg.qr(rng.normal(size=(dimension, dimension)))[0] for _ in range(old_spaces + 1)
    ]
    old = np.stack([latent @ q for q in rotations[:-1]], axis=1)
    new = latent @ rotations[-1]
    return old, new


@pytest.mark.parametrize("method", ["GPA_ADD", "GPA_ADD_FULL", "RIDGE_ADD"])
def test_base_and_heads_inputs_unchanged_after_addition_and_serialization(method):
    old, new = features()
    dimension = None if method == "GPA_ADD_FULL" else 4
    universe = FrozenUniverse(method, dimension=dimension).fit_base(old[:60])
    before = universe.transform_old(old[80:]).copy()
    digest = universe.base_state_digest_
    universe.fit_new(new[60:80], old[60:80])
    np.testing.assert_array_equal(universe.transform_old(old[80:]), before)
    assert universe.base_state_digest_ == digest
    assert universe.assert_base_unchanged()
    assert universe.diagnostics["anchor_patients"] == 20
    assert universe.diagnostics["source_patients"] == 60
    assert universe.diagnostics["observed_total_anchor_views"] == 60
    assert universe.transform_new(new[80:]).shape == (20, universe.dimension)
    restored = pickle.loads(pickle.dumps(universe))
    np.testing.assert_array_equal(
        restored.transform_new(new[80:]), universe.transform_new(new[80:])
    )
    assert restored.assert_base_unchanged()


def test_full_orthogonal_addition_recovers_isotropic_rotated_latent_out_of_sample():
    rng = np.random.default_rng(2)
    d = 4
    anchor_latent = np.concatenate([np.eye(d), -np.eye(d)]) * np.sqrt(d)
    source_latent = np.tile(anchor_latent, (10, 1))
    q = [np.linalg.qr(rng.normal(size=(d, d)))[0] for _ in range(3)]
    old_source = np.stack([source_latent @ q[0], source_latent @ q[1]], axis=1)
    old_anchors = np.stack([anchor_latent @ q[0], anchor_latent @ q[1]], axis=1)
    universe = FrozenUniverse("GPA_ADD_FULL").fit_base(old_source)
    universe.fit_new(anchor_latent @ q[2], old_anchors)
    test_latent = rng.normal(size=(20, d))
    old_test = np.stack([test_latent @ q[0], test_latent @ q[1]], axis=1)
    expected = universe.common_old_mean(old_test)
    actual = universe.transform_new(test_latent @ q[2])
    np.testing.assert_allclose(actual, expected, atol=5e-7)
    np.testing.assert_allclose(universe.new_map_.T @ universe.new_map_, np.eye(d), atol=1e-12)
    assert universe.diagnostics["cross_covariance_rank"] == d
    assert not universe.diagnostics["orthogonal_fit_underdetermined"]


@pytest.mark.parametrize("method", ["GPA_ADD", "RIDGE_ADD"])
def test_new_scaler_and_pca_only_use_selected_anchor_rows(method):
    old, new = features()
    universe = FrozenUniverse(method, dimension=4).fit_base(old[:60])
    old_mean = universe.base_.standardizer_.mean_.copy()
    universe.fit_new(new[60:70], old[60:70])
    np.testing.assert_allclose(universe.new_scaler_.mean_[0], new[60:70].mean(axis=0))
    np.testing.assert_allclose(universe.new_scaler_.scale_[0], new[60:70].std(axis=0))
    expected_pca = None
    if method == "GPA_ADD":
        standardized = (new[60:70] - new[60:70].mean(0)) / new[60:70].std(0)
        _, _, vt = np.linalg.svd(standardized, full_matrices=False)
        expected_pca = vt[:4].T
        np.testing.assert_array_equal(universe.new_pca_, expected_pca)
    digest = universe.adapter_state_digest_
    universe.transform_new(new[70:] + 1000)
    np.testing.assert_array_equal(universe.base_.standardizer_.mean_, old_mean)
    assert universe.adapter_state_digest_ == digest
    if expected_pca is not None:
        np.testing.assert_array_equal(universe.new_pca_, expected_pca)


def test_mixed_old_availability_ignores_hidden_sentinels_before_fitting():
    old, new = features()
    available = np.tile([[True, False], [False, True]], (5, 1))
    anchors = old[60:70].copy()
    sentinel_anchors = anchors.copy()
    sentinel_anchors[~available] = np.nan
    base = FrozenUniverse("GPA_ADD", dimension=4).fit_base(old[:60])
    first, second = copy.deepcopy(base), copy.deepcopy(base)
    first.fit_new(new[60:70], anchors, available)
    second.fit_new(new[60:70], sentinel_anchors, available)
    np.testing.assert_array_equal(first.transform_new(new[80:]), second.transform_new(new[80:]))
    assert second.diagnostics["observed_old_anchor_views"] == 10
    assert second.diagnostics["observed_total_anchor_views"] == 20
    coordinates = second.transform_old(sentinel_anchors, available)
    assert np.array_equal(coordinates[~available], np.zeros_like(coordinates[~available]))
    expected = coordinates.sum(axis=1)
    np.testing.assert_array_equal(second.common_old_mean(sentinel_anchors, available), expected)


def test_single_old_space_is_native_reference_without_fake_duplication():
    old, new = features(old_spaces=1)
    universe = FrozenUniverse("GPA_ADD", dimension=4).fit_base(old[:60])
    assert universe.base_.method == "SINGLE_NATIVE"
    assert universe.base_.rotations_.shape == (1, 4, 4)
    np.testing.assert_array_equal(universe.base_.rotations_[0], np.eye(4))
    native = universe.base_.standardizer_.transform(old[:60])[:, 0] @ universe.base_.pca_[0]
    np.testing.assert_allclose(universe.transform_old(old[:60])[:, 0], native, atol=5e-7)
    universe.fit_new(new[60:70], old[60:70])
    assert universe.transform_new(new[70:]).shape == (30, 4)
    assert universe.diagnostics["observed_total_anchor_views"] == 20
    assert universe.assert_base_unchanged()


def test_five_anchor_reduced_rank_is_explicit_and_full_fit_reports_nullity():
    old, new = features(dimension=16)
    too_wide = FrozenUniverse("GPA_ADD", dimension=8).fit_base(old[:60])
    with pytest.raises(ValueError, match="minus one"):
        too_wide.fit_new(new[60:65], old[60:65])
    reduced = FrozenUniverse("GPA_ADD", dimension=4).fit_base(old[:60])
    reduced.fit_new(new[60:65], old[60:65])
    assert reduced.transform_new(new[65:]).shape == (35, 4)
    full = FrozenUniverse("GPA_ADD_FULL").fit_base(old[:60])
    full.fit_new(new[60:65], old[60:65])
    assert full.dimension == 16
    assert full.diagnostics["cross_covariance_rank"] <= 4
    assert full.diagnostics["common_coordinate_nullity"] >= 12
    assert full.diagnostics["orthogonal_fit_underdetermined"]


def test_source_parameter_mutation_is_rejected_and_refitting_fails():
    old, new = features()
    base = FrozenUniverse("RIDGE_ADD", dimension=4).fit_base(old[:60])
    with pytest.raises(RuntimeError, match="already fitted"):
        base.fit_base(old[:60])
    base.fit_new(new[60:70], old[60:70])
    with pytest.raises(RuntimeError, match="already fitted"):
        base.fit_new(new[70:80], old[70:80])
    # Array replacement circumvents NumPy read-only flags but must still be caught.
    base.base_.rotations_ = base.base_.rotations_.copy() * 2
    with pytest.raises(RuntimeError, match="parameters changed"):
        base.transform_new(new[80:])


def test_ridge_add_matches_explicit_penalized_linear_solution():
    old, new = features()
    model = FrozenUniverse("RIDGE_ADD", dimension=4, ridge_alpha=1).fit_base(old[:60])
    model.fit_new(new[60:70], old[60:70])
    x = model.new_scaler_.transform(new[60:70, None])[:, 0]
    y = model.common_old_mean(old[60:70])
    expected = np.linalg.solve(x.T @ x + 10 * np.eye(x.shape[1]), x.T @ (y - y.mean(0)))
    np.testing.assert_allclose(model.new_map_, expected, atol=1e-12)
    np.testing.assert_allclose(model.new_intercept_, y.mean(0))
    assert model.new_pca_ is None


def test_invalid_inputs_and_label_free_api():
    old, new = features()
    model = FrozenUniverse(dimension=4)
    with pytest.raises(RuntimeError, match="source-only"):
        model.fit_new(new[:10], old[:10])
    model.fit_base(old[:60])
    with pytest.raises(ValueError, match="at least one"):
        model.fit_new(new[60:70], old[60:70], np.zeros((10, 2)))
    with pytest.raises(ValueError, match="binary"):
        model.fit_new(new[60:70], old[60:70], np.full((10, 2), 0.5))
    with pytest.raises(ValueError, match="same patient"):
        model.fit_new(new[60:70], old[60:71])
    with pytest.raises(ValueError, match="no varying"):
        model.fit_new(np.ones_like(new[60:70]), old[60:70])
    assert list(inspect.signature(model.fit_base).parameters) == ["x_source"]
    assert list(inspect.signature(model.fit_new).parameters) == [
        "x_new_anchors",
        "x_old_anchors",
        "old_available",
    ]


def test_native_clone_policies_reuse_exact_same_base_and_source_basis():
    old, new = features(dimension=16)
    native = FrozenUniverse("GPA_ADD_FULL").fit_base(old[:60])
    before = native.common_old_mean(old[80:])
    for method in ["GPA_ADD_FULL", "GPA_ADD_LIFT", "RIDGE_ADD"]:
        clone = native.clone_for_adapter(method, anchor_dimension=4)
        assert clone.base_state_digest_ == native.base_state_digest_
        assert clone.source_basis_state_digest_ == native.source_basis_state_digest_
        np.testing.assert_array_equal(clone.common_old_mean(old[80:]), before)
        clone.fit_new(new[60:70], old[60:70])
        assert clone.transform_new(new[80:]).shape == (20, 16)
        np.testing.assert_array_equal(clone.common_old_mean(old[80:]), before)
        assert not hasattr(native, "new_map_")
        assert clone.assert_base_unchanged()
    with pytest.raises(RuntimeError, match="target-unfitted"):
        clone.clone_for_adapter("GPA_ADD_FULL")


def test_native_lift_uses_source_common_pca_and_anchor_only_target_pca():
    old, new = features(dimension=16)
    native = FrozenUniverse("GPA_ADD_FULL").fit_base(old[:60])
    source_common = native.common_old_mean(old[:60])
    _, _, source_vt = np.linalg.svd(source_common - source_common.mean(0), full_matrices=False)
    lifted = native.clone_for_adapter("GPA_ADD_LIFT", anchor_dimension=4)
    np.testing.assert_allclose(lifted.lift_mean_, source_common.mean(0), atol=0, rtol=0)
    np.testing.assert_array_equal(lifted.lift_pca_, source_vt[:4].T)
    lifted.fit_new(new[60:70], old[60:70])
    standardized = (new[60:70] - new[60:70].mean(0)) / new[60:70].std(0)
    _, _, target_vt = np.linalg.svd(standardized, full_matrices=False)
    np.testing.assert_array_equal(lifted.new_pca_, target_vt[:4].T)
    new_test = lifted.new_scaler_.transform(new[80:, None])[:, 0]
    projected = (new_test @ lifted.new_pca_) @ lifted.new_map_ + lifted.new_intercept_
    expected = projected @ lifted.lift_pca_.T + lifted.lift_mean_
    np.testing.assert_allclose(lifted.transform_new(new[80:]), expected, atol=2e-7)
    assert lifted.diagnostics["adapter_dimension"] == 4
    assert lifted.diagnostics["common_dimension"] == 16
    assert lifted.diagnostics["common_coordinate_nullity"] >= 12
    assert lifted.diagnostics["anchor_patients"] == 10
    assert lifted.base_state_digest_ == native.base_state_digest_


def test_native_lift_roundtrip_full_retained_source_basis_recovers_rotated_data():
    rng = np.random.default_rng(23)
    d = 4
    latent = np.concatenate([np.eye(d), -np.eye(d)]) * np.sqrt(d)
    source_latent = np.tile(latent, (5, 1))
    q = [np.linalg.qr(rng.normal(size=(d, d)))[0] for _ in range(3)]
    old_source = np.stack([source_latent @ q[0], source_latent @ q[1]], axis=1)
    old_anchors = np.stack([latent @ q[0], latent @ q[1]], axis=1)
    native = FrozenUniverse("GPA_ADD_FULL").fit_base(old_source)
    lifted = native.clone_for_adapter("GPA_ADD_LIFT", anchor_dimension=d)
    lifted.fit_new(latent @ q[2], old_anchors)
    test = rng.normal(size=(20, d))
    old_test = np.stack([test @ q[0], test @ q[1]], axis=1)
    np.testing.assert_allclose(
        lifted.transform_new(test @ q[2]), native.common_old_mean(old_test), atol=1e-6
    )


def test_native_lift_rejects_tampering_and_rank_budget_mismatch():
    old, new = features(dimension=16)
    base = FrozenUniverse("GPA_ADD_FULL").fit_base(old[:60])
    lifted = base.clone_for_adapter("GPA_ADD_LIFT", anchor_dimension=8)
    with pytest.raises(ValueError, match="minus one"):
        lifted.fit_new(new[60:65], old[60:65])
    lifted.lift_pca_ = np.zeros_like(lifted.lift_pca_)
    with pytest.raises(RuntimeError, match="lift parameters changed"):
        lifted.transform_old(old[80:])
    base.source_basis_mean_ = base.source_basis_mean_ + 1
    with pytest.raises(RuntimeError, match="common PCA parameters changed"):
        base.clone_for_adapter("GPA_ADD_LIFT", anchor_dimension=4)
    reduced = FrozenUniverse("GPA_ADD", dimension=4).fit_base(old[:60])
    with pytest.raises(ValueError, match="full-dimensional"):
        reduced.clone_for_adapter("GPA_ADD_LIFT", anchor_dimension=4)


def test_lift_accepts_existing_native_384_dimensional_head_without_refitting():
    old, new = features(dimension=384, old_spaces=1)
    native = FrozenUniverse("GPA_ADD_FULL").fit_base(old[:60])
    fixed_weights = np.random.default_rng(71).normal(size=384)
    before_weights = fixed_weights.copy()
    before_source_logits = native.common_old_mean(old[80:]) @ fixed_weights
    lifted = native.clone_for_adapter("GPA_ADD_LIFT", anchor_dimension=8)
    lifted.fit_new(new[60:80], old[60:80])
    transformed = lifted.transform_new(new[80:])
    assert transformed.shape == (20, 384)
    assert np.isfinite(transformed @ fixed_weights).all()
    np.testing.assert_array_equal(fixed_weights, before_weights)
    np.testing.assert_array_equal(
        lifted.common_old_mean(old[80:]) @ fixed_weights, before_source_logits
    )
    assert lifted.base_state_digest_ == native.base_state_digest_
    restored = pickle.loads(pickle.dumps(lifted))
    np.testing.assert_array_equal(restored.transform_new(new[80:]), transformed)


def test_reduced_base_clones_gpa_and_ridge_policies_at_identical_frozen_k():
    old, new = features(dimension=16)
    reduced = FrozenUniverse("GPA_ADD", dimension=4).fit_base(old[:60])
    before = reduced.common_old_mean(old[80:])
    for method in ["GPA_ADD", "RIDGE_ADD"]:
        clone = reduced.clone_for_adapter(method)
        clone.fit_new(new[60:70], old[60:70])
        assert clone.dimension == 4
        assert clone.base_state_digest_ == reduced.base_state_digest_
        np.testing.assert_array_equal(clone.common_old_mean(old[80:]), before)
    for native_method in ["GPA_ADD_FULL", "GPA_ADD_LIFT", "PAIRWISE_ADD_FULL", "PAIRWISE_ADD_LIFT"]:
        with pytest.raises(ValueError, match="full-dimensional"):
            reduced.clone_for_adapter(native_method, anchor_dimension=4)


def test_pairwise_full_uses_exact_direct_then_compose_matrix_in_underdetermined_fit():
    old, new = features(dimension=16)
    native = FrozenUniverse("GPA_ADD_FULL").fit_base(old[:60])
    pairwise = native.clone_for_adapter("PAIRWISE_ADD_FULL")
    pairwise.fit_new(new[60:65], old[60:65])
    target_z = pairwise.new_scaler_.transform(new[60:65, None])[:, 0]
    old0_z = native.base_.standardizer_.transform(old[60:65])[:, 0]
    u, _, vt = np.linalg.svd(target_z.T @ old0_z, full_matrices=False)
    expected = (u @ vt) @ native.base_.rotations_[0]
    np.testing.assert_array_equal(pairwise.new_map_, expected)
    test_z = pairwise.new_scaler_.transform(new[80:, None])[:, 0]
    np.testing.assert_allclose(pairwise.transform_new(new[80:]), test_z @ expected, atol=2e-7)
    assert pairwise.diagnostics["cross_covariance_rank"] <= 4
    assert pairwise.diagnostics["orthogonal_fit_underdetermined"]
    assert pairwise.diagnostics["observed_old_anchor_views"] == 5
    assert pairwise.diagnostics["observed_total_anchor_views"] == 10
    assert pairwise.base_state_digest_ == native.base_state_digest_


@pytest.mark.parametrize("method", ["PAIRWISE_ADD_FULL", "PAIRWISE_ADD_LIFT"])
def test_pairwise_anchor_reference_ignores_other_old_views_even_nonfinite(method):
    old, new = features(dimension=16)
    native = FrozenUniverse("GPA_ADD_FULL").fit_base(old[:60])
    first = native.clone_for_adapter(method, anchor_dimension=4)
    second = native.clone_for_adapter(method, anchor_dimension=4)
    changed_old = old[60:70].copy()
    changed_old[:, 1] = np.nan
    first.fit_new(new[60:70], old[60:70])
    # No explicit mask: the pairwise policy must hide non-old0 views BEFORE
    # inspecting feature finiteness, not merely zero them after the fitting step.
    second.fit_new(new[60:70], changed_old)
    np.testing.assert_array_equal(first.new_map_, second.new_map_)
    np.testing.assert_array_equal(first.transform_new(new[80:]), second.transform_new(new[80:]))
    assert second.diagnostics["anchor_reference"] == "old0_only"
    missing_old0 = np.tile([[False, True]], (10, 1))
    with pytest.raises(ValueError, match="old0 observed"):
        native.clone_for_adapter(method, anchor_dimension=4).fit_new(
            new[60:70], old[60:70], missing_old0
        )


def test_pairwise_lift_shares_exact_source_basis_and_native_head_inputs():
    old, new = features(dimension=16)
    native = FrozenUniverse("GPA_ADD_FULL").fit_base(old[:60])
    consensus = native.clone_for_adapter("GPA_ADD_LIFT", anchor_dimension=4)
    pairwise = native.clone_for_adapter("PAIRWISE_ADD_LIFT", anchor_dimension=4)
    np.testing.assert_array_equal(pairwise.lift_pca_, consensus.lift_pca_)
    np.testing.assert_array_equal(pairwise.lift_mean_, consensus.lift_mean_)
    pairwise.fit_new(new[60:70], old[60:70])
    expected_reference = (
        native.transform_old(old[60:70])[:, 0].astype(np.float64) - pairwise.lift_mean_
    ) @ pairwise.lift_pca_
    z = pairwise.new_scaler_.transform(new[60:70, None])[:, 0] @ pairwise.new_pca_
    u, _, vt = np.linalg.svd(z.T @ expected_reference, full_matrices=False)
    np.testing.assert_array_equal(pairwise.new_map_, u @ vt)
    head = np.arange(16, dtype=float)
    before = native.common_old_mean(old[80:]) @ head
    np.testing.assert_array_equal(pairwise.common_old_mean(old[80:]) @ head, before)
    assert pairwise.transform_new(new[80:]).shape == (20, 16)
    assert pairwise.base_state_digest_ == consensus.base_state_digest_ == native.base_state_digest_


def test_pairwise_lift_and_consensus_lift_match_for_single_old_view():
    old, new = features(dimension=16, old_spaces=1)
    native = FrozenUniverse("GPA_ADD_FULL").fit_base(old[:60])
    consensus = native.clone_for_adapter("GPA_ADD_LIFT", anchor_dimension=4)
    pairwise = native.clone_for_adapter("PAIRWISE_ADD_LIFT", anchor_dimension=4)
    consensus.fit_new(new[60:70], old[60:70])
    pairwise.fit_new(new[60:70], old[60:70])
    np.testing.assert_array_equal(
        pairwise.transform_new(new[80:]), consensus.transform_new(new[80:])
    )
