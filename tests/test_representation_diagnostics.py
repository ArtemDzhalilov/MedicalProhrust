"""Exact invariants for label-free representation and retrieval diagnostics."""

import numpy as np
import pytest

from scripts.report_representation_diagnostics import (
    angular_drift,
    covariance_spectrum_stats,
    linear_cka,
    retrieval_rank_metrics,
)


def test_orthogonal_rotation_preserves_norms_spectrum_and_linear_cka():
    rng = np.random.default_rng(17)
    x = rng.normal(size=(40, 6))
    q = np.linalg.qr(rng.normal(size=(6, 6)))[0]
    rotated = x @ q
    before, after = covariance_spectrum_stats(x), covariance_spectrum_stats(rotated)
    for key in ("norm_mean", "norm_min", "norm_max", "covariance_entropy_effective_rank"):
        assert before[key] == pytest.approx(after[key], rel=1e-12, abs=1e-12)
    assert linear_cka(x, rotated) == pytest.approx(1, abs=1e-12)
    assert angular_drift(rotated, rotated)["geometry_drift_mean"] == pytest.approx(0, abs=1e-12)


def test_rank_one_collapse_and_isotropic_unit_rows_have_expected_effective_rank():
    a = np.arange(-10, 10, dtype=float)[:, None]
    direction = np.array([[1.0, -2.0, 3.0, 0.5]])
    rank_one = covariance_spectrum_stats(a @ direction)
    assert rank_one["numerical_rank"] == 1
    assert rank_one["covariance_entropy_effective_rank"] == pytest.approx(1, abs=1e-12)
    dimension = 5
    isotropic = np.concatenate((np.eye(dimension), -np.eye(dimension)))
    balanced = covariance_spectrum_stats(isotropic)
    assert balanced["numerical_rank"] == dimension
    assert balanced["covariance_entropy_effective_rank"] == pytest.approx(dimension, abs=1e-12)
    assert balanced["effective_rank_fraction"] == pytest.approx(1)
    assert balanced["norm_mean"] == 1


def test_collapsed_constant_space_is_not_reported_as_valid_cka():
    x = np.ones((8, 4))
    assert covariance_spectrum_stats(x)["covariance_entropy_effective_rank"] == 0
    assert covariance_spectrum_stats(x)["numerical_rank"] == 0
    assert linear_cka(x, x) is None
    drift = angular_drift(np.zeros((8, 4)), x)
    assert drift["geometry_drift_defined_patients"] == 0
    assert drift["geometry_drift_mean"] is None


def test_perfect_retrieval_including_explicit_patient_order_mapping():
    x = np.eye(9)
    perfect = retrieval_rank_metrics(x, x)
    assert perfect["recall_at_1"] == perfect["recall_at_5"] == perfect["mrr"] == 1
    assert perfect["mean_rank"] == 1
    permutation = np.array([4, 0, 2, 6, 5, 7, 8, 1, 3])
    inverse = np.argsort(permutation)
    reordered = retrieval_rank_metrics(x, x[permutation], correct_indices=inverse)
    assert reordered["recall_at_1"] == 1


def test_fully_tied_collapsed_embeddings_give_chance_not_perfect_retrieval():
    n = 8
    x = np.ones((n, 4))
    result = retrieval_rank_metrics(x, x)
    assert result["recall_at_1"] == pytest.approx(1 / n)
    assert result["recall_at_5"] == pytest.approx(5 / n)
    assert result["mrr"] == pytest.approx(np.sum(1 / np.arange(1, n + 1)) / n)
    assert result["mean_rank"] == pytest.approx((n + 1) / 2)
    assert result["tie_query_fraction"] == 1


def test_drift_and_metric_input_validation():
    x = np.eye(4)
    assert angular_drift(-x, x)["geometry_drift_mean"] == pytest.approx(2)
    with pytest.raises(ValueError, match="same patient"):
        linear_cka(x, x[:2])
    with pytest.raises(ValueError, match="integer target"):
        retrieval_rank_metrics(x, x, correct_indices=np.array([0.0, 1.0, 2.0, 3.0]))
    with pytest.raises(ValueError, match="finite"):
        covariance_spectrum_stats(np.full((4, 4), np.nan))
