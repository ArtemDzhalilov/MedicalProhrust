"""Missing-sequence invariants and actual optimization for fusion adaptations."""

import numpy as np
import pytest
import torch

from medicalprohrust.experiments.fusion import (
    FusionClassifier,
    _auc,
    fit_fusion,
    predict_available,
    predict_fusion,
    subset_masks,
)


@pytest.fixture(autouse=True)
def threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(previous)


@pytest.mark.parametrize("kind", ["concat_mlp", "hemis", "embracenet", "sfusion", "mean_mlp"])
def test_missing_values_have_no_prediction_or_gradient_influence(kind):
    torch.manual_seed(10)
    model = FusionClassifier(kind, input_dim=8, hidden_size=8, dropout=0).eval()
    original = torch.randn(7, 3, 8)
    available = subset_masks()
    sentinel = original.clone()
    sentinel[~available] = torch.nan
    with torch.inference_mode():
        torch.manual_seed(100)
        expected = model.probabilities(original, available, embrace_samples=32)
        torch.manual_seed(100)
        actual = model.probabilities(sentinel, available, embrace_samples=32)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    original.requires_grad_(True)
    model(original, available).sum().backward()
    assert torch.isfinite(original.grad).all()
    assert (original.grad[~available] == 0).all()
    assert original.grad[available].abs().sum() > 0


def test_empty_and_nonbinary_masks_rejected():
    model = FusionClassifier("hemis", input_dim=4, hidden_size=8)
    with pytest.raises(ValueError, match="at least one"):
        model(torch.zeros(1, 3, 4), torch.zeros(1, 3, dtype=torch.bool))
    with pytest.raises(ValueError, match="boolean"):
        model(torch.zeros(1, 3, 4), torch.ones(1, 3))


def test_hemis_sample_variance_is_zero_for_singleton():
    docked = torch.tensor([[[1.0, 2.0], [3.0, 5.0], [0.0, 0.0]]])
    result = FusionClassifier._moments(docked, torch.tensor([[True, True, False]]))
    torch.testing.assert_close(result, torch.tensor([[2.0, 3.5, 2.0, 4.5]]))
    singleton = FusionClassifier._moments(
        torch.tensor([[[1.0, 2.0], [0.0, 0.0], [0.0, 0.0]]]),
        torch.tensor([[True, False, False]]),
    )
    torch.testing.assert_close(singleton, torch.tensor([[1.0, 2.0, 0.0, 0.0]]))


def test_sfusion_singleton_is_original_projected_feature():
    model = FusionClassifier("sfusion", input_dim=4, hidden_size=8, dropout=0).eval()
    docked = torch.randn(2, 3, 8)
    available = torch.tensor([[True, False, False], [False, False, True]])
    docked = torch.where(available[:, :, None], docked, 0.0)
    with torch.inference_mode():
        actual = model._sfusion(docked, available)
    torch.testing.assert_close(actual, torch.stack((docked[0, 0], docked[1, 2])), rtol=0, atol=0)
    assert len(model.correlation) == 8


def test_embracement_selects_existing_coordinate_values_only():
    x = torch.tensor([[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [99.0, 99.0, 99.0]]])
    mask = torch.tensor([[True, True, False]])
    draws = FusionClassifier._embrace(x, mask, samples=200)
    assert ((draws == x[:, None, 0]) | (draws == x[:, None, 1])).all()
    assert (draws == x[:, None, 0]).any()
    assert (draws == x[:, None, 1]).any()


def test_auc_ties_and_order():
    y = np.array([0, 1, 0, 1])
    assert _auc(y, [0, 1, 0, 1]) == 1
    assert _auc(y, [1, 0, 1, 0]) == 0
    assert _auc(y, [1, 1, 1, 1]) == 0.5


@pytest.mark.parametrize("kind", ["concat_mlp", "hemis", "embracenet", "sfusion"])
def test_training_and_state_reload(kind):
    rng = np.random.default_rng(8)
    x = rng.normal(size=(24, 3, 8)).astype(np.float32)
    y = np.tile([0, 1], 12)
    config = dict(hidden_size=8, max_epochs=3, patience=2, batch_size=12)
    result = fit_fusion(kind, x, y, x, y, config, seed=11)
    assert result["history"]
    assert 1 <= result["best_epoch"] <= 3
    prediction = predict_fusion(result["model"], x)
    assert prediction.shape == (24, 7)
    assert np.isfinite(prediction).all()
    restored = FusionClassifier(**result["model"].config)
    restored.load_state_dict(result["model"].state_dict(), strict=True)
    np.testing.assert_allclose(prediction, predict_fusion(restored, x), atol=0, rtol=0)


def test_fixed_epoch_fit_does_not_access_validation_and_partial_bags():
    rng = np.random.default_rng(9)
    x = rng.normal(size=(16, 3, 8)).astype(np.float32)
    y = np.tile([0, 1], 8)
    available = np.tile([True, False, False], (16, 1))
    x[~available] = np.nan
    result = fit_fusion(
        "hemis",
        x,
        y,
        None,
        None,
        dict(hidden_size=8, fixed_epochs=2, batch_size=8),
        seed=11,
        observed_masks=available,
    )
    assert result["best_epoch"] == 2
    assert result["val_mean_missing_auc"] is None
    assert all("val_mean_missing_auc" not in row for row in result["history"])
    prediction = predict_available(result["model"], x, available)
    assert prediction.shape == (16,)
    assert np.isfinite(prediction).all()


def test_prediction_preserves_rng_and_training_state():
    model = FusionClassifier("embracenet", input_dim=8, hidden_size=8)
    x = torch.randn(5, 3, 8)
    torch.manual_seed(99)
    previous = torch.get_rng_state().clone()
    first = predict_fusion(model, x)
    second = predict_fusion(model, x)
    assert model.training
    assert torch.equal(previous, torch.get_rng_state())
    np.testing.assert_array_equal(first, second)


def test_neural_selection_resume_oof_and_locked_prediction(tmp_path):
    from medicalprohrust.experiments.data import Cohort, sha256, write_json
    from medicalprohrust.experiments.neural_runner import (
        compute_neural_oof,
        evaluate_neural_bundle,
        fit_standardizer,
        predict_neural_bundle,
        select_cohort,
        stratified_folds,
    )

    rng = np.random.default_rng(44)
    features = rng.normal(size=(40, 3, 5, 8)).astype(np.float32)
    features[30:] += 1000  # Test shift must not influence fitted train scaler.
    rows = [
        dict(
            patient_id=str(i),
            split="train" if i < 20 else "val" if i < 30 else "test",
            label=str(i % 2),
            center="synthetic",
        )
        for i in range(40)
    ]
    cohort = Cohort(features, rows, "synthetic_feature_hash", tmp_path / "features.npz")
    directory = tmp_path / "selection"
    grid = [dict(hidden_size=8, max_epochs=2, patience=2, batch_size=10)]
    result = select_cohort("hemis", cohort, directory, seeds=(11,), grid=grid)
    selection_hash = sha256(directory / "selection.json")
    repeat = select_cohort("hemis", cohort, directory, seeds=(11,), grid=grid)
    assert repeat == result
    assert sha256(directory / "selection.json") == selection_hash
    saved = torch.load(directory / "seed_11/checkpoint.pt", weights_only=True)
    expected_mean, _ = fit_standardizer(features[:20].mean(2))
    np.testing.assert_allclose(saved["scaler_mean"].numpy(), expected_mean)
    prediction = predict_neural_bundle(directory, features[30:].mean(2))
    assert prediction.shape == (1, 10, 7)
    oof = compute_neural_oof(directory, cohort=cohort)
    assert oof.shape == (1, 20, 7)
    assert np.isfinite(oof).all()
    import json

    report = json.loads((directory / "oof_report.json").read_text())
    for fold in report["folds"]:
        assert not set(fold["held_out_patient_ids"]) & set(fold["fit_patient_ids"])
    folded = stratified_folds(cohort.labels(np.arange(20)))
    np.testing.assert_array_equal(np.sort(np.concatenate(folded)), np.arange(20))
    lock = tmp_path / "pretest_lock.json"
    write_json(lock, dict(neural_bundles={"hemis": "incorrect"}, feature_sha256=cohort.source_hash))
    with pytest.raises(ValueError, match="pretest lock"):
        evaluate_neural_bundle(directory, lock, cohort=cohort)
    write_json(
        lock, dict(neural_bundles={"hemis": selection_hash}, feature_sha256=cohort.source_hash)
    )
    actual = evaluate_neural_bundle(directory, lock, cohort=cohort)
    np.testing.assert_array_equal(actual, prediction)
    with (directory / "seed_11/checkpoint.pt").open("ab") as stream:
        stream.write(b"tampered")
    with pytest.raises(ValueError, match="changed after selection"):
        predict_neural_bundle(directory, features[30:].mean(2))


def test_permanently_missing_third_modality_uses_three_unique_validation_views():
    from medicalprohrust.experiments.fusion import predict_subset_fusion

    rng = np.random.default_rng(111)
    x = rng.normal(size=(20, 3, 8)).astype("f")
    x[:, 1] = np.nan  # Permanently absent HBV, T2W+ADC only.
    y = np.tile([0, 1], 10)
    observed = np.tile([True, False, True], (len(x), 1))
    masks = [[True, False, False], [False, False, True], [True, False, True]]
    result = fit_fusion(
        "hemis",
        x,
        y,
        x,
        y,
        dict(hidden_size=8, max_epochs=2, patience=2, validation_masks=masks),
        observed_masks=observed,
    )
    p = predict_subset_fusion(result["model"], x, masks)
    assert p.shape == (20, 3)
    score = np.mean([_auc(y, p[:, i]) for i in range(2)])
    assert score == result["val_mean_missing_auc"]
    with pytest.raises(ValueError, match="unique"):
        predict_subset_fusion(result["model"], x, masks + masks)
