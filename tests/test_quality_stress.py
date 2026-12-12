"""Prespecification, valid-pixel perturbation and frozen-evaluation semantics."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from medicalprohrust.experiments.data import sha256, write_json
from medicalprohrust.experiments.quality_stress import (
    CONFIG,
    ROOT,
    generate_quality_features,
    noise_seed,
    perturb_hbv,
    run_quality_stress,
)
from medicalprohrust.models import ProViCNetPreprocessor


def fixture_images():
    rng = np.random.default_rng(9)
    images = rng.normal(size=(5, 32, 32)).astype(np.float32)
    valid = np.ones(images.shape, dtype=np.uint8)
    valid[:, :8] = 0
    return images, valid


def test_zero_noise_preserves_input_and_existing_preprocessing_exactly():
    images, valid = fixture_images()
    baseline = images.copy()
    noisy, info = perturb_hbv(images, valid, 0.0, "ab" * 32)
    np.testing.assert_array_equal(noisy, baseline)
    np.testing.assert_array_equal(images, baseline)
    assert info["sigma"] == 0.0
    torch.set_num_threads(2)
    adapter = ProViCNetPreprocessor()
    a, amask = adapter.repeat_2d(images, valid)
    b, bmask = adapter.repeat_2d(noisy, valid)
    torch.testing.assert_close(a, b, atol=0, rtol=0)
    assert torch.equal(amask, bmask)


def test_noise_is_deterministic_valid_only_and_matches_prespecified_scale():
    images, valid = fixture_images()
    first, info = perturb_hbv(images, valid, 0.25, "ab" * 32)
    repeated, other = perturb_hbv(images, valid, 0.25, "ab" * 32)
    np.testing.assert_array_equal(first, repeated)
    assert info == other
    np.testing.assert_array_equal(first[valid == 0], images[valid == 0])
    expected = 0.25 * images[valid == 1].astype(np.float64).std()
    assert info["sigma"] == expected
    actual = (first - images)[valid == 1]
    assert abs(actual.std() / expected - 1) < 0.05
    assert abs(actual.mean()) < expected * 0.05
    sentinel = images.copy()
    sentinel[valid == 0] = 1e9
    changed, changed_info = perturb_hbv(sentinel, valid, 0.25, "ab" * 32)
    assert changed_info["sigma"] == expected
    np.testing.assert_array_equal(changed[valid == 1], first[valid == 1])
    assert noise_seed("ab" * 32, 0.1, 20261031) != noise_seed("ab" * 32, 0.25, 20261031)
    assert noise_seed("ab" * 32, 0.1, 20261031) != noise_seed("cd" * 32, 0.1, 20261031)


def test_noise_rejects_invalid_sources():
    images, valid = fixture_images()
    with pytest.raises(ValueError, match="alpha"):
        perturb_hbv(images, valid, -1, "ab" * 32)
    with pytest.raises(ValueError, match="nonempty"):
        perturb_hbv(images, np.zeros_like(valid), 0.1, "ab" * 32)
    invalid = valid.astype(float)
    invalid[0, 0, 0] = 0.5
    with pytest.raises(ValueError, match="binary"):
        perturb_hbv(images, invalid, 0.1, "ab" * 32)


def test_invalid_global_lock_blocks_generation_before_reading_images(tmp_path, monkeypatch):
    import medicalprohrust.experiments.runner as runner

    def reject(cohort):
        raise ValueError("sentinel invalid global lock")

    monkeypatch.setattr(runner, "validate_lock", reject)
    with pytest.raises(ValueError, match="sentinel invalid"):
        run_quality_stress(SimpleNamespace(), tmp_path)
    with pytest.raises(ValueError, match="sentinel invalid"):
        generate_quality_features(SimpleNamespace(), {}, tmp_path)
    assert not list(tmp_path.iterdir())


def test_summary_reports_observed_point_effect_not_bootstrap_mean(tmp_path, monkeypatch):
    import medicalprohrust.experiments.quality_stress as quality
    import medicalprohrust.experiments.runner as runner

    y = np.array([0, 0, 1, 1])
    cohort = SimpleNamespace(
        source_hash="fixture",
        indices=lambda split: np.arange(4),
        labels=lambda indices: y[indices],
        rows=[dict(patient_id=str(i), center="fixture") for i in range(4)],
    )
    config = dict(noise_std_fractions=[0.0, 0.1, 0.25, 0.5], bootstrap_repeats=3, bootstrap_seed=11)
    protocol = dict(config=config)
    write_json(tmp_path / "protocol.json", protocol)
    lock = dict(
        package_code_sha256={str(CONFIG.relative_to(ROOT)): "fixture"},
        quality_protocol_sha256=sha256(tmp_path / "protocol.json"),
        thresholds={"GPA": {"raw": [0.5]}},
    )
    monkeypatch.setattr(runner, "validate_lock", lambda cohort: lock)
    monkeypatch.setattr(quality, "protocol_definition", lambda cohort: protocol)
    monkeypatch.setattr(quality, "sha256", lambda path: lock["quality_protocol_sha256"])
    monkeypatch.setattr(quality, "bootstrap_counts", lambda *args: np.ones((3, 4)))
    paths = {}
    for alpha in config["noise_std_fractions"]:
        path = tmp_path / f"fixture_features_{alpha}.npz"
        data = np.zeros((4, 3, 5, 384), dtype=np.float32)
        data[:, 1] = alpha
        np.savez_compressed(path, features=data, patient_ids=np.array(["0", "1", "2", "3"]))
        paths[alpha] = path
    monkeypatch.setattr(quality, "generate_quality_features", lambda *args: paths)

    def predict(x, lock):
        alpha = float(x[0, 1, 0])
        base = np.array([0.1, 0.4, 0.3, 0.8])
        p = np.repeat(base[:, None], 7, axis=1)
        if alpha > 0:
            p[:, [1, 3, 5, 6]] = (1 - base)[:, None]
        return {"GPA": dict(predictions=p[None], calibrated=np.empty(0), seeds=np.array([11]))}

    monkeypatch.setattr(quality, "_predict_models", predict)
    counter = iter([0.1, 0.9, 0.9, 0.9])

    def fake_bootstrap(y, p, counts):
        value = next(counter)
        return dict(
            mean_missing_auroc=np.full(3, value),
            full_auroc=np.full(3, value),
            subset_auroc=np.full((3, 7), value),
            subset_auprc=np.full((3, 7), value),
        )

    monkeypatch.setattr(quality, "bootstrap_predictions", fake_bootstrap)
    summary = run_quality_stress(cohort, tmp_path)
    assert summary[0]["mean_missing_auroc"] == 0.75
    assert summary[1]["mean_missing_auroc"] == 0.5
    assert summary[1]["delta_vs_clean"] == -0.25
    assert summary[1]["delta_ci_low"] == pytest.approx(
        0.8
    )  # Deliberately biased test distribution.
