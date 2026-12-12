import numpy as np

from medicalprohrust.experiments.core import fit_core_bundle, fit_transfer, refit_bundle


def test_core_pipeline_roundtrip_and_missing_input_invariance():
    rng = np.random.default_rng(42)
    x = rng.normal(size=(70, 3, 6))
    y = (x[:, 0, 0] > 0).astype(int)
    for method in ["RAW", "GPA", "GPA_UNIT", "F1", "E1", "E2", "E3", "O"]:
        bundle, p, info = fit_core_bundle(method, x[:50], y[:50], x[50:], y[50:])
        assert p.shape == (20, 7) and np.isfinite(p).all()
        changed = x[50:].copy()
        changed[:, 1:] = 10000
        np.testing.assert_allclose(bundle.predict(changed)[:, 0], p[:, 0], atol=1e-7)
        fixed = refit_bundle(bundle, x[:50], y[:50])
        assert fixed.predict(x[50:]).shape == (20, 7)
        assert info["validation_mean_missing_auroc"] >= 0


def test_transfer_head_selection_and_prediction_use_source_and_target_separately():
    rng = np.random.default_rng(4)
    latent = rng.normal(size=(60, 5))
    x = np.stack([latent, latent * 2 + 0.2, latent * 3 - 3], axis=1)
    y = (latent[:, 0] > 0).astype(int)
    for method in ["RAW", "GPA", "procrustes", "ridge", "cca"]:
        bundle, info = fit_transfer(method, 0, 1, x[:40], y[:40], x[40:], y[40:])
        assert info["target_diagnoses_used_for_selection"] is False
        predicted = bundle.predict(x[40:])
        altered = x[40:].copy()
        altered[:, 0] = np.nan
        altered[:, 2] = 1e20
        np.testing.assert_allclose(bundle.predict(altered), predicted)
