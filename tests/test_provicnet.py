"""Input integrity, strict loading, and parity with the pinned upstream encoder."""

from pathlib import Path

import numpy as np
import pytest
import torch
from provicnet_reference import PositionReference

from medicalprohrust.models import ProViCNetEncoder, ProViCNetPreprocessor
from medicalprohrust.models.provicnet import DEFAULT_WEIGHTS_DIR


@pytest.fixture(scope="module")
def preprocessor():
    return ProViCNetPreprocessor()


@pytest.fixture(scope="module")
def encoder():
    if not (DEFAULT_WEIGHTS_DIR / "T2_best.pth").exists():
        pytest.skip("Download pinned checkpoints to run local integration tests")
    previous = torch.get_num_threads()
    torch.set_num_threads(4)
    model = ProViCNetEncoder("t2w")
    yield model
    torch.set_num_threads(previous)


@pytest.mark.parametrize("dtype", [np.bool_, np.uint8])
def test_normalization_uses_only_geometric_support(preprocessor, dtype):
    image = np.arange(32, dtype=np.float32).reshape(2, 4, 4)
    valid = np.ones_like(image, dtype=dtype)
    valid[:, 0] = 0
    altered = image.copy()
    altered[:, 0] = 1e9
    original, masks = preprocessor.repeat_2d(image, valid)
    changed, _ = preprocessor.repeat_2d(altered, valid)
    torch.testing.assert_close(original, changed)
    assert original.shape == (2, 3, 448, 448)
    assert masks.shape == (2, 448, 448)
    assert masks.dtype == torch.bool
    torch.testing.assert_close(original[:, 0], original[:, 1])
    torch.testing.assert_close(original[:, 1], original[:, 2])


@pytest.mark.parametrize("case", ["constant", "nan", "empty_mask", "nonbinary"])
def test_invalid_inputs_rejected(preprocessor, case):
    image = np.arange(16, dtype=np.float32).reshape(1, 4, 4)
    valid = np.ones_like(image)
    if case == "constant":
        image[:] = 1
    elif case == "nan":
        image[0, 0, 0] = np.nan
    elif case == "empty_mask":
        valid[:] = 0
    else:
        valid[0, 0, 0] = 0.5
    with pytest.raises(ValueError):
        preprocessor.repeat_2d(image, valid)


def test_native_triplets_require_consecutive_indices(preprocessor):
    image = np.arange(48, dtype=np.float32).reshape(1, 3, 4, 4)
    with pytest.raises(ValueError, match="nonconsecutive"):
        preprocessor.consecutive_triplets(image, slice_indices=[[3, 9, 15]])
    with pytest.raises(ValueError, match="integers"):
        preprocessor.consecutive_triplets(image, slice_indices=[[0, 1, 2.5]])
    prepared, valid = preprocessor.consecutive_triplets(image, slice_indices=[[8, 9, 10]])
    assert prepared.shape == (1, 3, 448, 448)
    assert valid.all()
    assert not torch.equal(prepared[:, 0], prepared[:, 1])


def test_checkpoint_mismatch_and_missing_are_not_downloaded(tmp_path):
    path = tmp_path / "wrong.pth"
    path.write_bytes(b"not the pinned checkpoint")
    with pytest.raises(ValueError, match="SHA256"):
        ProViCNetEncoder("adc", checkpoint=path)
    with pytest.raises(FileNotFoundError, match="download_provicnet"):
        ProViCNetEncoder("adc", checkpoint=tmp_path / "absent.pth")


def test_encoder_keys_are_strict(encoder, monkeypatch):
    state = dict(encoder.state_dict())
    del state["axis_pos.weight"]
    monkeypatch.setattr(torch, "load", lambda *args, **kwargs: state)
    with pytest.raises(RuntimeError, match="Missing key"):
        ProViCNetEncoder("t2w", checkpoint=encoder.checkpoint_path)


def test_axial_features_match_pinned_upstream(encoder, preprocessor):
    reference = PositionReference()
    reference.backbone = encoder.backbone
    reference.axis_pos = encoder.axis_pos
    reference.axis_max = encoder.axis_max
    reference.additional_layers = 2
    image = np.arange(256, dtype=np.float32).reshape(1, 16, 16)
    images, valid = preprocessor.repeat_2d(image)
    positions = torch.tensor([[9.0, 32.0]])
    with torch.inference_mode():
        expected = reference.forward_features_pos(images, positions)
        actual = encoder.forward_features(images, positions)
        for key in actual:
            torch.testing.assert_close(actual[key], expected[key], rtol=0, atol=0)
        pooled = encoder(images, positions, valid=valid)
        torch.testing.assert_close(pooled, actual["x_norm_patchtokens"].mean(1))
        without_positions = encoder.forward_tokens(images)
    assert without_positions.shape == (1, 1024, 384)
    assert not torch.equal(without_positions, actual["x_norm_patchtokens"])
    encoder.train()
    assert not encoder.training
    assert not any(p.requires_grad for p in encoder.parameters())


def test_sparse_mode_and_positions_are_explicit(encoder):
    image = torch.zeros(1, 3, 448, 448)
    with pytest.raises(ValueError, match="index"):
        encoder(image, positions=[[32, 32]])
    with pytest.raises(ValueError, match="explicit"):
        encoder.encode_slices(torch.zeros(5, 16, 16), mode="native")


def test_patient_features_depend_on_images_not_labels(encoder, tmp_path):
    patient = (
        Path(__file__).resolve().parents[1] / "data/processed/picai/patients/10000_1000000.npz"
    )
    if not patient.exists():
        pytest.skip("Local compact PI-CAI data not available")
    with np.load(patient, allow_pickle=False) as data:
        images, valid = data["images"], data["valid"]
    synthetic = tmp_path / "arbitrary_name.npz"
    np.savez_compressed(synthetic, images=images, valid=valid, diagnosis=np.array(999))
    features = encoder.encode_patient(
        patient, mode="repeat_2d", use_positions=False, return_slices=True
    )
    altered = encoder.encode_patient(synthetic, mode="repeat_2d", use_positions=False)
    torch.testing.assert_close(features.mean(0), altered)
    assert features.shape == (5, 384)
    assert features.isfinite().all()
