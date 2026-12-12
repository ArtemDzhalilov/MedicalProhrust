import copy
import json
from pathlib import Path

import numpy as np
import pytest

from medicalprohrust.experiments.core import compute_core_oof, core_fingerprint, run_core_selection
from medicalprohrust.experiments.data import Cohort
from medicalprohrust.experiments.runner import prepare_calibrator, verify_calibrator


def cohort_fixture():
    rng = np.random.default_rng(2)
    x = rng.normal(size=(40, 3, 5, 4)).astype(np.float32)
    rows = [
        dict(
            patient_id=str(i),
            study_id=str(i),
            split="train" if i < 30 else "val",
            center="a",
            label=str(i % 2),
        )
        for i in range(40)
    ]
    return Cohort(x, rows, "synthetic_feature_identity", Path("synthetic"))


def test_core_resume_and_oof_reject_tampering(tmp_path):
    cohort = cohort_fixture()
    run_core_selection(cohort, tmp_path, methods=["RAW"], seeds=(11,))
    folder = tmp_path / "RAW/seed_11"
    predictions = compute_core_oof(cohort, folder)
    assert predictions.shape == (30, 7)
    np.save(folder / "oof_pred.npy", np.zeros((1, 1)))
    with pytest.raises(ValueError, match="OOF cache"):
        compute_core_oof(cohort, folder)
    (folder / "bundle.joblib").write_bytes(b"BROKEN")
    with pytest.raises(ValueError, match="artifact"):
        run_core_selection(cohort, tmp_path, methods=["RAW"], seeds=(11,))


def test_cohort_label_or_split_changes_fingerprint():
    a = cohort_fixture()
    b = copy.deepcopy(a)
    b.rows[0]["label"] = "1"
    assert core_fingerprint(a) != core_fingerprint(b)
    b = copy.deepcopy(a)
    b.rows[0]["split"] = "val"
    assert core_fingerprint(a) != core_fingerprint(b)


def test_calibration_checkpoint_is_bound_to_cohort_and_selection(tmp_path):
    cohort = cohort_fixture()
    selected = tmp_path / "selection.json"
    selected.write_text(json.dumps({"synthetic": True}))
    y = cohort.labels(cohort.indices("train"))
    p = np.tile(np.linspace(0.1, 0.9, len(y))[:, None], (1, 7))
    prepare_calibrator(tmp_path, cohort, y, p, selected)
    verify_calibrator(tmp_path, cohort, selected)
    (tmp_path / "calibration.joblib").write_bytes(b"BROKEN")
    with pytest.raises(ValueError, match="checksum"):
        verify_calibrator(tmp_path, cohort, selected)
