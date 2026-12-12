from pathlib import Path

import numpy as np
import pytest

from medicalprohrust.experiments.data import Cohort
from medicalprohrust.experiments.metrics import binary_metrics
from scripts.reconcile_metric_precision import reconcile_rows


def fixture():
    y = np.array([0, 1, 0, 1, 0, 1])
    p = np.array([0.1, 0.4, 0.2, 0.8, 0.9, 0.7], dtype=np.float32)
    rows = [
        dict(patient_id=str(i), label=str(v), split="test", center="a") for i, v in enumerate(y)
    ]
    c = Cohort(np.zeros((6, 3, 5, 2), dtype=np.float32), rows, "synthetic", Path("none"))
    values = [
        dict(
            patient_id=str(i),
            y_true=str(v),
            p=str(float(score)),
            method="GCCA",
            source="0",
            target="1",
            seed="11",
        )
        for i, (v, score) in enumerate(zip(y, p, strict=True))
    ]
    metrics = [dict(method="GCCA", source="0", target="1", seed="11", **binary_metrics(y, p, 0.3))]
    selection = {("GCCA", 0, 1, 11): {"source_threshold": 0.3}}
    return c, values, metrics, selection, y, p


def test_loss_recomputed_in_consumer_precision_without_changing_ranks_or_inputs():
    c, values, metrics, selection, y, p = fixture()
    untouched = [dict(v) for v in values]
    rows, changes = reconcile_rows(values, metrics, c, selection)
    assert values == untouched
    actual = binary_metrics(y, p.astype(np.float64), 0.3)
    for key in ["auroc", "auprc", "sensitivity", "specificity", "threshold"]:
        assert rows[0][key] == metrics[0][key]
    assert rows[0]["brier"] == actual["brier"]
    assert rows[0]["log_loss"] == actual["log_loss"]
    assert all(abs(row["difference"]) < 1e-6 for row in changes)


def test_precision_repair_cannot_hide_changed_rank_or_threshold():
    c, values, metrics, selection, _, _ = fixture()
    metrics[0]["auroc"] = 0.01
    with pytest.raises(ValueError, match="ranking"):
        reconcile_rows(values, metrics, c, selection)
    c, values, metrics, selection, _, _ = fixture()
    metrics[0]["threshold"] = 0.4
    with pytest.raises(ValueError, match="Threshold"):
        reconcile_rows(values, metrics, c, selection)


def test_precision_repair_rejects_duplicate_or_changed_labels():
    c, values, metrics, selection, _, _ = fixture()
    with pytest.raises(ValueError, match="Duplicate"):
        reconcile_rows([*values, values[0]], metrics, c, selection)
    values[0]["y_true"] = "1"
    with pytest.raises(ValueError, match="diagnosis"):
        reconcile_rows(values, metrics, c, selection)


def test_small_unrelated_loss_error_cannot_be_disguised_as_precision():
    c, values, metrics, selection, _, _ = fixture()
    metrics[0]["brier"] += 5e-7
    with pytest.raises(ValueError, match="float32 arithmetic"):
        reconcile_rows(values, metrics, c, selection)
