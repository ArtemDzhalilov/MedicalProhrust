"""Secondary uncertainty preserves patient/seed blocks and subset semantics."""

import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from medicalprohrust.experiments.secondary_reports import (
    assemble_predictions,
    report_secondary,
    summarize_predictions,
    validate_subsets,
)


def test_seed_metrics_are_averaged_not_seed_predictions():
    y = np.array([0, 0, 1, 1])
    p = np.array([[[0.1], [0.2], [0.8], [0.9]], [[0.7], [0.6], [0.2], [0.1]]])
    summary, detail, boot = summarize_predictions(y, p, ["a"] * 4, ["t2w"], repeats=128)
    assert summary["primary_auroc"] == 0.5
    assert roc_auc_score(y, p.mean(0)[:, 0]) == 1
    assert summary["primary_metric"] == "single_input_auroc"
    assert summary["mean_missing_auroc"] is None
    assert summary["primary_seed_sd"] == pytest.approx(np.std([1, 0], ddof=1))
    assert detail[0]["auroc"] == 0.5
    np.testing.assert_allclose(boot["primary_auroc"], 0.5)


def test_two_space_missing_mean_excludes_full_state():
    y = np.array([0, 0, 1, 1])
    perfect = np.array([0.1, 0.2, 0.8, 0.9])
    p = np.stack([perfect, 1 - perfect, perfect], 1)[None]
    summary, _, boot = summarize_predictions(y, p, ["a"] * 4, ["t2w", "adc", "t2w+adc"], repeats=64)
    assert summary["mean_missing_auroc"] == 0.5
    assert summary["full_auroc"] == 1
    assert summary["macro_auroc"] == pytest.approx(2 / 3)
    np.testing.assert_allclose(boot["primary_auroc"], 0.5)


def test_tied_predictions_have_correct_auc_ap_and_intervals():
    y = np.array([0, 0, 1, 1])
    p = np.full((1, 4, 1), 0.5)
    summary, detail, boot = summarize_predictions(y, p, ["a"] * 4, ["hbv"], repeats=64)
    assert summary["primary_auroc_ci_low"] == 0.5
    assert summary["primary_auroc_ci_high"] == 0.5
    assert detail[0]["auprc"] == 0.5
    assert detail[0]["brier"] == 0.25
    np.testing.assert_allclose(boot["subset_auprc"], 0.5)


def test_same_patient_counts_are_shared_across_states():
    y = np.array([0, 0, 1, 1])
    score = np.array([0.1, 0.7, 0.3, 0.9])
    p = np.repeat(score[None, :, None], 3, axis=2)
    summary, _, boot = summarize_predictions(y, p, ["a"] * 4, ["t2w", "adc", "t2w+adc"], repeats=64)
    np.testing.assert_array_equal(boot["subset_auroc"][:, 0], boot["subset_auroc"][:, 1])
    np.testing.assert_array_equal(boot["subset_auroc"][:, 0], boot["subset_auroc"][:, 2])
    assert summary["primary_auroc"] == 0.75


def test_subset_layout_rejects_wrong_full_state_or_incomplete_sets():
    assert validate_subsets(["t2w", "adc", "t2w+adc"]) == 2
    with pytest.raises(ValueError, match="last"):
        validate_subsets(["t2w+adc", "t2w", "adc"])
    with pytest.raises(ValueError):
        validate_subsets(["t2w", "adc", "hbv"])
    with pytest.raises(ValueError):
        validate_subsets(["t2w", "t2w", "t2w+adc"])


def test_prediction_csv_is_reordered_and_missing_duplicates_rejected():
    rows = [
        dict(patient_id="b", seed="23", available_set="adc", y_true="1", p=".8"),
        dict(patient_id="a", seed="23", available_set="adc", y_true="0", p=".2"),
    ]
    p, seeds = assemble_predictions(rows, ["a", "b"], ["adc"], [0, 1])
    assert seeds == [23]
    np.testing.assert_array_equal(p, np.array([[[0.2], [0.8]]]))
    with pytest.raises(ValueError, match="Duplicate"):
        assemble_predictions(rows + rows[:1], ["a", "b"], ["adc"], [0, 1])
    with pytest.raises(ValueError, match="Missing"):
        assemble_predictions(rows[:1], ["a", "b"], ["adc"], [0, 1])
    with pytest.raises(ValueError, match="label"):
        assemble_predictions(rows, ["a", "b"], ["adc"], [1, 0])


def test_reporting_validates_global_lock_before_test_access(monkeypatch):
    from medicalprohrust.experiments import runner

    class ForbiddenCohort:
        def labels(self, *args):
            raise AssertionError("Labels must not be read before lock")

    def reject_lock(cohort):
        raise RuntimeError("No valid pretest lock")

    monkeypatch.setattr(runner, "validate_lock", reject_lock)
    with pytest.raises(RuntimeError, match="pretest lock"):
        report_secondary(ForbiddenCohort())


def test_extension_csv_must_match_patient_array():
    from medicalprohrust.experiments.secondary_reports import validate_extension_rows

    info = dict(method="GPA", seed=11, evaluation_patient_ids=["a", "b"], subset_names=["t2w"])
    records = {"toy": (info, np.array([[0.2], [0.8]]))}
    rows = [
        dict(
            experiment="toy",
            method="GPA",
            seed=11,
            patient_id=patient,
            available_set="t2w",
            y_true=label,
            p=probability,
        )
        for patient, label, probability in [("a", 0, 0.2), ("b", 1, 0.8)]
    ]
    validate_extension_rows(rows, records, {"a": 0, "b": 1})
    with pytest.raises(ValueError, match="probability"):
        validate_extension_rows([dict(rows[0], p=0.3), rows[1]], records, {"a": 0, "b": 1})
    with pytest.raises(ValueError, match="missing"):
        validate_extension_rows(rows[:1], records, {"a": 0, "b": 1})


def test_extension_file_layout_end_to_end_on_synthetic_data(tmp_path):
    import json

    from medicalprohrust.experiments.data import Cohort, sha256, write_csv
    from medicalprohrust.experiments.metrics import binary_metrics
    from medicalprohrust.experiments.secondary_reports import _extension_reports

    ids = ["a", "b", "c", "d"]
    y = np.array([0, 0, 1, 1])
    cohort = Cohort(
        np.zeros((4, 3, 5, 384), np.float32),
        [
            dict(patient_id=patient, label=str(label), center="x", split="test")
            for patient, label in zip(ids, y, strict=True)
        ],
        "toy",
        tmp_path / "features.npz",
    )
    names = ["t2w", "adc", "t2w+adc"]
    perfect = np.array([0.1, 0.2, 0.8, 0.9])
    p = np.stack([perfect, 1 - perfect, perfect], 1)
    folder = tmp_path / "extensions/toy/GPA/seed_11"
    folder.mkdir(parents=True)
    info = dict(
        id="toy/GPA/seed_11",
        directory=str(folder),
        method="GPA",
        seed=11,
        evaluation_patient_ids=ids,
        train_patient_ids=[],
        val_patient_ids=[],
        subset_names=names,
        threshold=0.5,
        scenario=dict(
            id="toy",
            group="budget",
            alignment_pairs=50,
            corruption=0,
            pca_dim=None,
            heldout_center=None,
            source_only=False,
        ),
    )
    (folder / "selection.json").write_text(json.dumps(info))
    np.save(folder / "test_pred.npy", p)
    lock_path = tmp_path / "pretest_lock.json"
    lock_path.write_text("{}")
    root = tmp_path / "extensions"
    (root / "selection_index.json").write_text(json.dumps(dict(records=[info])))
    (root / "evaluation_report.json").write_text(
        json.dumps(dict(pretest_lock_sha256=sha256(lock_path)))
    )
    write_csv(
        root / "metrics.csv",
        [
            dict(experiment=info["id"], available_set=name, **binary_metrics(y, p[:, j], 0.5))
            for j, name in enumerate(names)
        ],
    )
    write_csv(
        root / "predictions.csv",
        [
            dict(
                experiment=info["id"],
                method="GPA",
                seed=11,
                patient_id=patient,
                available_set=name,
                y_true=int(y[i]),
                p=float(p[i, j]),
            )
            for j, name in enumerate(names)
            for i, patient in enumerate(ids)
        ],
    )
    lock = dict(extension_bundles={info["id"]: sha256(folder / "selection.json")})
    summaries, subsets, distributions, hashes = _extension_reports(cohort, tmp_path, lock, 16)
    assert len(summaries) == 1 and len(subsets) == 3
    assert summaries[0]["primary_auroc"] == 0.5
    assert summaries[0]["full_auroc"] == 1
    assert distributions["extension__toy__GPA__subset_auroc"].shape == (16, 3)
    assert "extensions/predictions.csv" in hashes


def test_parameter_counts_do_not_duplicate_shared_module():
    from types import SimpleNamespace

    import torch

    from medicalprohrust.experiments.secondary_reports import _numeric_state_counts

    layer = torch.nn.Linear(4, 1)
    linear = SimpleNamespace(coef_=np.ones((1, 4)), intercept_=np.ones(1))
    model = SimpleNamespace(head=layer, again=layer, linear=linear, duplicate=linear)
    counts = _numeric_state_counts(model)
    assert counts["torch_parameter_elements"] == 5
    assert counts["linear_coefficient_elements"] == 5


class SyntheticCachedPredictor:
    def __init__(self):
        import torch

        self.head = torch.nn.Linear(3, 1)

    def predict(self, x):
        return np.full((len(x), 7), 0.5)


def test_cost_report_distinguishes_unknown_memory_and_cached_head_latency(tmp_path, monkeypatch):
    import json

    import joblib

    from medicalprohrust.experiments import secondary_reports
    from medicalprohrust.experiments.data import Cohort

    monkeypatch.setattr(secondary_reports, "ROOT", tmp_path)
    directory = tmp_path / "outputs/experiments"
    folder = directory / "B/core/RAW/seed_11"
    folder.mkdir(parents=True)
    (tmp_path / "data").mkdir()
    joblib.dump(SyntheticCachedPredictor(), folder / "bundle.joblib")
    (folder / "selection.json").write_text(
        json.dumps(dict(method="RAW", seed=11, training_seconds=0.125))
    )
    cohort = Cohort(
        np.ones((4, 3, 5, 3), np.float32),
        [dict(patient_id=str(i), split="train", label=str(i % 2), center="a") for i in range(4)],
        "synthetic",
        tmp_path / "features.npz",
    )
    output = directory / "results/secondary"
    output.mkdir(parents=True)
    report = secondary_reports._cost_report(cohort, directory, output, benchmark=True)
    assert report["recorded_fit_seconds_sum"] == 0.125
    assert report["cached_head_latency"][0]["patients"] == 4
    assert "encoders excluded" in report["cached_head_latency"][0]["scope"]
    assert report["cached_head_latency"][0]["seconds"] >= 0
    from medicalprohrust.experiments.data import read_csv

    row = read_csv(output / "cost_fits.csv")[0]
    assert row["memory_scope"] == "not recorded"
    assert row["process_cumulative_peak_rss_bytes"] == ""
    assert int(row["torch_parameter_elements"]) == 4
