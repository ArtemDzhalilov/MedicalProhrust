"""Exact study labels, label-independent partitions and nested acquisition budgets."""

from types import SimpleNamespace

import numpy as np
import pytest

from medicalprohrust.practical import data as practical


def rows():
    return [
        dict(
            patient_id=f"p{i}",
            study_id=f"s{i}",
            split="train" if i < 10 else "val" if i < 12 else "test",
            label=str(i % 2),
            center="A" if i % 2 else "B",
        )
        for i in range(14)
    ]


def fake_data(tmp_path):
    cohort = SimpleNamespace(rows=rows())
    split = practical.make_development_split(cohort.rows, 6, 20261111)
    labels = {
        name: np.array([i % 2 for i in range(14)], np.uint8)
        for name in practical.ENDPOINT_THRESHOLDS
    }
    source = tmp_path / "source.txt"
    source.write_text("original")
    config = {
        "anchor_budgets": [1, 2, 3],
        "repeat_seeds": [11, 12],
        "endpoints": {
            name: dict(threshold=threshold)
            for name, threshold in practical.ENDPOINT_THRESHOLDS.items()
        },
    }
    result = practical.PracticalData(
        cohort,
        split["source"],
        split["anchor_pool"],
        split["validation"],
        split["test"],
        labels,
        np.array([i % 2 for i in range(14)]),
        config,
        tmp_path / "config.json",
        {"source": source},
        {"source": practical.sha256(source)},
        "",
    )
    result.fingerprint = practical._hash(result.identity_payload())
    return result


def test_exact_patient_and_study_join_does_not_take_later_diagnosis():
    selected = [
        dict(patient_id="p", study_id="early", label="0"),
        dict(patient_id="q", study_id="same", label="1"),
    ]
    marks = [
        dict(patient_id="p", study_id="late", case_ISUP="5"),
        dict(patient_id="p", study_id="early", case_ISUP="1"),
        dict(patient_id="q", study_id="same", case_ISUP="3"),
    ]
    labels, isup = practical.join_task_labels(selected, marks)
    np.testing.assert_array_equal(isup, [1, 3])
    np.testing.assert_array_equal(labels["isup_ge1"], [1, 1])
    np.testing.assert_array_equal(labels["isup_ge2"], [0, 1])
    np.testing.assert_array_equal(labels["isup_ge3"], [0, 1])
    with pytest.raises(ValueError):
        labels["isup_ge2"][0] = 1


@pytest.mark.parametrize(
    "problem", ["duplicate", "missing_study", "invalid_grade", "different_original_label"]
)
def test_bad_clinical_links_are_rejected(problem):
    selected = [dict(patient_id="p", study_id="s", label="0")]
    marks = [dict(patient_id="p", study_id="s", case_ISUP="0")]
    if problem == "duplicate":
        marks += marks[:1]
    elif problem == "missing_study":
        marks[0]["study_id"] = "other"
    elif problem == "invalid_grade":
        marks[0]["case_ISUP"] = ""
    else:
        marks[0]["case_ISUP"] = "2"
    with pytest.raises(ValueError):
        practical.join_task_labels(selected, marks)


def test_source_anchor_split_is_disjoint_and_independent_of_labels_centers():
    original = rows()
    changed = [dict(row, label=str(1 - int(row["label"])), center="arbitrary") for row in original]
    a = practical.make_development_split(original, 6, 20261111)
    b = practical.make_development_split(changed, 6, 20261111)
    for key in a:
        np.testing.assert_array_equal(a[key], b[key])
    assert [len(a[key]) for key in ("source", "anchor_pool", "validation", "test")] == [6, 4, 2, 2]
    assert set(a["source"]) | set(a["anchor_pool"]) == set(range(10))
    assert not set(a["source"]) & set(a["anchor_pool"])
    assert len(set(np.concatenate(list(a.values())))) == 14


def test_nested_anchor_prefixes_and_balanced_old_assignments(tmp_path):
    data = fake_data(tmp_path)
    assert practical.validate_data_identity(data) == data.fingerprint
    for seed in data.config["repeat_seeds"]:
        a = data.anchor_indices(1, seed)
        b = data.anchor_indices(3, seed)
        np.testing.assert_array_equal(a, b[:1])
        assert set(b) <= set(data.anchor_pool_indices)
        for heldout in range(3):
            assignments = data.anchor_old_sequence_assignments(3, seed, heldout)
            assert heldout not in assignments
            assert sorted(np.unique(assignments, return_counts=True)[1]) == [1, 2]
            np.testing.assert_array_equal(
                data.anchor_old_sequence_assignments(1, seed, heldout), assignments[:1]
            )
    with pytest.raises(ValueError):
        data.anchor_indices(4, 11)
    with pytest.raises(ValueError):
        data.anchor_indices(1, 999)


def test_scan_counts_distinguish_total_and_incremental():
    mixed = practical.acquisition_budget(20, 1)
    complete = practical.acquisition_budget(20, 2)
    assert mixed["total_sequence_acquisitions"] == 40
    assert complete["total_sequence_acquisitions"] == 60
    assert mixed["incremental_new_if_old_already_exists"] == 20


@pytest.mark.parametrize("mutation", ["file", "label_array", "cohort_center", "source_split"])
def test_resume_identity_catches_input_mutations(tmp_path, mutation):
    data = fake_data(tmp_path)
    if mutation == "file":
        data.artifact_paths["source"].write_text("changed")
    elif mutation == "label_array":
        data.labels["isup_ge1"] = 1 - data.labels["isup_ge1"]
    elif mutation == "cohort_center":
        data.cohort.rows[0]["center"] = "changed"
    else:
        data.source_indices = data.source_indices[::-1]
    with pytest.raises(ValueError):
        practical.validate_data_identity(data)


def test_protocol_writer_cannot_replace_original_experiment_files(tmp_path, monkeypatch):
    data = fake_data(tmp_path)
    monkeypatch.setattr(practical, "ROOT", tmp_path)
    with pytest.raises(ValueError):
        practical.write_data_protocol(data, tmp_path / "outputs/experiments")
    output = tmp_path / "outputs/practical_experiments"
    protocol = practical.write_data_protocol(data, output)
    assert (output / "data_protocol.json").exists()
    assert protocol["training_or_test_evaluation_performed"] is False
    assert len(protocol["anchors"]) == 6
