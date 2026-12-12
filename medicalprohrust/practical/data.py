"""Label-safe identity, metadata joining and nested calibration sampling.

Only data/provenance is prepared here: no classifier fitting or evaluation.
The original signed experiments package is not edited by this campaign.
"""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from medicalprohrust.experiments.data import ROOT, load_cohort, read_csv, sha256, write_json

DEFAULT_CONFIG = ROOT / "configs/practical_experiments.json"
ENDPOINT_THRESHOLDS = {"isup_ge1": 1, "isup_ge2": 2, "isup_ge3": 3}


def _hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def join_task_labels(rows, marksheet):
    """Join exact patient AND study; missing/duplicate/invalid grades are errors."""
    lookup = {}
    for row in marksheet:
        key = (str(row["patient_id"]), str(row["study_id"]))
        if key in lookup:
            raise ValueError("Duplicate patient/study key in clinical marksheet")
        lookup[key] = row
    selected = []
    for row in rows:
        key = (str(row["patient_id"]), str(row["study_id"]))
        if key not in lookup:
            raise ValueError(f"No exact patient/study ISUP match for {key}")
        try:
            grade = int(lookup[key]["case_ISUP"])
        except (ValueError, KeyError, TypeError) as exc:
            raise ValueError("Invalid/missing case_ISUP") from exc
        if not 0 <= grade <= 5:
            raise ValueError("case_ISUP must be in0..5")
        selected.append(grade)
    isup = np.asarray(selected, dtype=np.int8)
    labels = {
        key: (isup >= threshold).astype(np.uint8) for key, threshold in ENDPOINT_THRESHOLDS.items()
    }
    original = np.array([int(row["label"]) for row in rows])
    if not np.array_equal(labels["isup_ge2"], original):
        raise ValueError("ISUP>=2 differs from the original fixed patient diagnosis")
    for values in labels.values():
        values.setflags(write=False)
    isup.setflags(write=False)
    return labels, isup


def make_development_split(rows, source_patients=600, split_seed=20261111):
    """Membership depends only on fixed row order/split, never diagnosis or center."""
    if len({row["patient_id"] for row in rows}) != len(rows):
        raise ValueError("Duplicate patients")
    if any(row["split"] not in {"train", "val", "test"} for row in rows):
        raise ValueError("Unknown split")
    train = np.flatnonzero([row["split"] == "train" for row in rows])
    if not 0 < source_patients < len(train):
        raise ValueError("Source size must leave a nonempty anchor pool")
    order = np.random.default_rng(split_seed).permutation(train)
    result = {
        "source": np.sort(order[:source_patients]),
        "anchor_pool": np.sort(order[source_patients:]),
        "validation": np.flatnonzero([row["split"] == "val" for row in rows]),
        "test": np.flatnonzero([row["split"] == "test" for row in rows]),
    }
    if len(set(np.concatenate(list(result.values())))) != len(rows):
        raise ValueError("Partition overlap or missing rows")
    for indices in result.values():
        indices.setflags(write=False)
    return result


def acquisition_budget(n, old_sequences_per_patient):
    if n < 1 or old_sequences_per_patient not in (1, 2):
        raise ValueError("Positive n and one/two old sequences required")
    return {
        "paired_patients": int(n),
        "new_sequence_acquisitions": int(n),
        "old_sequence_acquisitions": int(n * old_sequences_per_patient),
        "total_sequence_acquisitions": int(n * (1 + old_sequences_per_patient)),
        "incremental_new_if_old_already_exists": int(n),
    }


@dataclass
class PracticalData:
    cohort: object
    source_indices: np.ndarray
    anchor_pool_indices: np.ndarray
    val_indices: np.ndarray
    test_indices: np.ndarray
    labels: dict
    case_isup: np.ndarray
    config: dict
    config_path: Path
    artifact_paths: dict
    artifact_hashes: dict
    fingerprint: str

    def anchor_indices(self, n, repeat_seed):
        if n not in self.config["anchor_budgets"] or repeat_seed not in self.config["repeat_seeds"]:
            raise ValueError("Unregistered anchor budget or repeat seed")
        if n > len(self.anchor_pool_indices):
            raise ValueError("Anchor budget exceeds pool")
        result = np.random.default_rng(repeat_seed).permutation(self.anchor_pool_indices)[:n]
        result.setflags(write=False)
        return result

    def anchor_old_sequence_assignments(self, n, repeat_seed, heldout):
        if heldout not in (0, 1, 2):
            raise ValueError("Heldout sequence must be0,1,2")
        self.anchor_indices(n, repeat_seed)
        old = [index for index in range(3) if index != heldout]
        result = np.asarray(old, dtype=int)[np.arange(n) % 2]
        result.setflags(write=False)
        return result

    def identity_payload(self):
        identities = {
            name: [self.cohort.rows[i]["patient_id"] for i in indices]
            for name, indices in [
                ("source", self.source_indices),
                ("anchor_pool", self.anchor_pool_indices),
                ("validation", self.val_indices),
                ("test", self.test_indices),
            ]
        }
        label_hashes = {
            key: hashlib.sha256(np.ascontiguousarray(values).tobytes()).hexdigest()
            for key, values in self.labels.items()
        }
        return dict(
            cohort_rows=[
                {key: row[key] for key in ("patient_id", "study_id", "split", "center", "label")}
                for row in self.cohort.rows
            ],
            artifact_hashes=self.artifact_hashes,
            partition_patient_ids=identities,
            endpoint_label_sha256=label_hashes,
            config=self.config,
        )


def build_practical_data(features_dir=None, config_path=None):
    """Verify old frozen inputs, then prepare the separate exploratory campaign."""
    from medicalprohrust.experiments.runner import validate_lock

    config_path = Path(config_path or DEFAULT_CONFIG).resolve()
    config = json.loads(config_path.read_text())
    expected = {key: spec["threshold"] for key, spec in config["endpoints"].items()}
    if expected != ENDPOINT_THRESHOLDS:
        raise ValueError("Endpoint definitions differ from fixed threshold tasks")
    cohort = load_cohort(features_dir or ROOT / config["features_directory"])
    validate_lock(cohort)
    metadata_path = ROOT / config["clinical_metadata"]
    commit_path = ROOT / config["clinical_metadata_commit_file"]
    if json.loads(commit_path.read_text())["sha"] != config["clinical_metadata_commit"]:
        raise ValueError("Clinical metadata release commit changed")
    labels, isup = join_task_labels(cohort.rows, read_csv(metadata_path))
    partition = make_development_split(
        cohort.rows, config["partition"]["source_patients"], config["partition"]["split_seed"]
    )
    expected_sizes = {
        "source": config["partition"]["source_patients"],
        "anchor_pool": config["partition"]["anchor_pool_patients"],
        "validation": config["partition"]["validation_patients"],
        "test": config["partition"]["test_patients"],
    }
    if {key: len(values) for key, values in partition.items()} != expected_sizes:
        raise ValueError("Actual partition sizes differ from registered protocol")
    paths = {
        "config": config_path,
        "features": cohort.feature_path,
        "feature_index": cohort.feature_path.parent / "index.csv",
        "feature_verification": cohort.feature_path.parent / "verification_report.json",
        "clinical_metadata": metadata_path,
        "clinical_commit": commit_path,
        "patient_manifest": ROOT / "data/processed/picai/patients.csv",
        "original_lock": ROOT / config["original_lock"],
        "data_module": Path(__file__).resolve(),
    }
    hashes = {key: sha256(path) for key, path in paths.items()}
    data = PracticalData(
        cohort,
        partition["source"],
        partition["anchor_pool"],
        partition["validation"],
        partition["test"],
        labels,
        isup,
        config,
        config_path,
        paths,
        hashes,
        "",
    )
    data.fingerprint = _hash(data.identity_payload())
    return data


def validate_data_identity(data):
    """Detect metadata/feature/config/label/split mutation before stage resume."""
    for key, path in data.artifact_paths.items():
        if sha256(path) != data.artifact_hashes[key]:
            raise ValueError(f"Practical input changed: {key}")
    if _hash(data.identity_payload()) != data.fingerprint:
        raise ValueError("Practical labels/splits/config mutated")
    return data.fingerprint


def write_data_protocol(data, output_dir=None):
    """Persist IDs and accounting only; neither fit nor evaluate any model."""
    validate_data_identity(data)
    base = (ROOT / "outputs/practical_experiments").absolute()
    destination = Path(output_dir or base).absolute()
    if base.resolve() != base or not destination.resolve().is_relative_to(base):
        raise ValueError("Data protocol outputs must remain inside the new practical campaign")
    target = destination / "data_protocol.json"
    if target.is_symlink() or target.with_suffix(".json.tmp").is_symlink():
        raise ValueError("Symlink output forbidden")
    protocol = dict(
        fingerprint=data.fingerprint,
        artifact_hashes=data.artifact_hashes,
        config_path=str(data.config_path),
        partition_patient_ids=data.identity_payload()["partition_patient_ids"],
        endpoints=data.config["endpoints"],
        original_test_already_examined=True,
        labels_used_for_partition_or_anchor_sampling=False,
        training_or_test_evaluation_performed=False,
    )
    protocol["endpoint_counts"] = {
        task: {
            name: dict(patients=len(indices), positives=int(values[indices].sum()))
            for name, indices in [
                ("source", data.source_indices),
                ("anchor_pool", data.anchor_pool_indices),
                ("validation", data.val_indices),
                ("test", data.test_indices),
            ]
        }
        for task, values in data.labels.items()
    }
    protocol["anchors"] = [
        dict(
            repeat_seed=seed,
            n=n,
            patient_ids=[data.cohort.rows[i]["patient_id"] for i in data.anchor_indices(n, seed)],
            mixed_old_assignments_by_heldout={
                str(heldout): data.anchor_old_sequence_assignments(n, seed, heldout).tolist()
                for heldout in range(3)
            },
            acquisition_counts=dict(
                complete=acquisition_budget(n, 2), mixed=acquisition_budget(n, 1)
            ),
        )
        for seed in data.config["repeat_seeds"]
        for n in data.config["anchor_budgets"]
    ]
    write_json(target, protocol)
    return protocol
