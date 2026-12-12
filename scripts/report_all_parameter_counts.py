"""Read-only, post-test stored-state ledger for all472 locked selected pipelines.

No fitting, inference, clinical metric calculation or model replacement occurs.
Stored map entries are not independent degrees of freedom. Image encoders and
training-only teachers discarded from deployed bundles are excluded.
"""

import argparse
import csv
import json
import tempfile
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "outputs/experiments/results/secondary"
NAMES = {"all_pipeline_parameter_counts.csv", "all_pipeline_parameter_counts.json"}
EXPECTED = {"B_core": 30, "B_neural": 20, "C": 66, "extensions": 356}
MAPS = {"maps_", "rotations_", "map_", "canonical_from_", "canonical_to_", "pca_"}
STATS = {
    "mean_",
    "scale_",
    "mean_from_",
    "mean_to_",
    "scale_from_",
    "scale_to_",
    "means",
    "scales",
    "scaler_mean",
    "scaler_scale",
}


def report_path(name, base=OUTPUT):
    if name not in NAMES:
        raise ValueError("Only the fixed supplemental ledger filenames are allowed")
    base = Path(base).absolute()
    target = base / name
    if (
        base.resolve() != base
        or target.is_symlink()
        or target.with_suffix(target.suffix + ".tmp").is_symlink()
    ):
        raise ValueError("Symlink escapes are forbidden for ledger outputs")
    return target


def count_state(model):
    """Deduplicate object/parameter references inside one stored pipeline only."""
    import numpy as np
    import torch
    from sklearn.linear_model import LogisticRegression

    counts = dict(
        nn_parameter_elements_stored=0,
        nn_parameter_elements_requires_grad=0,
        nn_buffer_elements=0,
        logistic_coefficient_elements=0,
        logistic_intercept_elements=0,
        stored_map_scalar_entries=0,
        preprocessing_stat_scalar_entries=0,
        fusion_weight_scalar_entries=0,
        other_stored_numeric_array_entries=0,
    )
    seen = set()
    parameters = set()
    details = []

    def array(value, path, category):
        if id(value) in seen:
            return
        seen.add(id(value))
        if isinstance(value, (list, tuple)):
            for i, item in enumerate(value):
                array(item, f"{path}[{i}]", category)
        elif isinstance(value, np.ndarray) or torch.is_tensor(value):
            size = int(value.size) if isinstance(value, np.ndarray) else value.numel()
            counts[category] += size
            details.append(
                dict(path=path, category=category, shape=list(value.shape), elements=size)
            )
        elif value is not None:
            raise TypeError(f"Unexpected non-array state at {path}")

    def visit(value, path="pipeline", category=None):
        if category is not None:
            array(value, path, category)
            return
        if id(value) in seen:
            return
        if isinstance(value, torch.nn.Module):
            seen.add(id(value))
            for name, parameter in value.named_parameters():
                if id(parameter) in parameters:
                    continue
                parameters.add(id(parameter))
                seen.add(id(parameter))
                counts["nn_parameter_elements_stored"] += parameter.numel()
                if parameter.requires_grad:
                    counts["nn_parameter_elements_requires_grad"] += parameter.numel()
            for name, buffer in value.named_buffers():
                array(buffer, path + "." + name, "nn_buffer_elements")
            return
        if isinstance(value, LogisticRegression):
            seen.add(id(value))
            array(value.coef_, path + ".coef_", "logistic_coefficient_elements")
            array(value.intercept_, path + ".intercept_", "logistic_intercept_elements")
            return
        if isinstance(value, np.ndarray) or torch.is_tensor(value):
            array(value, path, "other_stored_numeric_array_entries")
            return
        seen.add(id(value))
        if isinstance(value, (list, tuple)):
            for i, item in enumerate(value):
                visit(item, f"{path}[{i}]")
        elif isinstance(value, dict):
            for name, item in value.items():
                visit(item, path + "." + str(name))
        elif hasattr(value, "__dict__"):
            for name, item in vars(value).items():
                kind = (
                    "stored_map_scalar_entries"
                    if name in MAPS
                    else "preprocessing_stat_scalar_entries"
                    if name in STATS or name == "scaler" and isinstance(item, tuple)
                    else "fusion_weight_scalar_entries"
                    if name == "weights" and isinstance(item, np.ndarray)
                    else None
                )
                visit(item, path + "." + name, kind)

    visit(model)
    counts["logistic_parameter_elements"] = (
        counts["logistic_coefficient_elements"] + counts["logistic_intercept_elements"]
    )
    counts["nn_parameter_elements_frozen_or_inactive"] = (
        counts["nn_parameter_elements_stored"] - counts["nn_parameter_elements_requires_grad"]
    )
    return counts, details


def self_check():
    import numpy as np
    import torch
    from sklearn.linear_model import LogisticRegression

    layer = torch.nn.Linear(4, 2)
    linear = LogisticRegression()
    linear.coef_ = np.ones((1, 4))
    linear.intercept_ = np.ones(1)
    model = SimpleNamespace(
        head=layer,
        again=layer,
        linear=linear,
        duplicate=linear,
        alignment=SimpleNamespace(rotations_=np.zeros((2, 3, 3))),
        scaler=(np.zeros((2, 3)), np.ones((2, 3))),
    )
    counts, _ = count_state(model)
    assert counts["nn_parameter_elements_stored"] == 10
    assert counts["nn_parameter_elements_requires_grad"] == 10
    assert (
        counts["logistic_coefficient_elements"] == 4 and counts["logistic_intercept_elements"] == 1
    )
    assert (
        counts["stored_map_scalar_entries"] == 18
        and counts["preprocessing_stat_scalar_entries"] == 12
    )
    layer.requires_grad_(False)
    assert count_state(model)[0]["nn_parameter_elements_frozen_or_inactive"] == 10
    try:
        report_path("../pretest_lock.json")
    except ValueError:
        pass
    else:
        raise AssertionError("Protected path was accepted")
    with tempfile.TemporaryDirectory() as directory:
        base = Path(directory) / "allowed"
        base.mkdir()
        target = base / "all_pipeline_parameter_counts.csv"
        target.symlink_to(Path(directory) / "protected")
        try:
            report_path(target.name, base)
        except ValueError:
            pass
        else:
            raise AssertionError("Symlink escape was accepted")
    print(
        "PASS: exact NN/LR/map/stat counts, shared-reference deduplication, frozen flags, protected path and symlink checks; no clinical artifacts read."
    )


def run():
    import joblib
    import torch

    from medicalprohrust.experiments.data import load_cohort, sha256, write_json
    from medicalprohrust.experiments.neural_runner import _load_model
    from medicalprohrust.experiments.runner import OUTPUT as EXPERIMENTS
    from medicalprohrust.experiments.runner import validate_lock

    # Both output paths are fixed and checked before touching model files.
    csv_path = report_path("all_pipeline_parameter_counts.csv")
    json_path = report_path("all_pipeline_parameter_counts.json")
    script_sha = sha256(Path(__file__))
    review_path = ROOT / "docs/parameter_ledger_review.json"
    review = json.loads(review_path.read_text())
    if (
        review.get("status") != "PASS"
        or review.get("parameter_ledger_max_score", 10) > 3
        or review.get("reviewed_sha256", {}).get("scripts/report_all_parameter_counts.py")
        != script_sha
    ):
        raise ValueError("Independent review does not approve this exact ledger source")
    torch.set_num_threads(2)
    cohort = load_cohort()
    validate_lock(cohort)
    records = []
    trace = {}
    checks = []
    tasks = []
    for section, pattern in [
        ("B_core", "B/core/*/seed_*/selection.json"),
        ("C", "C/*/*_to_*/seed_*/selection.json"),
        ("extensions", "extensions/*/*/seed_*/selection.json"),
    ]:
        for metadata in sorted(EXPERIMENTS.glob(pattern)):
            info = json.loads(metadata.read_text())
            tasks.append((section, metadata.parent, metadata, info))
    for metadata in sorted((EXPERIMENTS / "B/neural").glob("*/seed_*/fit.json")):
        info = json.loads(metadata.read_text())
        tasks.append(("B_neural", metadata.parent, metadata, info))
    actual = dict(Counter(section for section, *_ in tasks))
    if actual != EXPECTED:
        raise ValueError(f"Incomplete selected pipeline matrix: {actual}")
    for section, folder, metadata, info in tasks:
        if section == "B_neural":
            model, mean, scale = _load_model(folder)
            loaded = SimpleNamespace(head=model, scaler=(mean, scale))
            checkpoint = folder / "checkpoint.pt"
            method = info["model_config"]["kind"]
        else:
            checkpoint = folder / "bundle.joblib"
            loaded = joblib.load(checkpoint)
            method = info["method"]
        counts, details = count_state(loaded)
        if (
            section == "B_neural"
            and counts["nn_parameter_elements_stored"] != info["parameter_count"]
        ):
            raise ValueError("NN count differs from original selected fit metadata")
        identity = str(folder.relative_to(EXPERIMENTS))
        records.append(
            dict(
                pipeline_id=identity,
                section=section,
                method=method,
                seed=info["seed"],
                object_type=type(loaded).__name__,
                metadata_sha256=sha256(metadata),
                source_checkpoint=str(checkpoint.relative_to(ROOT)),
                source_checkpoint_sha256=sha256(checkpoint),
                **counts,
            )
        )
        trace[identity] = details
        if identity in {"B/core/RAW/seed_11", "B/core/GCPA/seed_11", "C/cca/0_to_1/seed_11"}:
            direct = sum(
                module.coef_.size + module.intercept_.size
                for module in [getattr(loaded.head, "model", loaded.head)]
                if hasattr(module, "coef_")
            )
            assert direct == counts["logistic_parameter_elements"]
            corrector = getattr(getattr(loaded, "alignment", None), "corrector_", None)
            if corrector is not None:
                assert (
                    sum(p.numel() for p in corrector.parameters())
                    == counts["nn_parameter_elements_stored"]
                )
            checks.append(
                dict(pipeline_id=identity, direct_linear_parameter_count=int(direct), passed=True)
            )
    validate_lock(cohort)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    temporary = csv_path.with_suffix(".csv.tmp")
    with temporary.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    temporary.replace(csv_path)
    report = dict(
        status="derived_read_only_posttest_ledger",
        pipelines=len(records),
        section_counts=actual,
        script_sha256=script_sha,
        review_sha256=sha256(review_path),
        pretest_lock_sha256=sha256(EXPERIMENTS / "pretest_lock.json"),
        csv_sha256=sha256(csv_path),
        fitted_new_models=False,
        clinical_outcomes_used=False,
        original_selected_artifacts_modified=False,
        scope="Stored selected/deployed pipeline objects only, image encoders and discarded training teachers excluded. Counts are per pipeline, not summed independent models across shared files.",
        parameter_semantics="NN stored parameter count and current requires_grad flags are separate. Mean-MIL inactive frozen attention parameters remain stored. Map/PCA/CCA scalar entries, including identity or unused stored maps, are not independent degrees of freedom. Normalization statistics are separate. Logistic coef/intercept counts exclude classes_/diagnostics.",
        direct_manual_checks=checks,
        records=records,
        array_state_trace=trace,
    )
    write_json(json_path, report)
    print(
        json.dumps(
            dict(
                status=report["status"],
                pipelines=len(records),
                section_counts=actual,
                output=str(csv_path),
            ),
            indent=2,
        )
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-check", action="store_true")
    args = parser.parse_args()
    if args.self_check:
        self_check()
    else:
        run()


if __name__ == "__main__":
    main()
