"""Post-test isolated CPU/RSS replay of already selected train/validation fits.

This writes supplemental efficiency measurements only. Clinical checkpoints,
selections, predictions, metrics and the global pretest lock are never replaced.
"""

import argparse
import csv
import json
import os
import platform
import resource
import subprocess
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FAMILIES = ("RAW", "GPA", "GCPA", "F1", "E1", "E3", "concat_mlp", "hemis", "embracenet", "sfusion")
NEURAL = frozenset(FAMILIES[6:])
MEMORY_LIMIT = 25_000_000_000


def rss_bytes(value, system=None):
    """resource.ru_maxrss is bytes on Darwin and KiB on Linux."""
    system = system or platform.system()
    if system not in {"Darwin", "Linux"}:
        raise ValueError("ru_maxrss units are only audited for Darwin/Linux")
    return int(value) * (1 if system == "Darwin" else 1024)


def current_rss(pid):
    """The ps RSS column is KiB on both supported operating systems."""
    result = subprocess.run(
        ["ps", "-o", "rss=", "-p", str(pid)], capture_output=True, text=True, check=False
    )
    return (
        int(result.stdout.strip()) * 1024
        if result.returncode == 0 and result.stdout.strip()
        else None
    )


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def _source_files(family):
    base = ROOT / "outputs/experiments/B"
    if family in NEURAL:
        folder = base / "neural" / family
        return folder / "selection.json", folder / "seed_11/val_pred.npy"
    folder = base / "core" / family / "seed_11"
    return folder / "selection.json", folder / "val_pred.npy"


def _identity(family, cohort):
    from medicalprohrust.experiments.data import sha256

    selection, val_prediction = _source_files(family)
    return dict(
        family=family,
        seed=11,
        cpu_threads=2,
        memory_limit_bytes=MEMORY_LIMIT,
        feature_sha256=cohort.source_hash,
        pretest_lock_sha256=sha256(ROOT / "outputs/experiments/pretest_lock.json"),
        script_sha256=sha256(Path(__file__)),
        selected_metadata_sha256=sha256(selection),
        original_validation_prediction_sha256=sha256(val_prediction),
    )


def _worker(family, destination):
    # Imports and data/model verification are deliberately inside a fresh worker.
    import numpy as np
    import torch
    from threadpoolctl import threadpool_info, threadpool_limits

    from medicalprohrust.experiments.alignment import Alignment
    from medicalprohrust.experiments.core import fit_core_bundle
    from medicalprohrust.experiments.data import load_cohort
    from medicalprohrust.experiments.fusion import fit_fusion, predict_fusion
    from medicalprohrust.experiments.metrics import mean_missing_auc
    from medicalprohrust.experiments.neural_runner import fit_standardizer, standardize
    from medicalprohrust.experiments.runner import validate_lock

    torch.set_num_threads(2)
    cohort = load_cohort()
    validate_lock(cohort)
    selection_path, prediction_path = _source_files(family)
    selected = json.loads(selection_path.read_text())
    gold = np.load(prediction_path, allow_pickle=False)
    train, validation = cohort.indices("train"), cohort.indices("val")
    if len(train) != 885 or len(validation) != 295:
        raise ValueError("Expected the fixed 885/295 development patients")
    # No original test indices, test labels, test feature slices or predictions.
    x_train = cohort.features[train].mean(axis=2)
    x_val = cohort.features[validation].mean(axis=2)
    y_train, y_val = cohort.labels(train), cohort.labels(validation)
    identity = _identity(family, cohort)
    baseline_max = rss_bytes(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    baseline_current = current_rss(os.getpid())
    started = time.monotonic()
    with threadpool_limits(limits=2):
        if family in NEURAL:
            settings = dict(selected["selected_config"])
            if settings.get("device", "cpu") != "cpu":
                raise ValueError("This audited replay requires an originally selected CPU config")
            mean, scale = fit_standardizer(x_train)
            fit = fit_fusion(
                family,
                standardize(x_train, mean, scale),
                y_train,
                standardize(x_val, mean, scale),
                y_val,
                settings,
                seed=11,
            )
            probabilities = predict_fusion(fit["model"], standardize(x_val, mean, scale))
            configuration_matches = all(
                fit["config"].get(key) == value for key, value in settings.items()
            )
            recovered = {key: fit["config"].get(key) for key in settings}
            reference_settings = settings
            epochs = fit["best_epoch"]
            phase = "single pretest-selected neural config, original validation early stopping, no hyperparameter search"
            cache_policy = "Fresh scaler and neural fit; no model/alignment/OOF cache reads"
        else:
            # The old core API also searches its frozen original C grid. Replay it
            # unchanged and explicitly verify that the pretest choice is recovered.
            # Always pass an uncached outer alignment so cached_alignment is not used.
            alignment = None
            if family in {"RAW", "GPA", "GCPA", "F1"}:
                alignment = Alignment(method="RAW" if family == "F1" else family, seed=11).fit(
                    x_train
                )
            _, probabilities, fit = fit_core_bundle(
                family,
                x_train,
                y_train,
                x_val,
                y_val,
                seed=11,
                shared_alignment=alignment,
            )
            fields = [key for key in ("selected_C", "probe_C", "stacking_C") if key in selected]
            reference_settings = {key: selected[key] for key in fields}
            recovered = {key: fit.get(key) for key in fields}
            configuration_matches = recovered == reference_settings
            epochs = None
            phase = "Original predeclared core C-grid selection+fit replay; same selected C required, no new grid"
            cache_policy = "Fresh outer Alignment.fit for RAW/GPA/GCPA/F1; E1/E3 have no alignment. E3 refits all five probe OOF folds in RAM via oof_probe_logits, with no disk fit cache"
        elapsed = time.monotonic() - started
        peak_raw = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        peak = rss_bytes(peak_raw)
        libraries = threadpool_info()
    if probabilities.shape != gold.shape or not np.isfinite(probabilities).all():
        raise ValueError("Validation probability shape/finite mismatch")
    max_difference = float(np.max(np.abs(probabilities - gold)))
    prediction_match = bool(np.allclose(probabilities, gold, rtol=1e-5, atol=1e-5))
    record = dict(
        status="measured",
        identity=identity,
        measurement_scope="POST-TEST efficiency replay only, not recovered original-run RAM and not a clinical result replacement",
        fit_scope=phase,
        cache_policy=cache_policy,
        baseline_current_rss_bytes=baseline_current,
        baseline_process_high_water_rss_bytes=baseline_max,
        isolated_process_peak_rss_bytes=peak,
        additional_high_water_above_baseline_bytes=max(0, peak - baseline_max),
        peak_scope="Fresh worker imports, feature loading, training transforms, fit and validation inference; no image encoders. Baseline load-time high water may dominate small heads.",
        fit_and_validation_inference_wall_seconds=elapsed,
        ru_maxrss_original_unit="bytes" if platform.system() == "Darwin" else "KiB",
        ru_maxrss_raw=float(peak_raw),
        platform=platform.platform(),
        python=sys.version,
        torch=torch.__version__,
        torch_threads=torch.get_num_threads(),
        threadpool_libraries=libraries,
        development_patients=dict(train=len(train), validation=len(validation)),
        test_patients_used=0,
        image_encoders_loaded=False,
        selected_settings=reference_settings,
        recovered_settings=recovered,
        selected_configuration_matches=configuration_matches,
        selected_epoch=epochs,
        validation_probability_match_rtol=1e-5,
        validation_probability_match_atol=1e-5,
        validation_probability_match=prediction_match,
        validation_probability_max_abs_difference=max_difference,
        validation_mean_missing_auroc=float(mean_missing_auc(y_val, probabilities)),
        original_validation_mean_missing_auroc=float(mean_missing_auc(y_val, gold)),
        saved_clinical_models_overwritten=False,
    )
    if not configuration_matches:
        record["status"] = "configuration_mismatch"
    if peak > MEMORY_LIMIT:
        record["status"] = "memory_limit_exceeded"
    atomic_json(destination, record)
    print(
        json.dumps(
            dict(
                family=family,
                status=record["status"],
                peak_rss_bytes=peak,
                wall_seconds=elapsed,
                validation_match=prediction_match,
            )
        ),
        flush=True,
    )
    if record["status"] != "measured":
        raise RuntimeError("Replay did not preserve the selected configuration or RSS bound")


def _run_parent(families, output, overwrite=False, timeout=900):
    from medicalprohrust.experiments.data import load_cohort, sha256
    from medicalprohrust.experiments.runner import validate_lock

    cohort = load_cohort()
    validate_lock(cohort)
    output = Path(output)
    runs = output.parent / "memory_benchmark_runs"
    runs.mkdir(parents=True, exist_ok=True)
    records = []
    for family in families:
        expected = _identity(family, cohort)
        destination = runs / f"{family}.json"
        if destination.exists() and not overwrite:
            old = json.loads(destination.read_text())
            if old.get("identity") != expected or old.get("status") != "measured":
                raise ValueError(
                    f"Stale/incomplete replay measurement {destination}; explicitly use --overwrite"
                )
            records.append(old)
            print(f"Reusing verified prior measurement: {family}", flush=True)
            continue
        environment = dict(os.environ)
        environment.update(
            {
                name: "2"
                for name in (
                    "OMP_NUM_THREADS",
                    "OPENBLAS_NUM_THREADS",
                    "MKL_NUM_THREADS",
                    "VECLIB_MAXIMUM_THREADS",
                    "NUMEXPR_NUM_THREADS",
                )
            }
        )
        environment["PYTHONHASHSEED"] = "0"
        command = [
            sys.executable,
            "-u",
            "-m",
            "scripts.benchmark_selected_memory",
            "--worker",
            family,
            "--worker-output",
            str(destination),
        ]
        start = time.monotonic()
        observed_peak = 0
        termination = None
        with (runs / f"{family}.log").open("w") as log:
            process = subprocess.Popen(
                command, cwd=ROOT, env=environment, stdout=log, stderr=subprocess.STDOUT
            )
            while process.poll() is None:
                current = current_rss(process.pid)
                observed_peak = max(observed_peak, current or 0)
                if current is not None and current > MEMORY_LIMIT:
                    termination = "RSS watchdog exceeded25 decimalGB"
                if time.monotonic() - start > timeout:
                    termination = f"Worker exceeded timeout{timeout}s"
                if termination:
                    process.terminate()
                    try:
                        process.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait()
                    break
                time.sleep(0.25)
            code = process.wait()
        if code != 0 or termination:
            raise RuntimeError(
                f"{family} replay failed, returncode={code}, reason={termination}; inspect {runs / f'{family}.log'}"
            )
        record = json.loads(destination.read_text())
        if record.get("identity") != expected or record.get("status") != "measured":
            raise ValueError("Worker result provenance or status differs from requested replay")
        record["worker_startup_and_replay_wall_seconds"] = time.monotonic() - start
        record["parent_sampled_peak_rss_bytes"] = observed_peak
        record["watchdog_poll_seconds"] = 0.25
        atomic_json(destination, record)
        records.append(record)
        print(
            f"Measured {family}: peak={record['isolated_process_peak_rss_bytes'] / 1e9:.3f} GB, fit+inference={record['fit_and_validation_inference_wall_seconds']:.2f}s",
            flush=True,
        )
    validate_lock(cohort)
    report = dict(
        status="measured_posttest_replay",
        description="Supplemental isolated process RSS from fresh CPU2 workers. Original run RAM remains unknown where it was not recorded. No clinical model/result was replaced.",
        families=list(families),
        full_registered_matrix=set(families) == set(FAMILIES),
        pretest_lock_sha256=sha256(ROOT / "outputs/experiments/pretest_lock.json"),
        script_sha256=sha256(Path(__file__)),
        rusage_unit_conversion="Darwin bytes; Linux KiB multiplied by1024",
        memory_limit_bytes=MEMORY_LIMIT,
        limit_scope="Parent samples worker RSS every0.25s and terminates above limit; final ru_maxrss is also checked. This is an RSS watchdog, not a virtual-address-space limit; OS page caches are not cleared.",
        test_outcomes_used=False,
        image_encoders_loaded=False,
        all_selected_configurations_match=all(r["selected_configuration_matches"] for r in records),
        all_validation_probabilities_match=all(r["validation_probability_match"] for r in records),
        records=records,
    )
    atomic_json(output, report)
    columns = [
        "family",
        "seed",
        "baseline_current_rss_bytes",
        "baseline_process_high_water_rss_bytes",
        "isolated_process_peak_rss_bytes",
        "additional_high_water_above_baseline_bytes",
        "fit_and_validation_inference_wall_seconds",
        "worker_startup_and_replay_wall_seconds",
        "selected_configuration_matches",
        "validation_probability_match",
        "validation_probability_max_abs_difference",
        "fit_scope",
        "cache_policy",
    ]
    target = output.with_suffix(".csv")
    temporary = target.with_suffix(".csv.tmp")
    with temporary.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for record in records:
            row = {key: record.get(key) for key in columns}
            row.update(family=record["identity"]["family"], seed=record["identity"]["seed"])
            writer.writerow(row)
    temporary.replace(target)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--families", nargs="+", choices=FAMILIES, default=list(FAMILIES))
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "outputs/experiments/results/secondary/memory_benchmark.json",
    )
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--timeout", type=float, default=900)
    parser.add_argument("--worker", choices=FAMILIES, help=argparse.SUPPRESS)
    parser.add_argument("--worker-output", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--self-check", action="store_true")
    args = parser.parse_args()
    if args.self_check:
        assert rss_bytes(123, "Darwin") == 123
        assert rss_bytes(123, "Linux") == 123 * 1024
        assert len(FAMILIES) == 10 and len(set(FAMILIES)) == 10
        print(
            "RSS units and registered10-family matrix self-check passed; no model fit or clinical artifact was accessed."
        )
        return
    if args.worker:
        if args.worker_output is None:
            parser.error("--worker requires --worker-output")
        try:
            _worker(args.worker, args.worker_output)
        except Exception:
            traceback.print_exc()
            raise
        return
    if args.timeout <= 0 or len(set(args.families)) != len(args.families):
        parser.error("Positive timeout and unique family names required")
    report = _run_parent(args.families, args.output, args.overwrite, args.timeout)
    print(
        json.dumps(
            dict(status=report["status"], families=len(report["records"]), output=str(args.output)),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
