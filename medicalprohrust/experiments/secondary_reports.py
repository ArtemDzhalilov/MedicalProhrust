"""Locked secondary evaluation reports from existing patient predictions only.

No fitting or model selection is performed. Stochastic fits are summarized by
averaging their metrics, never by turning seeds into an extra score ensemble.
"""

import csv
from collections import defaultdict
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import torch

from .data import ROOT, read_csv, sha256, write_csv, write_json
from .metrics import (
    binary_metrics,
    bootstrap_counts,
    confidence_interval,
    validate_probabilities,
    weighted_rank_metrics,
)

SEQUENCE_NAMES = ("t2w", "hbv", "adc")


def validate_subsets(names):
    """Require all nonempty subsets, ordered with the complete state last."""
    from itertools import combinations

    if len(names) not in (1, 3, 7) or len(set(names)) != len(names):
        raise ValueError("Expected one, three, or seven unique subset names")
    sets = [frozenset(name.split("+")) for name in names]
    universe = frozenset.union(*sets)
    if not universe <= set(SEQUENCE_NAMES) or sets[-1] != universe:
        raise ValueError("Complete available set must be last")
    expected = {
        frozenset(items)
        for size in range(1, len(universe) + 1)
        for items in combinations(universe, size)
    }
    if set(sets) != expected:
        raise ValueError("Available sets do not cover all nonempty combinations")
    return len(names) - 1 if len(names) > 1 else 1


def summarize_predictions(
    y, predictions, centers, names, *, thresholds=None, repeats=5000, counts=None
):
    """Pure statistics helper for [seeds, patients, available states].

    For two-space experiments K=3, the missing-state mean uses the FIRST TWO
    singleton states, never a seven-state hard-coded index. K=1 is a scalar task,
    and is not described as a missing-modality benchmark.
    """
    missing_count = validate_subsets(names)
    y, predictions = validate_probabilities(y, np.asarray(predictions).transpose(1, 0, 2))
    p = predictions.transpose(1, 0, 2)
    if p.ndim != 3 or p.shape[1:] != (len(y), len(names)) or not len(p):
        raise ValueError("Expected [seeds,patients,states] predictions")
    centers = np.asarray(centers)
    if centers.shape != y.shape:
        raise ValueError("Expected one center per patient")
    thresholds = np.full(len(p), 0.5) if thresholds is None else np.asarray(thresholds, float)
    if thresholds.shape != (len(p),) or not np.isfinite(thresholds).all():
        raise ValueError("Expected one finite locked threshold per seed")
    counts = bootstrap_counts(y, centers, repeats) if counts is None else np.asarray(counts)
    if counts.ndim != 2 or counts.shape[1] != len(y) or (counts < 0).any():
        raise ValueError("Invalid patient bootstrap counts")
    if np.any(counts @ y <= 0) or np.any(counts @ (1 - y) <= 0):
        raise ValueError("Every bootstrap replicate requires both classes")
    auc, ap = np.zeros((len(counts), len(names))), np.zeros((len(counts), len(names)))
    point = []
    brier, loss = np.zeros((len(y), len(names))), np.zeros((len(y), len(names)))
    for seed, values in enumerate(p):
        rows = []
        for j in range(len(names)):
            a, b = weighted_rank_metrics(y, values[:, j], counts)
            auc[:, j] += a / len(p)
            ap[:, j] += b / len(p)
            rows.append(binary_metrics(y, values[:, j], thresholds[seed]))
        point.append(rows)
        brier += (values - y[:, None]) ** 2 / len(p)
        clipped = np.clip(values, 1e-7, 1 - 1e-7)
        loss += -(y[:, None] * np.log(clipped) + (1 - y[:, None]) * np.log(1 - clipped)) / len(p)
    brier_boot = counts @ brier / counts.sum(1, keepdims=True)
    loss_boot = counts @ loss / counts.sum(1, keepdims=True)
    point_auc = np.array([[r["auroc"] for r in rows] for rows in point])
    point_ap = np.array([[r["auprc"] for r in rows] for rows in point])
    primary = point_auc[:, :missing_count].mean(1)
    primary_boot = auc[:, :missing_count].mean(1)
    result = {
        "patients": len(y),
        "seeds": len(p),
        "available_states": len(names),
        "primary_metric": "single_input_auroc" if len(names) == 1 else "mean_missing_auroc",
        "primary_auroc": float(primary.mean()),
        "primary_seed_sd": float(primary.std(ddof=1)) if len(p) > 1 else 0.0,
        "primary_auroc_ci_low": confidence_interval(primary_boot)[0],
        "primary_auroc_ci_high": confidence_interval(primary_boot)[1],
        "mean_missing_auroc": float(primary.mean()) if len(names) > 1 else None,
        "mean_missing_auprc": float(point_ap[:, :missing_count].mean()) if len(names) > 1 else None,
        "full_auroc": float(point_auc[:, -1].mean()),
        "full_auroc_ci_low": confidence_interval(auc[:, -1])[0],
        "full_auroc_ci_high": confidence_interval(auc[:, -1])[1],
        "macro_auroc": float(point_auc.mean()),
        "worst_subset_auroc": float(point_auc.mean(0).min()),
    }
    subsets = []
    for j, name in enumerate(names):
        row = {"available_set": name}
        for metric in ["auroc", "auprc", "brier", "log_loss", "sensitivity", "specificity"]:
            row[metric] = float(np.mean([rows[j][metric] for rows in point]))
        for metric, values in [
            ("auroc", auc),
            ("auprc", ap),
            ("brier", brier_boot),
            ("log_loss", loss_boot),
        ]:
            ci = confidence_interval(values[:, j])
            row[metric + "_ci_low"], row[metric + "_ci_high"] = ci
        subsets.append(row)
    return result, subsets, {"subset_auroc": auc, "subset_auprc": ap, "primary_auroc": primary_boot}


def assemble_predictions(rows, patient_ids, names, labels):
    """Align CSV predictions to fixed IDs and reject duplicate/missing/foreign rows."""
    ids = list(patient_ids)
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate expected patient IDs")
    lookup = {patient: i for i, patient in enumerate(ids)}
    name_lookup = {name: i for i, name in enumerate(names)}
    seeds = sorted({int(row["seed"]) for row in rows})
    if not seeds:
        raise ValueError("No prediction seeds")
    seed_lookup = {seed: i for i, seed in enumerate(seeds)}
    p = np.full((len(seeds), len(ids), len(names)), np.nan)
    for row in rows:
        if row["patient_id"] not in lookup or row["available_set"] not in name_lookup:
            raise ValueError("Prediction patient/state differs from fixed evaluation set")
        i, j, k = (
            seed_lookup[int(row["seed"])],
            lookup[row["patient_id"]],
            name_lookup[row["available_set"]],
        )
        if np.isfinite(p[i, j, k]):
            raise ValueError("Duplicate patient/state/seed prediction")
        if int(row["y_true"]) != int(labels[j]):
            raise ValueError("Prediction label differs from fixed cohort")
        p[i, j, k] = float(row["p"])
    if not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError("Missing or invalid patient/state/seed prediction")
    return p, seeds


def _check_metrics(y, values, names, stored, threshold):
    """Check prediction results agree with the independently saved evaluator rows."""
    lookup = {r["available_set"]: r for r in stored}
    if len(stored) != len(names) or len(lookup) != len(names) or set(lookup) != set(names):
        raise ValueError("Saved metric rows do not match available states")
    for j, name in enumerate(names):
        actual = binary_metrics(y, values[:, j], threshold)
        for field in ["auroc", "auprc", "brier", "log_loss", "sensitivity", "specificity"]:
            if not np.isclose(actual[field], float(lookup[name][field]), rtol=0, atol=1e-10):
                raise ValueError(f"Saved predictions/metric mismatch for {name}/{field}")


def _sequence_name(value):
    text = str(value)
    if text in ("0", "1", "2"):
        return SEQUENCE_NAMES[int(text)]
    if text not in SEQUENCE_NAMES:
        raise ValueError("Invalid transfer sequence")
    return text


def _transfer_reports(cohort, directory, repeats):
    results = directory / "results"
    predictions = read_csv(results / "transfer_predictions.csv")
    metrics = read_csv(results / "transfer_metrics.csv")
    test = cohort.indices("test")
    ids = [cohort.rows[i]["patient_id"] for i in test]
    y = cohort.labels(test)
    centers = np.array([cohort.rows[i]["center"] for i in test])
    grouped = defaultdict(list)
    metric_lookup = {}
    for row in predictions:
        grouped[(row["method"], str(row["source"]), str(row["target"]))].append(row)
    for row in metrics:
        key = (row["method"], str(row["source"]), str(row["target"]), int(row["seed"]))
        if key in metric_lookup:
            raise ValueError("Duplicate transfer metric record")
        metric_lookup[key] = row
    expected = set()
    for path in (directory / "C").glob("*/*_to_*/seed_*/selection.json"):
        import json

        info = json.loads(path.read_text())
        expected.add((info["method"], str(info["source"]), str(info["target"]), int(info["seed"])))
    actual = {
        (method, source, target, int(row["seed"]))
        for (method, source, target), rows in grouped.items()
        for row in rows
    }
    if actual != expected or set(metric_lookup) != expected:
        raise ValueError(
            "Transfer results do not cover exactly the selected method/direction/seed matrix"
        )
    counts = bootstrap_counts(y, centers, repeats)
    summaries, details, distributions = [], [], {}
    for (method, source, target), rows in sorted(grouped.items()):
        name = _sequence_name(target)
        rows = [dict(row, available_set=name) for row in rows]
        values, seeds = assemble_predictions(rows, ids, [name], y)
        thresholds = [
            float(metric_lookup[(method, source, target, seed)]["threshold"]) for seed in seeds
        ]
        for k, seed in enumerate(seeds):
            stored = dict(metric_lookup[(method, source, target, seed)], available_set=name)
            _check_metrics(y, values[k], [name], [stored], thresholds[k])
        summary, subset, boot = summarize_predictions(
            y, values, centers, [name], thresholds=thresholds, counts=counts
        )
        base = dict(
            experiment="C",
            group="transfer",
            scenario=f"{source}_to_{target}",
            method=method,
            source=_sequence_name(source),
            target=name,
        )
        summary["primary_metric"] = "target_auroc"
        summary["validation_source_auroc"] = float(
            np.mean(
                [
                    float(metric_lookup[(method, source, target, seed)]["validation_source_auroc"])
                    for seed in seeds
                ]
            )
        )
        summaries.append({**base, **summary})
        details.extend({**base, **r} for r in subset)
        for key, array in boot.items():
            distributions[f"C__{method}__{source}_to_{target}__{key}"] = array
    return summaries, details, distributions


def validate_extension_rows(rows, records, labels_by_id):
    """Verify the evaluator CSV and saved arrays agree for every patient/state."""
    lookups = {}
    seen = {}
    for identity, (info, values) in records.items():
        lookups[identity] = (
            {patient: i for i, patient in enumerate(info["evaluation_patient_ids"])},
            {name: i for i, name in enumerate(info["subset_names"])},
        )
        seen[identity] = np.zeros(values.shape, dtype=bool)
    for row in rows:
        identity = row["experiment"]
        if identity not in records:
            raise ValueError("CSV includes an unknown extension experiment")
        info, values = records[identity]
        patient_lookup, state_lookup = lookups[identity]
        patient, name = row["patient_id"], row["available_set"]
        if patient not in patient_lookup or name not in state_lookup:
            raise ValueError("CSV extension patient/state differs from selected record")
        if row["method"] != info["method"] or int(row["seed"]) != int(info["seed"]):
            raise ValueError("CSV extension method/seed differs from selected record")
        i, j = patient_lookup[patient], state_lookup[name]
        if seen[identity][i, j]:
            raise ValueError("Duplicate extension CSV patient/state record")
        if int(row["y_true"]) != int(labels_by_id[patient]):
            raise ValueError("Extension CSV label differs from cohort")
        if not np.isclose(float(row["p"]), values[i, j], rtol=0, atol=1e-15):
            raise ValueError("Extension CSV probability differs from saved patient array")
        seen[identity][i, j] = True
    if any(not array.all() for array in seen.values()):
        raise ValueError("Extension CSV is missing patient/state rows")


def _extension_reports(cohort, directory, lock, repeats):
    import json

    root = directory / "extensions"
    index = json.loads((root / "selection_index.json").read_text())
    if len({item["id"] for item in index["records"]}) != len(index["records"]):
        raise ValueError("Duplicate extension selection IDs")
    evaluation = json.loads((root / "evaluation_report.json").read_text())
    if evaluation["pretest_lock_sha256"] != sha256(directory / "pretest_lock.json"):
        raise ValueError("Extension results belong to another lock")
    stored_metrics = defaultdict(list)
    for row in read_csv(root / "metrics.csv"):
        stored_metrics[row["experiment"]].append(row)
    groups = defaultdict(list)
    input_hashes = {}
    record_arrays = {}
    for info in index["records"]:
        folder = Path(info["directory"])
        if lock.get("extension_bundles", {}).get(info["id"]) != sha256(folder / "selection.json"):
            raise ValueError("Extension selection is not bound by the global lock")
        if json.loads((folder / "selection.json").read_text()) != info:
            raise ValueError("Extension index differs from selected record")
        path = folder / "test_pred.npy"
        input_hashes[str(path.relative_to(directory))] = sha256(path)
        values = np.load(path, allow_pickle=False)
        groups[(info["scenario"]["id"], info["method"])].append((info, values))
        record_arrays[info["id"]] = (info, values)
    if set(stored_metrics) != {r["id"] for r in index["records"]}:
        raise ValueError("Extension metrics do not cover exactly the selected experiments")
    with (root / "predictions.csv").open(newline="") as stream:
        validate_extension_rows(
            csv.DictReader(stream),
            record_arrays,
            {row["patient_id"]: row["label"] for row in cohort.rows},
        )
    input_hashes["extensions/predictions.csv"] = sha256(root / "predictions.csv")
    row_lookup = {row["patient_id"]: i for i, row in enumerate(cohort.rows)}
    summaries, details, distributions = [], [], {}
    counts_cache = {}
    for (scenario_id, method), entries in sorted(groups.items()):
        entries = sorted(entries, key=lambda pair: int(pair[0]["seed"]))
        first = entries[0][0]
        ids = first["evaluation_patient_ids"]
        names = first["subset_names"]
        validate_subsets(names)
        if len(ids) != len(set(ids)) or any(patient not in row_lookup for patient in ids):
            raise ValueError("Invalid extension evaluation patient IDs")
        indices = np.array([row_lookup[patient] for patient in ids])
        y = cohort.labels(indices)
        centers = np.array([cohort.rows[i]["center"] for i in indices])
        values, thresholds = [], []
        for info, p in entries:
            if info["evaluation_patient_ids"] != ids or info["subset_names"] != names:
                raise ValueError("Seeds use different extension patients or states")
            if set(ids) & (set(info["train_patient_ids"]) | set(info["val_patient_ids"])):
                raise ValueError("Extension evaluation overlaps its development cohort")
            if p.shape != (len(ids), len(names)):
                raise ValueError("Incorrect extension patient/state matrix")
            _check_metrics(y, p, names, stored_metrics[info["id"]], info["threshold"])
            values.append(p)
            thresholds.append(info["threshold"])
        key = tuple(ids)
        if key not in counts_cache:
            counts_cache[key] = bootstrap_counts(y, centers, repeats)
        summary, subset, boot = summarize_predictions(
            y, np.stack(values), centers, names, thresholds=thresholds, counts=counts_cache[key]
        )
        scenario = first["scenario"]
        base = dict(
            experiment="extension",
            scenario=scenario_id,
            group=scenario["group"],
            method=method,
            alignment_pairs=scenario["alignment_pairs"],
            corruption=scenario["corruption"],
            pca_dimension=scenario["pca_dim"] or 384,
            heldout_center=scenario["heldout_center"],
            source_only=scenario["source_only"],
        )
        summaries.append({**base, **summary})
        details.extend({**base, **r} for r in subset)
        for metric, array in boot.items():
            distributions[f"extension__{scenario_id}__{method}__{metric}"] = array
    return summaries, details, distributions, input_hashes


def _numeric_state_counts(model):
    """Count stored elements; fitted matrices are not independent degrees of freedom."""
    seen = set()
    params = set()
    result = dict(torch_parameter_elements=0, linear_coefficient_elements=0, numpy_state_elements=0)

    def visit(value):
        if id(value) in seen:
            return
        seen.add(id(value))
        if isinstance(value, torch.nn.Module):
            for parameter in value.parameters():
                if id(parameter) not in params:
                    params.add(id(parameter))
                    result["torch_parameter_elements"] += parameter.numel()
            return
        if isinstance(value, np.ndarray):
            result["numpy_state_elements"] += value.size
            return
        if isinstance(value, (list, tuple, dict)):
            for item in value.values() if isinstance(value, dict) else value:
                visit(item)
        elif hasattr(value, "__dict__"):
            if hasattr(value, "coef_"):
                result["linear_coefficient_elements"] += (
                    np.asarray(value.coef_).size + np.asarray(getattr(value, "intercept_", [])).size
                )
            for name, item in vars(value).items():
                if name not in ("coef_", "intercept_"):
                    visit(item)

    visit(model)
    return {key: int(value) for key, value in result.items()}


def _measure(function, repeats=3):
    function()
    seconds = []
    for _ in range(repeats):
        start = perf_counter()
        function()
        seconds.append(perf_counter() - start)
    return float(np.median(seconds))


def _cost_report(cohort, directory, output, benchmark):
    import json
    import platform

    rows = []
    timing = []
    x = cohort.patient_features()[cohort.indices("train")[:128]]
    for section, pattern in [
        ("B", "B/core/*/seed_*/selection.json"),
        ("C", "C/*/*_to_*/seed_*/selection.json"),
        ("extension", "extensions/*/*/seed_*/selection.json"),
    ]:
        for path in sorted(directory.glob(pattern)):
            info = json.loads(path.read_text())
            row = {
                "phase": section,
                "method": info["method"],
                "seed": info["seed"],
                "artifact": str(path.relative_to(directory)),
                "recorded_fit_and_selection_seconds": info.get("training_seconds"),
                "process_cumulative_peak_rss_bytes": info.get("process_peak_rss_bytes"),
                "memory_scope": "process cumulative high-water mark, not isolated model peak"
                if "process_peak_rss_bytes" in info
                else "not recorded",
                "artifact_bytes": (path.parent / "bundle.joblib").stat().st_size,
            }
            if section == "B":
                model = joblib.load(path.parent / "bundle.joblib")
                row.update(_numeric_state_counts(model))
                alignment = getattr(model, "alignment", None)
                if alignment is not None:
                    for attribute in ("maps_", "rotations_"):
                        if hasattr(alignment, attribute):
                            row["alignment_" + attribute.rstrip("_") + "_shape"] = str(
                                list(np.asarray(getattr(alignment, attribute)).shape)
                            )
                if benchmark:
                    with torch.inference_mode():
                        elapsed = _measure(lambda: model.predict(x))
                    timing.append(
                        {
                            "method": info["method"],
                            "seed": info["seed"],
                            "patients": len(x),
                            "seconds": elapsed,
                            "milliseconds_per_patient": elapsed * 1000 / len(x),
                            "scope": "cached patient embeddings to all seven output states; encoders excluded",
                        }
                    )
            rows.append(row)
    for selection in sorted((directory / "B/neural").glob("*/selection.json")):
        info = json.loads(selection.read_text())
        for path in sorted(selection.parent.rglob("fit.json")):
            meta = json.loads(path.read_text())
            relative = str(path.relative_to(selection.parent))
            phase = (
                "neural_search"
                if relative.startswith("trials/")
                else "neural_oof"
                if relative.startswith("oof/")
                else "neural_final"
            )
            rows.append(
                dict(
                    phase=phase,
                    method=info["kind"],
                    seed=meta["seed"],
                    artifact=str(path.relative_to(directory)),
                    recorded_fit_and_selection_seconds=meta.get("training_seconds"),
                    process_cumulative_peak_rss_bytes=None,
                    memory_scope="not recorded",
                    torch_parameter_elements=meta.get("parameter_count"),
                    artifact_bytes=(path.parent / "checkpoint.pt").stat().st_size,
                )
            )
        if benchmark:
            from .fusion import predict_fusion
            from .neural_runner import _load_model, standardize

            for item in info["seeds"]:
                model, mean, scale = _load_model(selection.parent / f"seed_{item['seed']}")
                with torch.inference_mode():
                    elapsed = _measure(lambda: predict_fusion(model, standardize(x, mean, scale)))
                timing.append(
                    dict(
                        method=info["kind"],
                        seed=item["seed"],
                        patients=len(x),
                        seconds=elapsed,
                        milliseconds_per_patient=elapsed * 1000 / len(x),
                        scope="cached patient embeddings to all seven output states; encoders excluded",
                    )
                )
    totals = {}
    for name in ["data", "outputs"]:
        totals[name + "_apparent_bytes"] = sum(
            path.stat().st_size for path in (ROOT / name).rglob("*") if path.is_file()
        )
    totals["data_and_outputs_apparent_bytes"] = sum(totals.values())
    totals["data_and_outputs_under_15_decimal_GB"] = (
        totals["data_and_outputs_apparent_bytes"] < 15_000_000_000
    )
    feature_report = ROOT / "outputs/features/verification_report.json"
    extraction = json.loads(feature_report.read_text()) if feature_report.exists() else None
    encoder_benchmark = ROOT / "outputs/features/benchmark_report.json"
    encoder = json.loads(encoder_benchmark.read_text()) if encoder_benchmark.exists() else None
    result = {
        "platform": platform.platform(),
        "torch_threads": torch.get_num_threads(),
        "storage": totals,
        "storage_scope": "Apparent bytes at cost-report creation, excludes .venv; concurrently generated report files can change afterwards.",
        "feature_extraction": extraction,
        "encoder_microbenchmark": encoder,
        "cached_head_latency": timing,
        "recorded_fit_seconds_sum": float(
            sum(
                row["recorded_fit_and_selection_seconds"]
                for row in rows
                if row.get("recorded_fit_and_selection_seconds") is not None
            )
        ),
        "missing_fit_time_records": sum(
            row.get("recorded_fit_and_selection_seconds") is None for row in rows
        ),
        "cost_scope": "Sum of recorded selected/search/final metadata. Core OOF fit durations were not recorded and are excluded. Reused final neural fits record zero additional training. No isolated per-model peak RAM is inferred.",
        "parameter_scope": "Stored torch parameters and sklearn linear coefficients are counted directly. Numpy state includes fitted maps/scalers and is not independent model degrees of freedom.",
    }
    write_csv(output / "cost_fits.csv", rows)
    write_json(output / "cost_report.json", result)
    return result


def _figures(summaries, output):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    destination = output / "figures"
    destination.mkdir(parents=True, exist_ok=True)
    paths = []
    specification = {
        "budget": ("alignment_pairs", "Training correspondence pairs"),
        "correspondence": ("corruption", "Corrupted correspondence fraction"),
        "dimension": ("pca_dimension", "Representation dimension"),
        "center_holdout": ("heldout_center", "Held-out center (internal validation)"),
    }
    for group, (field, xlabel) in specification.items():
        selected = [r for r in summaries if r["group"] == group]
        if not selected:
            continue
        levels = sorted({r[field] for r in selected})
        fig, ax = plt.subplots(figsize=(7.3, 4.4), layout="constrained")
        for method in sorted({r["method"] for r in selected}):
            rows = sorted(
                [r for r in selected if r["method"] == method], key=lambda r: levels.index(r[field])
            )
            x = np.array(
                [levels.index(r[field]) if isinstance(r[field], str) else r[field] for r in rows]
            )
            line = ax.plot(x, [r["primary_auroc"] for r in rows], "o-", label=method)[0]
            ax.vlines(
                x,
                [r["primary_auroc_ci_low"] for r in rows],
                [r["primary_auroc_ci_high"] for r in rows],
                color=line.get_color(),
                alpha=0.7,
            )
        if isinstance(levels[0], str):
            ax.set_xticks(range(len(levels)), levels)
        ax.set(
            xlabel=xlabel,
            ylabel="Mean missing-state AUROC",
            ylim=(0, 1),
            title="Frozen-encoder patient classification",
        )
        ax.grid(alpha=0.2)
        ax.legend(fontsize=8)
        fig.text(
            0.5,
            -0.02,
            "95% stratified patient bootstrap; mean of individual-fit metrics",
            ha="center",
            fontsize=8,
        )
        for suffix in ["png", "pdf"]:
            path = destination / f"{group}.{suffix}"
            fig.savefig(path, dpi=220, bbox_inches="tight")
            paths.append(str(path))
        plt.close(fig)
    transfer = [r for r in summaries if r["group"] == "transfer"]
    if transfer:
        methods = sorted({r["method"] for r in transfer})
        directions = sorted({(r["source"], r["target"]) for r in transfer})
        matrix = np.full((len(methods), len(directions)), np.nan)
        for row in transfer:
            matrix[
                methods.index(row["method"]), directions.index((row["source"], row["target"]))
            ] = row["primary_auroc"]
        fig, ax = plt.subplots(figsize=(9, 4.5), layout="constrained")
        image = ax.imshow(matrix, vmin=0, vmax=1, cmap="viridis", aspect="auto")
        ax.set_xticks(
            range(len(directions)), [f"{a} → {b}" for a, b in directions], rotation=30, ha="right"
        )
        ax.set_yticks(range(len(methods)), methods)
        for i in range(len(methods)):
            for j in range(len(directions)):
                if np.isfinite(matrix[i, j]):
                    ax.text(
                        j,
                        i,
                        f"{matrix[i, j]:.3f}",
                        ha="center",
                        va="center",
                        color="white" if matrix[i, j] < 0.6 else "black",
                        fontsize=8,
                    )
        fig.colorbar(image, ax=ax, label="Patient AUROC")
        ax.set_title("Source-head transfer; no target-head training")
        for suffix in ["png", "pdf"]:
            path = destination / f"transfer_matrix.{suffix}"
            fig.savefig(path, dpi=220, bbox_inches="tight")
            paths.append(str(path))
        plt.close(fig)
    return paths


def report_secondary(cohort, *, repeats=5000, output_dir=None, benchmark=True):
    """Validate global lock first, then summarize all actual C/extension results."""
    import json

    from .runner import OUTPUT, validate_lock

    lock = validate_lock(cohort)
    if repeats < 1:
        raise ValueError("Positive bootstrap repeat count required")
    directory = OUTPUT
    output = Path(output_dir or directory / "results/secondary")
    evaluation = json.loads((directory / "results/evaluation_manifest.json").read_text())
    lock_hash = sha256(directory / "pretest_lock.json")
    if (
        evaluation["pretest_lock_sha256"] != lock_hash
        or evaluation["feature_sha256"] != cohort.source_hash
    ):
        raise ValueError("Clinical evaluation does not match locked cohort/configuration")
    output.mkdir(parents=True, exist_ok=True)
    c_summary, c_subsets, c_boot = _transfer_reports(cohort, directory, repeats)
    e_summary, e_subsets, e_boot, inputs = _extension_reports(cohort, directory, lock, repeats)
    summaries = c_summary + e_summary
    subsets = c_subsets + e_subsets
    write_csv(output / "transfer_summary.csv", c_summary)
    write_csv(output / "transfer_subset_ci.csv", c_subsets)
    write_csv(output / "extension_summary.csv", e_summary)
    write_csv(output / "extension_subset_ci.csv", e_subsets)
    write_csv(output / "secondary_summary.csv", summaries)
    write_csv(output / "secondary_subset_ci.csv", subsets)
    temporary = output / "bootstrap_distributions.npz.tmp"
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, **c_boot, **e_boot)
    temporary.replace(output / "bootstrap_distributions.npz")
    costs = _cost_report(cohort, directory, output, benchmark)
    figures = _figures(summaries, output)
    inputs.update(
        {
            str(path.relative_to(directory)): sha256(path)
            for path in [
                directory / "results/transfer_predictions.csv",
                directory / "results/transfer_metrics.csv",
                directory / "extensions/metrics.csv",
                directory / "extensions/selection_index.json",
            ]
        }
    )
    manifest = {
        "bootstrap_repeats": repeats,
        "bootstrap_seed": 20261031,
        "confidence": 0.95,
        "unit": "patient",
        "strata": ["label", "center"],
        "seed_summary": "mean of individual-fit metrics, not prediction ensemble",
        "pretest_lock_sha256": lock_hash,
        "input_sha256": inputs,
        "summary_groups": len(summaries),
        "figures": figures,
        "test_labels_used_for_selection": False,
        "data_and_outputs_apparent_bytes": costs["storage"]["data_and_outputs_apparent_bytes"],
    }
    write_json(output / "secondary_uncertainty_manifest.json", manifest)
    return manifest
