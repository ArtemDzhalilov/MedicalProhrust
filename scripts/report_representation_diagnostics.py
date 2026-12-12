"""Label-free post-fit representation diagnostics for the locked experiment suite.

This report fits no parameters, uses no diagnosis values in metrics and changes no selected
model or threshold. Retrieval uses patient correspondence solely as evaluation
truth. Diagnostic definitions are specified in docs/representation_diagnostics.md.
"""

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import torch
from threadpoolctl import threadpool_limits

from medicalprohrust.experiments.data import ROOT, load_cohort, sha256, write_csv, write_json
from medicalprohrust.experiments.runner import OUTPUT, validate_lock

SEQUENCES = ("t2w", "hbv", "adc")
SEEDS = (11, 23, 47, 71, 101)
NUMERICAL_RCOND = 1e-6
RETRIEVAL_TIE_ATOL = 1e-12


def _matrix(x):
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 2 or not all(x.shape) or not np.isfinite(x).all():
        raise ValueError("Expected a nonempty finite patient-by-coordinate matrix")
    return x


def covariance_spectrum_stats(x, rcond=NUMERICAL_RCOND):
    """Entropy effective rank of centered covariance eigenvalues (sigma squared)."""
    x = _matrix(x)
    if not 0 < rcond < 1:
        raise ValueError("Numerical rank rcond must lie in (0,1)")
    centered = x - x.mean(0)
    singular = np.linalg.svd(centered, compute_uv=False)
    eigenvalues = singular**2
    total = float(eigenvalues.sum())
    if total > 0:
        p = eigenvalues / total
        positive = p > 0
        effective = float(np.exp(-(p[positive] * np.log(p[positive])).sum()))
        numerical = int(np.sum(singular > singular[0] * rcond))
    else:
        effective, numerical = 0.0, 0
    maximum = min(len(x) - 1, x.shape[1])
    norms = np.linalg.norm(x, axis=1)
    return dict(
        patients=len(x),
        dimension=x.shape[1],
        norm_mean=float(norms.mean()),
        norm_min=float(norms.min()),
        norm_max=float(norms.max()),
        covariance_entropy_effective_rank=effective,
        numerical_rank=numerical,
        maximum_centered_rank=maximum,
        effective_rank_fraction=effective / maximum if maximum else 0.0,
        numerical_rank_singular_rcond=rcond,
    )


def linear_cka(x, y):
    """Centered linear CKA; undefined (None) for a zero centered covariance."""
    x, y = _matrix(x), _matrix(y)
    if len(x) != len(y):
        raise ValueError("CKA matrices must refer to the same patient rows")
    x, y = x - x.mean(0), y - y.mean(0)
    cross = np.square(x.T @ y).sum()
    denominator = np.sqrt(np.square(x.T @ x).sum() * np.square(y.T @ y).sum())
    return float(np.clip(cross / denominator, 0, 1)) if denominator > 0 else None


def angular_drift(corrected, scaffold):
    """Cosine drift against the same frozen map's uncorrected GPA scaffold."""
    corrected, scaffold = _matrix(corrected), _matrix(scaffold)
    if corrected.shape != scaffold.shape:
        raise ValueError("Drift matrices must have matching patient/coordinate shapes")
    a, b = np.linalg.norm(corrected, axis=1), np.linalg.norm(scaffold, axis=1)
    defined = (a > 1e-12) & (b > 1e-12)
    if defined.any():
        cosine = (corrected[defined] * scaffold[defined]).sum(1) / (a[defined] * b[defined])
        drift = 1 - np.clip(cosine, -1, 1)
        mean, minimum, maximum = float(drift.mean()), float(drift.min()), float(drift.max())
    else:
        mean, minimum, maximum = None, None, None
    return dict(
        geometry_drift_mean=mean,
        geometry_drift_min=minimum,
        geometry_drift_max=maximum,
        geometry_drift_defined_patients=int(defined.sum()),
        geometry_drift_undefined_patients=int((~defined).sum()),
    )


def retrieval_rank_metrics(source, target, correct_indices=None, tie_atol=RETRIEVAL_TIE_ATOL):
    """Cosine patient retrieval with uniform, rather than optimistic, tie handling.

    A correct item tied across ranks g+1,...,g+t contributes min(max(k-g,0),t)/t
    to R@k and the mean reciprocal rank over those t positions to MRR.
    """
    source, target = _matrix(source), _matrix(target)
    if source.shape[1] != target.shape[1]:
        raise ValueError("Cosine retrieval requires the same coordinate dimension")
    if tie_atol < 0:
        raise ValueError("Tie tolerance must be nonnegative")
    if correct_indices is None:
        if len(source) != len(target):
            raise ValueError("Implicit row identity requires equally sized matched sets")
        correct_indices = np.arange(len(source))
    correct_indices = np.asarray(correct_indices)
    if (
        correct_indices.shape != (len(source),)
        or not np.issubdtype(correct_indices.dtype, np.integer)
        or (correct_indices < 0).any()
        or (correct_indices >= len(target)).any()
    ):
        raise ValueError("One valid integer target match is required for every query")
    a = source / np.maximum(np.linalg.norm(source, axis=1, keepdims=True), 1e-12)
    b = target / np.maximum(np.linalg.norm(target, axis=1, keepdims=True), 1e-12)
    similarities = a @ b.T
    truth = similarities[np.arange(len(source)), correct_indices]
    greater = (similarities > truth[:, None] + tie_atol).sum(1)
    ties = (np.abs(similarities - truth[:, None]) <= tie_atol).sum(1)
    if not (ties >= 1).all():
        raise RuntimeError("The paired target was lost from its own tie group")
    harmonic = np.r_[0.0, np.cumsum(1.0 / np.arange(1, len(target) + 1))]
    mrr = (harmonic[greater + ties] - harmonic[greater]) / ties
    return dict(
        queries=len(source),
        candidates=len(target),
        recall_at_1=float((np.clip(1 - greater, 0, ties) / ties).mean()),
        recall_at_5=float((np.clip(5 - greater, 0, ties) / ties).mean()),
        mrr=float(mrr.mean()),
        mean_rank=float((greater + (ties + 1) / 2).mean()),
        chance_recall_at_1=1 / len(target),
        chance_recall_at_5=min(5 / len(target), 1),
        chance_mrr=float(harmonic[-1] / len(target)),
        tie_query_fraction=float((ties > 1).mean()),
        tie_atol=tie_atol,
    )


def frozen_components(bundle, x):
    """Expose the existing standardization/GPA scaffold without fitting or mutation."""
    alignment = bundle.alignment
    if alignment is None or alignment.method not in {"RAW", "GPA", "GCPA"}:
        raise ValueError("Report accepts only frozen RAW/GPA/GCPA bundles")
    original = (
        bundle.scaler.transform(x)
        if hasattr(bundle, "scaler")
        else alignment.standardizer_.transform(x)
    )
    # Extension bundles own an outer observed-only scaler; core bundles let the
    # Alignment own standardization. _preprocess applies only already-fitted maps.
    input_to_alignment = original if hasattr(bundle, "scaler") else x
    preprocessed = alignment._preprocess(input_to_alignment)
    scaffold = np.einsum("nmd,mdr->nmr", preprocessed, alignment.rotations_)
    transformed = bundle.representation(x)
    if original.shape != transformed.shape:
        raise ValueError("Selected diagnostics require equal original/transformed dimensions")
    return (
        np.asarray(original, dtype=np.float64),
        np.asarray(transformed, dtype=np.float64),
        scaffold,
    )


def selected_models(lock):
    records = []
    for method in ("RAW", "GPA", "GCPA"):
        for seed in SEEDS if method == "GCPA" else SEEDS[:1]:
            relative = f"B/core/{method}/seed_{seed}/selection.json"
            if relative not in lock["core_bundles"]:
                raise ValueError(f"Required diagnostic model missing from pretest lock: {relative}")
            path = OUTPUT / relative
            if sha256(path) != lock["core_bundles"][relative]:
                raise ValueError("Core selected metadata changed")
            records.append(
                dict(
                    condition="main",
                    method=method,
                    seed=seed,
                    path=path.parent / "bundle.joblib",
                    selection=path,
                )
            )
    for condition in ("with_trust", "without_trust"):
        for seed in SEEDS:
            key = f"{condition}/GCPA/seed_{seed}"
            if key not in lock["extension_bundles"]:
                raise ValueError(f"Required trust diagnostic missing from lock: {key}")
            path = OUTPUT / "extensions" / key / "selection.json"
            if sha256(path) != lock["extension_bundles"][key]:
                raise ValueError("Extension selected metadata changed")
            records.append(
                dict(
                    condition=condition,
                    method="GCPA",
                    seed=seed,
                    path=path.parent / "bundle.joblib",
                    selection=path,
                )
            )
    return records


def _summary(rows, groups, metrics):
    buckets = {}
    for row in rows:
        key = tuple(row[k] for k in groups)
        buckets.setdefault(key, []).append(row)
    result = []
    for key, values in sorted(buckets.items()):
        row = dict(zip(groups, key, strict=True), seeds=len(values))
        for metric in metrics:
            valid = [value[metric] for value in values if value[metric] is not None]
            row[metric + "_mean"] = float(np.mean(valid)) if valid else None
            row[metric + "_seed_sd"] = (
                float(np.std(valid, ddof=1)) if len(valid) > 1 else 0.0 if valid else None
            )
            row[metric + "_defined_seeds"] = len(valid)
        result.append(row)
    return result


def report(cohort=None, output_dir=None):
    cohort = cohort or load_cohort()
    lock = validate_lock(cohort)
    directory = Path(output_dir or OUTPUT / "results/diagnostics")
    directory.mkdir(parents=True, exist_ok=True)
    models = selected_models(lock)
    features = cohort.patient_features()
    stats, retrieval = [], []
    artifacts = {}
    split_ids = {}
    for item in models:
        relative = str(item["path"].relative_to(OUTPUT))
        if lock["artifact_sha256"].get(relative) != sha256(item["path"]):
            raise ValueError("Diagnostic bundle not anchored by global artifact lock")
        artifacts[relative] = sha256(item["path"])
        bundle = joblib.load(item["path"])
        for split in ("train", "test"):
            indices = cohort.indices(split)
            ids = [cohort.rows[i]["patient_id"] for i in indices]
            if len(ids) != len(set(ids)):
                raise ValueError("Duplicate patient identities in diagnostic split")
            split_ids[split] = ids
            original, aligned, scaffold = frozen_components(bundle, features[indices])
            identity = dict(
                condition=item["condition"], method=item["method"], seed=item["seed"], split=split
            )
            for m, sequence in enumerate(SEQUENCES):
                stats.append(
                    dict(
                        **identity,
                        sequence=sequence,
                        **covariance_spectrum_stats(aligned[:, m]),
                        linear_cka_original_to_aligned=linear_cka(original[:, m], aligned[:, m]),
                        **angular_drift(aligned[:, m], scaffold[:, m]),
                    )
                )
            for source in range(3):
                for target in range(3):
                    if source != target:
                        retrieval.append(
                            dict(
                                **identity,
                                source=SEQUENCES[source],
                                target=SEQUENCES[target],
                                **retrieval_rank_metrics(aligned[:, source], aligned[:, target]),
                            )
                        )
        print(f"Diagnostics {item['condition']}/{item['method']}/{item['seed']}", flush=True)
    validate_lock(cohort)
    write_csv(directory / "representation_stats.csv", stats)
    write_csv(directory / "retrieval.csv", retrieval)
    write_csv(
        directory / "representation_stats_summary.csv",
        _summary(
            stats,
            ("condition", "method", "split", "sequence"),
            (
                "norm_mean",
                "covariance_entropy_effective_rank",
                "linear_cka_original_to_aligned",
                "geometry_drift_mean",
            ),
        ),
    )
    write_csv(
        directory / "retrieval_summary.csv",
        _summary(
            retrieval,
            ("condition", "method", "split", "source", "target"),
            ("recall_at_1", "recall_at_5", "mrr"),
        ),
    )
    files = [
        "representation_stats.csv",
        "retrieval.csv",
        "representation_stats_summary.csv",
        "retrieval_summary.csv",
    ]
    source_weights = json.loads((ROOT / "medicalprohrust/models/checkpoints.json").read_text())
    write_json(
        directory / "protocol.json",
        dict(
            status="executed_label_free_frozen_representation_diagnostics",
            script_sha256=sha256(Path(__file__)),
            documentation_sha256=sha256(ROOT / "docs/representation_diagnostics.md"),
            imported_metrics_sha256={
                str(p.relative_to(ROOT)): sha256(p)
                for p in [
                    ROOT / "medicalprohrust/experiments/metrics.py",
                    ROOT / "medicalprohrust/experiments/alignment.py",
                    ROOT / "medicalprohrust/experiments/data.py",
                ]
            },
            feature_sha256=cohort.source_hash,
            pretest_lock_sha256=sha256(OUTPUT / "pretest_lock.json"),
            selected_bundle_sha256=artifacts,
            original_encoder_checkpoints=source_weights,
            split_patient_ids=split_ids,
            diagnosis_values_used_for_metrics=False,
            manifest_integrity_checks_include_labels=True,
            parameters_fitted=False,
            covariance_effective_rank="exp(entropy(normalized squared singular values of column-centered representation matrix))",
            numerical_singular_rcond=NUMERICAL_RCOND,
            cosine_tie_atol=RETRIEVAL_TIE_ATOL,
            drift_reference="same frozen alignment rotations, before GCPA correction; directions compared via cosine",
            retrieval="six ordered sequence pairs; patient identity only for matching; uniform expected rank within ties",
            uncertainty="separate model-seed SD only; no bootstrap confidence intervals claimed",
            umap="not run; optional visualization not required for numerical diagnostics",
            output_sha256={name: sha256(directory / name) for name in files},
        ),
    )
    return dict(
        representation_rows=len(stats),
        retrieval_rows=len(retrieval),
        models=len(models),
        output_directory=str(directory),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--features-dir", type=Path)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    with threadpool_limits(args.threads):
        print(json.dumps(report(load_cohort(args.features_dir), args.output_dir)), flush=True)


if __name__ == "__main__":
    main()
