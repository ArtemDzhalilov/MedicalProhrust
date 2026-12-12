"""Audited post-test arithmetic repair of transfer CSV loss precision only.

The immutable selected models, lock, probabilities and classification/ranking
metrics are unchanged. Transfer CSV probabilities are float64 when consumed by
the secondary reporter; its source evaluator sometimes accumulated float32 loss.
Native-dtype extension metrics are validated and deliberately left unchanged.
"""

import csv
import fcntl
import hashlib
import io
import json
from collections import defaultdict
from datetime import datetime, timezone

import numpy as np

from medicalprohrust.experiments.data import load_cohort, sha256, write_json
from medicalprohrust.experiments.metrics import binary_metrics
from medicalprohrust.experiments.runner import OUTPUT, validate_lock
from medicalprohrust.experiments.secondary_reports import _extension_reports

CLASSIFICATION_FIELDS = ("auroc", "auprc", "sensitivity", "specificity")
LOSS_FIELDS = ("brier", "log_loss")


def reconcile_rows(rows, metric_rows, cohort, selections):
    ids = [cohort.rows[i]["patient_id"] for i in cohort.indices("test")]
    labels = {r["patient_id"]: int(r["label"]) for r in cohort.rows}
    groups = defaultdict(dict)
    for row in rows:
        key = (row["method"], int(row["source"]), int(row["target"]), int(row["seed"]))
        if key not in selections or row["patient_id"] not in ids:
            raise ValueError("Foreign prediction method, seed, direction or patient")
        if row["patient_id"] in groups[key] or int(row["y_true"]) != labels[row["patient_id"]]:
            raise ValueError("Duplicate prediction or changed diagnosis")
        groups[key][row["patient_id"]] = row
    if set(groups) != set(selections):
        raise ValueError("Incomplete transfer prediction matrix")
    output, changes, seen = [], [], set()
    for row in metric_rows:
        key = (row["method"], int(row["source"]), int(row["target"]), int(row["seed"]))
        if key not in selections or key in seen or set(groups[key]) != set(ids):
            raise ValueError("Incomplete/duplicate transfer metrics or patient rows")
        seen.add(key)
        threshold = float(row["threshold"])
        if threshold != selections[key]["source_threshold"]:
            raise ValueError("Threshold differs from the immutable source validation selection")
        y = np.asarray([labels[i] for i in ids])
        p = np.asarray([float(groups[key][i]["p"]) for i in ids], dtype=np.float64)
        actual = binary_metrics(y, p, threshold)
        for field in CLASSIFICATION_FIELDS:
            if not np.isclose(actual[field], float(row[field]), rtol=0, atol=1e-12):
                raise ValueError(f"Nonprecision ranking/classification mismatch {key}/{field}")
        differs = any(
            not np.isclose(actual[field], float(row[field]), rtol=0, atol=1e-12)
            for field in LOSS_FIELDS
        )
        if differs:
            if not np.array_equal(p, p.astype(np.float32).astype(np.float64)):
                raise ValueError("Changed losses cannot originate from exact float32 probabilities")
            native = binary_metrics(y, p.astype(np.float32), threshold)
            if any(
                not np.isclose(native[field], float(row[field]), rtol=0, atol=1e-12)
                for field in LOSS_FIELDS
            ):
                raise ValueError("Stored losses do not reproduce the original float32 arithmetic")
        updated = dict(row)
        for field in LOSS_FIELDS:
            difference = actual[field] - float(row[field])
            if abs(difference) > 1e-6:
                raise ValueError(f"Loss difference exceeds arithmetic-only bound {key}/{field}")
            updated[field] = actual[field]
            if difference:
                changes.append(
                    {
                        "method": key[0],
                        "source": key[1],
                        "target": key[2],
                        "seed": key[3],
                        "field": field,
                        "before": float(row[field]),
                        "after": actual[field],
                        "difference": difference,
                    }
                )
        output.append(updated)
    if seen != set(selections):
        raise ValueError("Missing metric rows")
    return output, changes


def csv_bytes(rows):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode()


def main():
    cohort = load_cohort()
    lock = validate_lock(cohort)
    directory = OUTPUT / "precision_reconciliation"
    directory.mkdir(parents=True, exist_ok=True)
    path = OUTPUT / "results/transfer_metrics.csv"
    prediction_path = OUTPUT / "results/transfer_predictions.csv"
    backup = directory / "transfer_metrics_original.csv"
    journal = directory / "amendment.json"
    with (directory / "operation.lock").open("a") as operation:
        fcntl.flock(operation, fcntl.LOCK_EX)
        if journal.exists():
            record = json.loads(journal.read_text())
            if (
                record["script_sha256"] != sha256(__file__)
                or record["pretest_lock_sha256"] != sha256(OUTPUT / "pretest_lock.json")
                or record["predictions_sha256"] != sha256(prediction_path)
                or record["original_metrics_sha256"] != sha256(backup)
            ):
                raise ValueError("Prior amendment identity/source differs")
            if sha256(path) not in {
                record["original_metrics_sha256"],
                record["reconciled_metrics_sha256"],
            }:
                raise ValueError("Transfer metrics changed outside the recorded amendment")
            if record["status"] == "committed":
                if sha256(path) != record["reconciled_metrics_sha256"]:
                    raise ValueError("Committed metric file differs from its receipt")
                print("Verified existing arithmetic amendment; no data changed")
                return
        else:
            if backup.exists():
                raise ValueError("Unjournaled backup exists; refuse to redefine originals")
            original_bytes = path.read_bytes()
            prediction_bytes = prediction_path.read_bytes()
            original_sha = hashlib.sha256(original_bytes).hexdigest()
            prediction_sha = hashlib.sha256(prediction_bytes).hexdigest()
            # Validate extension producer/consumer agreement in NATIVE NPY dtype.
            # One bootstrap draw here is an integrity check only, never a report.
            _extension_reports(cohort, OUTPUT, lock, repeats=1)
            selections = {}
            for p in (OUTPUT / "C").glob("*/*_to_*/seed_*/selection.json"):
                item = json.loads(p.read_text())
                selections[tuple(item[k] for k in ["method", "source", "target", "seed"])] = item
            output, changes = reconcile_rows(
                list(csv.DictReader(io.StringIO(prediction_bytes.decode()))),
                list(csv.DictReader(io.StringIO(original_bytes.decode()))),
                cohort,
                selections,
            )
            if sha256(path) != original_sha or sha256(prediction_path) != prediction_sha:
                raise ValueError("Evaluator source files changed during the arithmetic audit")
            rendered = csv_bytes(output)
            temporary = directory / "metrics_reconciled.csv"
            temporary.write_bytes(rendered)
            backup.write_bytes(original_bytes)
            record = {
                "status": "prepared",
                "created_utc": datetime.now(timezone.utc).isoformat(),
                "scope": "Post-test derived transfer Brier/log_loss precision only; no fitting, selection, probability or ranking change",
                "consumer_precision": "float64 CSV",
                "extension_precision": "native NPY unchanged",
                "script_sha256": sha256(__file__),
                "pretest_lock_sha256": sha256(OUTPUT / "pretest_lock.json"),
                "predictions_sha256": sha256(prediction_path),
                "original_metrics_sha256": sha256(backup),
                "reconciled_metrics_sha256": sha256(temporary),
                "rows": len(output),
                "changes": changes,
                "max_abs_loss_delta": max((abs(c["difference"]) for c in changes), default=0.0),
                "extension_matrix_native_dtype_verified": True,
            }
            write_json(journal, record)
        temporary = directory / "metrics_reconciled.csv"
        if sha256(temporary) != record["reconciled_metrics_sha256"]:
            raise ValueError("Prepared metric file differs from the journal")
        replacement = path.with_suffix(".precision.tmp")
        replacement.write_bytes(temporary.read_bytes())
        replacement.replace(path)
        record["status"] = "committed"
        record["committed_utc"] = datetime.now(timezone.utc).isoformat()
        write_json(journal, record)
        print(
            json.dumps(
                {
                    "rows": record["rows"],
                    "changed_loss_cells": len(record["changes"]),
                    "max_abs_delta": record["max_abs_loss_delta"],
                    "ranking_and_predictions_changed": False,
                }
            )
        )


if __name__ == "__main__":
    main()
