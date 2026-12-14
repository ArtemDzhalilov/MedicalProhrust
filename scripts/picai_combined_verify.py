"""Audit integrity and calculate checks from the completed aggregate report."""

import json
from pathlib import Path

import numpy as np

from scripts.picai_combined_fetch import OUT
from scripts.picai_second_features import digest


def main():
    report = json.loads((OUT / "report.json").read_text())
    replication = json.loads((OUT / "replication.json").read_text())
    assert replication["old_n"] == replication["same_top1"] == 196
    assert replication["n"] == 355 and replication["max_abs"] < 1e-8
    for name, p in report.items():
        assert sum(c["n"] for c in p["by_center"].values()) == p["n"]
        assert (
            sum(c["all_missed"]["case"] for c in p["by_center"].values()) == p["all_missed"]["case"]
        )
        for q in p["queues"].values():
            for m in q["methods"].values():
                assert (
                    m["gpa_strict"]["count"]
                    <= m["gpa"]["count"]
                    <= m["with_mask"]["count"]
                    <= m["case"]["count"]
                    <= q["review"]
                )
                assert m["local_strict"]["count"] <= m["local"]["count"] <= m["with_mask"]["count"]
                assert m["high"]["count"] <= m["case"]["count"]
        if name == "extra":
            c = p["coverage"]
            assert c["eligible"] == 235 and c["valid"] == p["n"]
    unlocked = Path("outputs/picai_second_read")
    original = json.loads((unlocked / "record.json").read_text())
    assert original["predictions"] == digest(unlocked / "predictions.npz")
    with np.load(OUT / "gpa_base.npz") as predictions:
        assert len(predictions.files) == 355
        assert all(
            predictions[k].shape == (3,) and np.isfinite(predictions[k]).all()
            for k in predictions.files
        )
    records = {
        str(p): digest(p)
        for p in [
            Path("docs/picai_combined_protocol.md"),
            OUT / "cases.json",
            OUT / "report.json",
            OUT / "gpa.joblib",
            unlocked / "second_read.joblib",
            unlocked / "predictions.npz",
        ]
    }
    (OUT / "provenance.json").write_text(json.dumps(records, indent=2))
    print("Combined report and frozen prediction provenance verified.")


if __name__ == "__main__":
    main()
