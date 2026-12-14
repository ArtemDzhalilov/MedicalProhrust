"""Evaluate saved transfer scores by PSA density, without modifying any predictor."""

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

from scripts.prepare_picai import METADATA, ROOT, write_json
from scripts.run_picai_article_evidence import estimates, macro
from scripts.run_picai_t2_pooling import read_csv
from scripts.run_picai_t2_selection import digest

METHODS = ("source", "conservative_20", "local_20")
BOUNDARY = 0.15


def summarize(output, marksheet):
    summary = json.loads((output / "summary.json").read_text())
    rows = read_csv(output / "patient_index.csv")
    density = {
        f"{r['patient_id']}_{r['study_id']}": float(r["psad"] or "nan") for r in read_csv(marksheet)
    }
    groups = {"below_0.15": {}, "at_least_0.15": {}, "missing": {}}
    estimates_by_group = {key: {} for key in groups}
    with np.load(output / "predictions.npz", allow_pickle=False) as predictions:
        for site, settings in summary["site_details"].items():
            patients = sorted(
                (r for r in rows if r["center"] == site), key=lambda r: int(r["column"])
            )
            psad = np.array([density[r["case"]] for r in patients])
            y = np.array([int(r["label"]) for r in patients])
            scores = {key: predictions[f"{site}__adaptation__{key}"] for key in METHODS}
            if np.any(psad[np.isfinite(psad)] <= 0):
                raise ValueError(f"Invalid PSA density in {site}")
            masks = {
                "below_0.15": psad < BOUNDARY,
                "at_least_0.15": psad >= BOUNDARY,
                "missing": ~np.isfinite(psad),
            }
            for name, mask in masks.items():
                result = dict(patients=int(mask.sum()), positive=int(y[mask].sum()), methods={})
                for method, p in scores.items():
                    flagged = p >= settings["source_threshold"]
                    result["methods"][method] = dict(
                        mean_false_negatives=float((~flagged[:, mask & (y == 1)]).sum(1).mean()),
                        mean_false_positives=float(flagged[:, mask & (y == 0)].sum(1).mean()),
                        auroc=(
                            float(np.mean([roc_auc_score(y[mask], row[mask]) for row in p]))
                            if len(np.unique(y[mask])) == 2
                            else None
                        ),
                    )
                groups[name][site] = result
                if len(np.unique(y[mask])) == 2:
                    estimates_by_group[name][site] = estimates(
                        scores, np.arange(len(y)), y, np.repeat(site, len(y)), mask
                    )
    return {
        name: dict(
            sites=sites,
            comparisons=(
                macro(
                    estimates_by_group[name],
                    [("conservative_20", "source"), ("local_20", "source")],
                )
                if estimates_by_group[name].keys() == sites.keys()
                else None
            ),
        )
        for name, sites in groups.items()
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    marksheet = METADATA / "marksheet.csv"
    protocol = ROOT / "docs" / "picai_article_risk_protocol.md"
    write_json(
        args.output / "risk_subgroups.json",
        dict(
            protocol_sha256=digest(protocol),
            predictions_sha256=digest(args.output / "predictions.npz"),
            marksheet_sha256=digest(marksheet),
            groups=summarize(args.output, marksheet),
        ),
    )


if __name__ == "__main__":
    main()
