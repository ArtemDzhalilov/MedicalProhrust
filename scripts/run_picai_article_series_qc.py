"""Score true and deliberately mismatched T2/ADC series from the same center."""

import argparse
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from medicalprohrust.experiments.alignment import Alignment
from medicalprohrust.experiments.metrics import bootstrap_counts
from scripts.prepare_picai import ROOT, write_json
from scripts.run_picai_article_evidence import SEED, load_data, macro
from scripts.run_picai_center_adaptation import projected
from scripts.run_picai_t2_encoder_swap import orthogonal_predict
from scripts.run_picai_t2_selection import digest


def cosine(query, candidate):
    norms = np.linalg.norm(query, axis=1)[:, None] * np.linalg.norm(candidate, axis=1)
    return (query @ candidate.T) / np.maximum(norms, 1e-12)


def concordance(query, candidate, labels):
    similarity = cosine(query, candidate)
    wrong = (labels[:, None] == labels) & ~np.eye(len(labels), dtype=bool)
    credit = 0.5 + 0.5 * np.sign(similarity.diagonal()[:, None] - similarity)
    return (credit * wrong).sum(axis=1) / wrong.sum(axis=1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("output", "adaptation", "context", "validation", "holdout", "previous"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    args = parser.parse_args()
    plan = json.loads((args.adaptation / "protocol.json").read_text())
    records, features, _, _ = load_data(args, plan)
    sites = np.array([r["center"] for r in records])
    split = np.array([r["split"] for r in records])
    labels = np.array([int(r["label"]) for r in records])
    source_pairs = set().union(*map(set, plan["pools"].values()))
    in_pool = np.array([r["case"] in source_pairs for r in records])
    per_site, scores, sizes = {}, {}, {}
    with threadpool_limits(limits=2):
        for site in plan["sites"]:
            train = (sites != site) & (split == "train")
            pairs = train & in_pool
            test = (sites == site) & (split == "test")
            y = labels[test]
            if min(np.bincount(y)) < 2:
                raise ValueError(f"Each query in {site} needs a same-diagnosis distractor")
            t2, adc = (projected(features[name], train) for name in ("t2w", "adc"))
            hbv = projected(features["hbv"][pairs], np.arange(pairs.sum()))
            old = np.stack((t2[pairs], hbv), axis=1)
            gpa = Alignment("GPA", standardize=False).fit(old)
            common = gpa.transform(old).mean(axis=1)
            candidates = dict(
                raw=adc[test],
                pairwise=orthogonal_predict(adc[pairs], t2[pairs], adc[test]),
                gpa=orthogonal_predict(adc[pairs], common, adc[test]) @ gpa.rotations_[0].T,
            )
            counts = bootstrap_counts(y, sites[test], 5000, SEED)
            vectors = {key: concordance(t2[test], p, y) for key, p in candidates.items()}
            per_site[site] = (
                {key: float(v.mean()) for key, v in vectors.items()},
                {key: counts @ v / len(y) for key, v in vectors.items()},
            )
            scores.update({f"{site}__{key}": v for key, v in vectors.items()})
            sizes[site] = dict(patients=len(y), source_pairs=int(pairs.sum()))
    results = macro(per_site, [("gpa", "raw"), ("gpa", "pairwise"), ("pairwise", "raw")])
    write_json(
        args.output / "series_qc.json",
        dict(
            protocol_sha256=digest(ROOT / "docs" / "picai_article_series_qc_protocol.md"),
            patients_by_site=sizes,
            macro_concordance=results["macro_auroc"],
            site_concordance=results["site_auroc"],
            contrasts=results["contrasts"],
        ),
    )
    np.savez_compressed(args.output / "series_qc_concordance.npz", **scores)


if __name__ == "__main__":
    main()
