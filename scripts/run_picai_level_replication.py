"""Reproduce the original level heads and evaluate a disjoint PI-CAI block."""

import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from medicalprohrust.experiments.metrics import bootstrap_counts
from scripts.article_analysis import ROOT, base, ci, logistic, ranks, read
from scripts.article_volumes import cohort
from scripts.picai_level_replication_extract import DATA, OUT
from scripts.run_picai_adc_level_head import level_scores

PROTOCOL = Path("docs/picai_level_replication.md")
SEED = 144021


def panel(extra):
    rows, features, labels, centers = base()
    x = features[:, :2]
    levels = []
    for row in rows:
        with np.load(ROOT / "features" / (row["case"] + ".npz")) as f:
            levels.append(f["clean"].astype(float))
    if not extra:
        return rows, x, labels, centers, np.stack(levels), {}
    cases = json.loads((DATA / "cases.json").read_text())
    ids = {case.split("_")[0] for case in cases}
    assert len(ids) == len(cases) == 235 and not ids.intersection(r["patient"] for r in cohort())
    meta = {
        r["patient_id"] + "_" + r["study_id"]: r
        for r in read(Path("data/picai_metadata/marksheet.csv"))
    }
    rows, levels = rows[:180], levels[:180]
    pairs, maps = [], []
    for case in cases:
        r = meta[case]
        rows.append(
            dict(
                case=case,
                patient=r["patient_id"],
                center=r["center"],
                label=int(int(r["case_ISUP"]) >= 2),
            )
        )
        with np.load(OUT / "features" / (case + ".npz")) as f:
            pairs.append([f[k].mean(0) for k in ("t2w", "adc")])
            levels.append(f["adc"].astype(float))
            maps.append([f[k + "_scores"] for k in ("t2w", "adc")])
    maps = np.stack(maps)
    decoder = {
        "native_max": maps.max(2).mean(1),
        "native_top2": np.sort(maps, axis=2)[:, :, -2:].mean((1, 2)),
    }
    labels = np.array([int(r["label"]) for r in rows])
    centers = np.array([r["center"] for r in rows])
    assert labels[180:].sum() == 63
    return rows, np.concatenate([x[:180], pairs]), labels, centers, np.stack(levels), decoder


def evaluate(extra):
    rows, x, y, site, levels, decoder = panel(extra)
    patient = np.array([r["patient"] for r in rows])
    assert len(set(patient)) == len(rows)
    dev = np.arange(len(y)) < 180
    paired = np.stack([np.broadcast_to(x[:, 0, None], levels.shape), levels], axis=2).reshape(
        -1, 2, 384
    )
    estimates, details, stored = {}, {}, {}
    for index, center in enumerate(np.unique(site)):
        source = dev & (site != center)
        test = ~dev & (site == center)
        scores = level_scores(x, paired, y, source, test)
        if not extra:
            with np.load("outputs/picai_adc_level_head/predictions.npz") as original:
                np.testing.assert_array_equal(patient[test], original[center + "_test_ids"])
                for key, score in scores.items():
                    np.testing.assert_allclose(score, original[center + "_" + key], atol=1e-6)
        probabilities = []
        for j in (0, 1):
            values = StandardScaler().fit(x[source, j]).transform(x[:, j])
            head = logistic(0.01).fit(values[source], y[source])
            probabilities.append(head.predict_proba(values[test])[:, 1])
        scores["late384"] = np.mean(probabilities, axis=0)
        scores.update({key: v[test[~dev]] for key, v in decoder.items()})
        counts = bootstrap_counts(y[test], site[test], 5000, SEED + index)
        draws = np.vstack([np.ones(test.sum(), dtype=int), counts])
        stats = {k: ranks(y[test], s, draws) for k, s in scores.items()}
        for name, value in stats.items():
            assert np.isclose(value[0], roc_auc_score(y[test], scores[name]))
        estimates[center] = stats
        details[center] = dict(
            n=int(test.sum()),
            positive=int(y[test].sum()),
            train=int(source.sum()),
            auc={k: float(v[0]) for k, v in stats.items()},
        )
        stored[center + "_ids"] = patient[test]
        stored[center + "_y"] = y[test]
        stored.update({center + "_" + k: v for k, v in scores.items()})
    macro = {k: np.mean([s[k] for s in estimates.values()], axis=0) for k in scores}
    contrasts = {k: ci(macro["gpa_top2"] - v) for k, v in macro.items() if k != "gpa_top2"}
    if extra:
        contrasts["native_top2_minus_max"] = ci(macro["native_top2"] - macro["native_max"])
    np.savez_compressed(OUT / ("extra.npz" if extra else "base.npz"), **stored)
    return dict(
        centers=details, auroc={k: ci(v) for k, v in macro.items()}, gpa_top2_minus=contrasts
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    with threadpool_limits(2):
        report = dict(protocol_sha256=hashlib.sha256(PROTOCOL.read_bytes()).hexdigest(), seed=SEED)
        report["base"] = evaluate(False)
        report["extra"] = evaluate(True)
        (OUT / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + chr(10))
