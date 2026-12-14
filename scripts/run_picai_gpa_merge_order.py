"""Compare the three possible first pairs of hierarchical GPA on PI-CAI."""

import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score
from threadpoolctl import threadpool_limits

from medicalprohrust.experiments.metrics import bootstrap_counts, weighted_rank_metrics
from scripts.article_analysis import base, ci
from scripts.run_picai_gpa_four_variants import OUT as PREVIOUS
from scripts.run_picai_gpa_four_variants import hierarchical_views, project
from scripts.run_picai_task_aware_gpa import probability

OUT = Path("outputs/picai_gpa_merge_order")
PROTOCOL = Path("docs/picai_gpa_merge_order_protocol.md")
ORDERS = {"adc_hbv_first": (1, 2), "t2_adc_first": (0, 1), "t2_hbv_first": (0, 2)}
REFERENCE = "adc_hbv_first"


def main():
    rows, x, y, site = base()
    ids = np.array([r["patient"] for r in rows])
    dev = np.array([r["split"] == "train" for r in rows])
    assert len(set(ids)) == 475 and dev.sum() == 180 and y[~dev].sum() == 90
    by_center, stats, stored = {}, {}, {}
    with np.load(PREVIOUS / "predictions.npz") as reference:
        for index, center in enumerate(np.unique(site)):
            source = dev & (site != center)
            test = ~dev & (site == center)
            np.testing.assert_array_equal(ids[test], reference[center + "_ids"])
            np.testing.assert_array_equal(y[test], reference[center + "_y"])
            z = project(x, source)
            counts = np.vstack(
                [
                    np.ones(test.sum(), dtype=int),
                    bootstrap_counts(y[test], site[test], 5000, 198427 + index),
                ]
            )
            stats[center] = {}
            center_report = dict(n=int(test.sum()), positive=int(y[test].sum()), methods={})
            for name, pair in ORDERS.items():
                values = hierarchical_views(z, source, pair).mean(1)
                p = probability(values[source], y[source], values[test])
                reversed_values = hierarchical_views(z, source, pair[::-1]).mean(1)
                reverse_p = probability(reversed_values[source], y[source], reversed_values[test])
                np.testing.assert_allclose(p, reverse_p, atol=1e-8, rtol=0)
                if name == REFERENCE:
                    np.testing.assert_allclose(p, reference[center + "_hierarchy"], atol=1e-10)
                auc, ap = weighted_rank_metrics(y[test], p, counts)
                assert np.isclose(auc[0], roc_auc_score(y[test], p))
                assert np.isclose(ap[0], average_precision_score(y[test], p))
                stats[center][name] = dict(auroc=auc, ap=ap)
                center_report["methods"][name] = dict(auroc=float(auc[0]), ap=float(ap[0]))
                stored[f"{center}_{name}"] = p
            by_center[center] = center_report
            stored[f"{center}_ids"], stored[f"{center}_y"] = ids[test], y[test]
            stored[f"{center}_source_ids"] = ids[source]
    macro = {
        name: {
            metric: np.mean([s[name][metric] for s in stats.values()], axis=0)
            for metric in ("auroc", "ap")
        }
        for name in ORDERS
    }
    delta = {}
    for name in ORDERS:
        if name == REFERENCE:
            continue
        differences = {k: v - macro[REFERENCE][k] for k, v in macro[name].items()}
        delta[name] = {k: ci(v) for k, v in differences.items()}
        delta[name]["auroc_bonferroni"] = np.quantile(
            differences["auroc"][1:], [0.0125, 0.9875]
        ).tolist()
    report = dict(
        protocol_sha256=hashlib.sha256(PROTOCOL.read_bytes()).hexdigest(),
        reference=REFERENCE,
        centers=by_center,
        delta=delta,
        macro={k: {m: ci(v) for m, v in metrics.items()} for k, metrics in macro.items()},
    )
    OUT.mkdir(exist_ok=True, parents=True)
    (OUT / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    np.savez_compressed(OUT / "predictions.npz", **stored)


if __name__ == "__main__":
    with threadpool_limits(2):
        main()
