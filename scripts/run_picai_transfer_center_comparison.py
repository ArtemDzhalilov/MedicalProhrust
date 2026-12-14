"""Compare the original and transferred head on the same held-out patients."""

import hashlib
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from medicalprohrust.experiments.alignment import Alignment
from medicalprohrust.experiments.classical import logistic
from scripts.article_analysis import base, boot, ci, ranks
from scripts.run_picai_alignment_quality import project, rotation

OUTPUT = Path("outputs/picai_transfer_center_comparison")
PROTOCOL = Path("docs/picai_transfer_center_comparison_protocol.md")
SEED = 703112


def crossing_pairs(scores, y):
    a, b = (
        np.sign(score[y == 1, None] - score[None, y == 0])
        for score in (scores["source_t2"], scores["transferred_adc"])
    )
    return {
        "total": int(a.size),
        "correct_to_wrong": int(np.count_nonzero((a > 0) & (b < 0))),
        "wrong_to_correct": int(np.count_nonzero((a < 0) & (b > 0))),
        "ties_in_either": int(np.count_nonzero((a == 0) | (b == 0))),
    }


def main():
    rows, features, labels, centers = base()
    development = np.array([row["split"] == "train" for row in rows])
    assert development.sum() == 180 and (~development).sum() == 295
    contrasts = {
        "transferred_minus_source": ("transferred_adc", "source_t2"),
        "transferred_minus_direct_adc": ("transferred_adc", "direct_adc"),
    }
    rng = np.random.default_rng(SEED)
    stats, by_center, stored = {}, {}, {}
    with threadpool_limits(limits=2):
        for center in np.unique(centers):
            source = development & (centers != center)
            test = ~development & (centers == center)
            y = labels[test]
            t2, test_t2 = project(features[source, 0], features[test, 0])
            adc, test_adc = project(features[source, 1], features[test, 1])
            hbv = project(features[source, 2])[0]
            views = np.stack((t2, hbv), axis=1)
            gpa = Alignment("GPA", standardize=False).fit(views)
            aligned = gpa.transform(views)
            t2_head = logistic(0.01).fit(aligned[:, 0], labels[source])
            adc_head = logistic(0.01).fit(adc, labels[source])
            adapter = rotation(adc, aligned.mean(axis=1), np.ones(len(adc)))
            scores = {
                "source_t2": t2_head.decision_function(test_t2 @ gpa.rotations_[0]),
                "transferred_adc": t2_head.decision_function(test_adc @ adapter),
                "direct_adc": adc_head.decision_function(test_adc),
            }
            draws = boot(y, centers[test])
            estimates = {name: ranks(y, values, draws) for name, values in scores.items()}
            order = np.r_[0, rng.permutation(len(draws) - 1) + 1]
            stats[center] = {name: values[order] for name, values in estimates.items()}
            by_center[center] = {
                "train": int(source.sum()),
                "test": int(test.sum()),
                "positive": int(y.sum()),
                "auroc": {name: ci(values) for name, values in estimates.items()},
                "paired_delta": {
                    name: ci(estimates[a] - estimates[b]) for name, (a, b) in contrasts.items()
                },
                "crossing_pairs": crossing_pairs(scores, y),
            }
            patient_ids = np.array([row["patient"] for row in rows])
            stored[f"{center}_source_ids"] = patient_ids[source]
            stored[f"{center}_test_ids"] = patient_ids[test]
            stored[f"{center}_test_labels"] = y
            stored.update({f"{center}_{name}": values for name, values in scores.items()})

    macro = {name: np.mean([site[name] for site in stats.values()], axis=0) for name in scores}
    report = {
        "test": int((~development).sum()),
        "protocol_sha256": hashlib.sha256(PROTOCOL.read_bytes()).hexdigest(),
        "seed": SEED,
        "macro_auroc": {name: ci(values) for name, values in macro.items()},
        "paired_delta": {name: ci(macro[a] - macro[b]) for name, (a, b) in contrasts.items()},
        "centers": by_center,
    }
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    np.savez_compressed(OUTPUT / "predictions.npz", **stored)


if __name__ == "__main__":
    main()
