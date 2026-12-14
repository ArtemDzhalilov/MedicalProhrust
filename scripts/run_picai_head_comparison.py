"""Compare linear and nonlinear heads on identical held-out patients."""

import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits

from medicalprohrust.experiments.alignment import Alignment
from medicalprohrust.experiments.classical import logistic
from scripts.article_analysis import base, boot, ci, ranks

OUT = Path("outputs/picai_head_comparison")
PROTOCOL = Path("docs/picai_head_comparison_protocol.md")


def main():
    rows, features, labels, centers = base()
    features = features[:, :2]
    development = np.array([row["split"] == "train" for row in rows])
    assert development.sum() == 180 and (~development).sum() == 295
    contrasts = {
        "nonlinear_minus_linear_on_gpa": ("gpa_rbf", "gpa_linear"),
        "gpa_minus_concat_with_rbf": ("gpa_rbf", "concat_rbf"),
    }
    exploratory = {
        "gpa_minus_mean_with_linear": ("gpa_linear", "mean_linear"),
        "gpa_minus_concat_with_linear": ("gpa_linear", "concat_linear"),
        "gpa_linear_minus_concat_rbf": ("gpa_linear", "concat_rbf"),
    }
    rng = np.random.default_rng(5512026)
    stats, predictions = {}, {}
    with threadpool_limits(limits=2):
        for center in np.unique(centers):
            source = development & (centers != center)
            test = ~development & (centers == center)
            y = labels[test]
            gpa = Alignment("GPA", pca_dim=16).fit(features[source])
            raw = Alignment("RAW", pca_dim=16).fit(features[source])
            aligned = gpa.transform(features).mean(1)
            unaligned = raw.transform(features)
            representations = {
                "gpa": aligned,
                "mean": unaligned.mean(1),
                "concat": unaligned.reshape(len(features), -1),
            }
            scores = {}
            for name, matrix in representations.items():
                for head_name, head in (("linear", logistic(0.01)), ("rbf", SVC(C=1))):
                    head.fit(matrix[source], labels[source])
                    scores[f"{name}_{head_name}"] = head.decision_function(matrix[test])
            draws = boot(y, centers[test])
            order = np.r_[0, rng.permutation(len(draws) - 1) + 1]
            stats[center] = {
                key: ranks(y, values, draws)[order] for key, values in scores.items()
            }
            ids = np.array([row["patient"] for row in rows])
            predictions[f"{center}_test_ids"] = ids[test]
            predictions[f"{center}_source_ids"] = ids[source]
            predictions[f"{center}_test_labels"] = y
            predictions.update({f"{center}_{name}": p for name, p in scores.items()})

    macro = {name: np.mean([s[name] for s in stats.values()], axis=0) for name in scores}
    report = {
        "n": int((~development).sum()),
        "protocol_sha256": hashlib.sha256(PROTOCOL.read_bytes()).hexdigest(),
        "macro_auroc": {name: ci(values) for name, values in macro.items()},
        "paired_delta": {name: ci(macro[a] - macro[b]) for name, (a, b) in contrasts.items()},
        "paired_delta_post_hoc": {
            name: ci(macro[a] - macro[b]) for name, (a, b) in exploratory.items()
        },
        "centers": {
            center: {name: float(values[0]) for name, values in site.items()}
            for center, site in stats.items()
        },
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + chr(10))
    np.savez_compressed(OUT / "predictions.npz", **predictions)


if __name__ == "__main__":
    main()
