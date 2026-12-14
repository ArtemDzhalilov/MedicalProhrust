"""Compare patient-level mean heads and weakly supervised ADC level scores."""

import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from scipy.special import expit
from threadpoolctl import threadpool_limits

from medicalprohrust.experiments.alignment import Alignment
from medicalprohrust.experiments.classical import logistic
from scripts.article_analysis import ROOT, base, boot, ci, ranks, read
from scripts.run_picai_t2_pooling import fit_slice_head

OUT = Path("outputs/picai_adc_level_head")
PROTOCOL = Path("docs/picai_adc_level_head_protocol.md")
CONTROLS = Path("docs/picai_adc_level_head_controls.md")
SEED = 8512026


def slice_heads(features, labels, source, test):
    head = logistic(0.01).fit(features[source].mean(axis=1), labels[source])
    coef, intercept = fit_slice_head(features[source], labels[source], 0.01, "top2", head)
    test_level = features[test] @ coef + intercept
    top_two = np.sort(test_level, axis=1)[:, -2:]
    return head.decision_function(features[test].mean(axis=1)), top_two.mean(axis=1)


def level_scores(patient_features, paired, labels, source, test):
    gpa = Alignment("GPA", pca_dim=16).fit(patient_features[source])
    raw = Alignment("RAW", pca_dim=16).fit(patient_features[source])
    aligned = gpa.transform(paired).astype(float).reshape(-1, 5, 2, 16)
    unaligned = raw.transform(paired).astype(float).reshape(-1, 5, 2, 16)
    variants = {
        "gpa": aligned.mean(axis=2),
        "unaligned": unaligned.mean(axis=2),
        "concat": unaligned.reshape(len(labels), 5, 32),
    }
    scores = {}
    for name, levels in variants.items():
        mean, top2 = slice_heads(levels, labels, source, test)
        scores[f"{name}_mean"] = mean
        scores[f"{name}_top2"] = top2
    t2 = unaligned[:, 0, 0]
    t2_head = logistic(0.01).fit(t2[source], labels[source])
    t2_prob = t2_head.predict_proba(t2[test])[:, 1]
    adc_mean, adc_top2 = slice_heads(unaligned[:, :, 1], labels, source, test)
    scores["late_mean"] = (t2_prob + expit(adc_mean)) / 2
    scores["late_top2"] = (t2_prob + expit(adc_top2)) / 2
    return scores


def main():
    rows, features, labels, centers = base()
    patient_features = features[:, :2]
    development = np.array([row["split"] == "train" for row in rows])
    assert development.sum() == 180 and (~development).sum() == 295
    adc_levels, adc_native = [], {}
    for row in rows:
        with np.load(ROOT / "features" / f"{row['case']}.npz") as cache:
            adc_levels.append(cache["clean"].astype(float))
            adc_native[row["case"]] = float(cache["peak"])
    adc_levels = np.stack(adc_levels)
    assert adc_levels.shape == (len(rows), 5, 384)
    np.testing.assert_allclose(adc_levels.mean(1), patient_features[:, 1], atol=1e-4)
    paired = np.stack(
        [np.broadcast_to(patient_features[:, 0, None], adc_levels.shape), adc_levels], axis=2
    )
    paired = paired.reshape(-1, 2, 384)
    contrasts = {
        "concat_top2_minus_mean": ("concat_top2", "concat_mean"),
        "gpa_top2_minus_concat_top2": ("gpa_top2", "concat_top2"),
        "gpa_top2_minus_unaligned_top2": ("gpa_top2", "unaligned_top2"),
        "gpa_top2_minus_mean": ("gpa_top2", "gpa_mean"),
    }
    late_contrasts = {
        "gpa_top2_minus_late_top2": ("gpa_top2", "late_top2"),
        "gpa_top2_minus_late_mean": ("gpa_top2", "late_mean"),
    }

    torch.set_num_threads(1)
    rng = np.random.default_rng(SEED)
    subset_rng = np.random.default_rng(SEED + 1)
    stats, predictions, subset = {}, {}, {}
    native_t2 = {
        row["case"]: row for row in read(Path("outputs/picai_t2_native_head/test_predictions.csv"))
    }
    with threadpool_limits(limits=2):
        for center in np.unique(centers):
            source = development & (centers != center)
            test = ~development & (centers == center)
            y = labels[test]
            scores = level_scores(patient_features, paired, labels, source, test)
            draws = boot(y, centers[test])
            order = np.r_[0, rng.permutation(len(draws) - 1) + 1]
            stats[center] = {
                name: ranks(y, values, draws)[order] for name, values in scores.items()
            }
            ids = np.array([row["patient"] for row in rows])
            predictions[f"{center}_test_ids"] = ids[test]
            predictions[f"{center}_source_ids"] = ids[source]
            predictions[f"{center}_test_labels"] = y
            predictions.update({f"{center}_{name}": values for name, values in scores.items()})

            keys = np.array([row["case"] for row in rows])[test]
            available = np.array([case in native_t2 for case in keys])
            cases = keys[available]
            assert all(native_t2[case]["center"] == center for case in cases)
            assert np.array_equal(
                np.array([int(native_t2[case]["label"]) for case in cases]), y[available]
            )
            native_t = np.array([float(native_t2[case]["five"]) for case in cases])
            native_a = np.array([adc_native[case] for case in cases])
            common = {
                name: scores[name][available] for name in ("gpa_top2", "gpa_mean", "late_top2")
            }
            common.update(
                native_t2=native_t, native_adc=native_a, native_mean=(native_t + native_a) / 2
            )
            sample = boot(y[available], centers[test][available])
            order = np.r_[0, subset_rng.permutation(len(sample) - 1) + 1]
            subset[center] = {
                name: ranks(y[available], value, sample)[order] for name, value in common.items()
            }
            predictions[f"{center}_native_mask"] = available
            predictions.update(
                {
                    f"{center}_{name}": value
                    for name, value in common.items()
                    if name.startswith("native_")
                }
            )

    macro = {name: np.mean([s[name] for s in stats.values()], axis=0) for name in scores}
    native_macro = {name: np.mean([s[name] for s in subset.values()], axis=0) for name in common}
    native_count = sum(predictions[f"{center}_native_mask"].sum() for center in subset)
    assert native_count == len(native_t2) == 196
    report = {
        "patients": int((~development).sum()),
        "protocol_sha256": hashlib.sha256(PROTOCOL.read_bytes()).hexdigest(),
        "controls_sha256": hashlib.sha256(CONTROLS.read_bytes()).hexdigest(),
        "macro_auroc": {name: ci(values) for name, values in macro.items()},
        "paired_delta": {name: ci(macro[a] - macro[b]) for name, (a, b) in contrasts.items()},
        "paired_delta_late_controls": {
            name: ci(macro[a] - macro[b]) for name, (a, b) in late_contrasts.items()
        },
        "native_subset": {
            "n": int(native_count),
            "macro_auroc": {name: ci(values) for name, values in native_macro.items()},
            "gpa_top2_minus_native_mean": ci(
                native_macro["gpa_top2"] - native_macro["native_mean"]
            ),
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
