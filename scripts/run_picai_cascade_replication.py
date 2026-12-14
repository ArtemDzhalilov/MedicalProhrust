"""Verify exact early exit and benchmark the ADC stage on a second PI-CAI block."""

import hashlib
import json
import time
from pathlib import Path

import numpy as np
import SimpleITK as sitk
import torch
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from medicalprohrust.models.provicnet import ProViCNetEncoder
from scripts.article_analysis import boot, ci, logistic, read
from scripts.extract_picai_center_adaptation import mean_feature
from scripts.picai_discordance import TE, TR, VA, data, threshold
from scripts.picai_early_exit import decide

COMBINED = Path("outputs/picai_combined")
OUT = Path("outputs/picai_cascade_replication")
PROTOCOL = Path("docs/picai_cascade_replication_protocol.md")
SEED = 13122026


def assess(t2, adc, scores, y, centers, cut):
    complete = scores >= cut
    result, needed = decide(t2, cut, lambda keep: adc[keep])
    np.testing.assert_array_equal(result, complete)
    sample = boot(y, centers)
    skip = ~needed
    return {
        "threshold": cut,
        "skipped": int(skip.sum()),
        "skip_rate": ci(sample @ skip.astype(float) / len(skip)),
        "decision_disagreements": int((result != complete).sum()),
        "true_positive": int((result & y).sum()),
        "false_positive": int((result & ~y).sum()),
        "centers": {
            center: {
                "skipped": int(skip[centers == center].sum()),
                "patients": int((centers == center).sum()),
            }
            for center in np.unique(centers)
        },
    }


@torch.inference_mode()
def timing(cases, t2, adc, cut, scaler, head):
    torch.set_num_threads(3)
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(1)
    encoder = ProViCNetEncoder("adc", device="cpu").eval()

    def infer(index):
        case = cases[index]
        vector = mean_feature(encoder, COMBINED / "volumes" / case / f"{case}_adc.mha")
        return head.predict_proba(scaler.transform(vector[None]))[:, 1]

    selected = np.random.default_rng(SEED).choice(len(cases), 40, replace=False)
    infer(selected[0])
    durations = {"full": [], "cascade": []}
    for iteration, index in enumerate(selected):
        order = ["full", "cascade"] if iteration % 2 == 0 else ["cascade", "full"]
        for method in order:
            start = time.perf_counter()
            if method == "full":
                prob = infer(index)
                result = ((prob + t2[index]) / 2)[0] >= cut
            else:
                result = decide(t2[[index]], cut, lambda _: infer(index))[0][0]
            durations[method].append(time.perf_counter() - start)
            assert result == ((adc[index] + t2[index]) / 2 >= cut)
            if method == "full":
                np.testing.assert_allclose(prob[0], adc[index], rtol=0, atol=2e-5)
        if (iteration + 1) % 10 == 0:
            print(f"Verified timing on {iteration + 1}/40 patients", flush=True)
    full, cascade = (np.array(durations[key]) for key in ("full", "cascade"))
    repeats = np.random.default_rng(SEED + 1).integers(0, len(full), (5000, len(full)))
    savings = 1 - cascade[repeats].sum(axis=1) / full[repeats].sum(axis=1)
    return {
        "patients": len(selected),
        "skipped": int((t2[selected] / 2 >= cut).sum()),
        "full_seconds": float(full.sum()),
        "cascade_seconds": float(cascade.sum()),
        "saved_fraction": [
            float(1 - cascade.sum() / full.sum()),
            *np.quantile(savings, [0.025, 0.975]).tolist(),
        ],
        "threads": 3,
    }


def main():
    known, features, _, _, labels, _, _ = data()
    cases = json.loads((COMBINED / "cases.json").read_text())
    patients = {case.split("_")[0] for case in cases}
    assert len(patients) == len(cases) == 235
    assert not patients & {case.split("_")[0] for case in known}
    metadata = {
        f"{row['patient_id']}_{row['study_id']}": row
        for row in read(Path("data/picai_metadata/marksheet.csv"))
    }
    predictions = [
        json.loads((COMBINED / "predictions" / f"{case}.json").read_text()) for case in cases
    ]
    scores = np.array([row["score"] for row in predictions])
    adc = np.array([row["adc"] for row in predictions])
    t2 = 2 * scores - adc
    assert np.isfinite(t2).all() and np.all((0 <= t2) & (t2 <= 1))
    assert np.isfinite(adc).all() and np.all((0 <= adc) & (adc <= 1))
    y = np.array([int(metadata[case]["case_ISUP"]) >= 2 for case in cases])
    centers = np.array([metadata[case]["center"] for case in cases])
    scaler = StandardScaler().fit(features[TR, 1])
    adc_model = logistic(0.01).fit(scaler.transform(features[TR, 1]), labels[TR])
    previous = json.loads(Path("outputs/picai_preservation/cascade.json").read_text())
    with np.load("outputs/picai_second_read/predictions.npz") as original:
        np.testing.assert_array_equal(known, original["cases"])
        held_out = np.r_[TE, VA]
        np.testing.assert_allclose(
            adc_model.predict_proba(scaler.transform(features[held_out, 1]))[:, 1],
            original["adc"][held_out],
            rtol=0,
            atol=2e-5,
        )
        np.testing.assert_allclose((original["t2"] + original["adc"]) / 2, original["score"])
        for target in ("80", "90"):
            reference_cut = threshold(labels[VA], original["score"][VA], int(target) / 100)
            np.testing.assert_allclose(reference_cut, previous[target]["threshold"], atol=2e-5)
    report = {
        "patients": len(cases),
        "positive": int(y.sum()),
        "seed": SEED,
        "protocol_sha256": hashlib.sha256(PROTOCOL.read_bytes()).hexdigest(),
        "thresholds": {
            target: assess(t2, adc, scores, y, centers, previous[target]["threshold"])
            for target in ("90", "80")
        },
    }
    OUT.mkdir(parents=True, exist_ok=True)
    print(json.dumps(report, indent=2), flush=True)
    report["timing"] = timing(cases, t2, adc, previous["90"]["threshold"], scaler, adc_model)
    (OUT / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + chr(10))


if __name__ == "__main__":
    with threadpool_limits(3):
        main()
