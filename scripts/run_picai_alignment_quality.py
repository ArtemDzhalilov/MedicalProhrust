"""Evaluate weighted ADC alignment under fixed simulated resolution loss."""

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import SimpleITK as sitk
import torch
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from torch.nn import functional as F

from medicalprohrust.experiments.alignment import Alignment
from medicalprohrust.experiments.classical import logistic
from medicalprohrust.models.provicnet import ProViCNetEncoder
from scripts.article_analysis import ROOT, base, boot, ci, ranks
from scripts.article_volumes import CACHE
from scripts.run_picai_t2_native_head import volume_inputs

OUTPUT = Path("outputs/picai_alignment_quality")
PROTOCOL = Path("docs/picai_alignment_quality_protocol.md")
WEIGHTS = {"unweighted": 1.0, "weighted": 0.25, "drop_lowres": 0.0}
SEED = 45192026


def project(train, *queries):
    scaler = StandardScaler().fit(train)
    projection = PCA(n_components=16, svd_solver="full").fit(scaler.transform(train))
    return tuple(projection.transform(scaler.transform(view)) for view in (train, *queries))


def rotation(adc, reference, weight):
    left, _, right = np.linalg.svd(adc.T @ (reference * weight[:, None]))
    return left @ right


@torch.inference_mode()
def extract_lowres(case, model):
    image = sitk.ReadImage(str(CACHE / f"{case}.mha"))
    x, valid, levels = volume_inputs(image, series="adc")
    triples = x[np.clip(np.array(levels)[:, None] + [-1, 0, 1], 0, len(x) - 1)]
    positions = torch.tensor(
        [[i, len(x)] for i in levels], dtype=torch.float32, device=model.device
    )
    mask = F.interpolate(valid[levels, None].float(), 448, mode="nearest")
    weights = F.avg_pool2d(mask, 14).flatten(1)
    reduced = F.interpolate(
        F.avg_pool2d(triples, 4), triples.shape[-2:], mode="bilinear", align_corners=False
    )
    inputs = F.interpolate(reduced, 448, mode="bilinear", align_corners=False).to(model.device)
    tokens = model.forward_tokens(inputs, positions).cpu()
    return ((tokens * weights[:, :, None]).sum(1) / weights.sum(1, keepdim=True)).numpy().mean(0)


def load_adc(rows):
    cache = OUTPUT / "calibration_lowres"
    cache.mkdir(parents=True, exist_ok=True)
    missing = [
        row
        for row in rows
        if row["split"] == "train" and not (cache / f"{row['case']}.npy").exists()
    ]
    if missing:
        torch.set_num_threads(4)
        sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(1)
        model = ProViCNetEncoder(
            "adc", device="mps" if torch.backends.mps.is_available() else "cpu"
        )
        example = next(row["case"] for row in rows if row["split"] == "test")
        with np.load(ROOT / "features" / f"{example}.npz") as reference:
            np.testing.assert_allclose(
                extract_lowres(example, model), reference["lowres"], rtol=0.005, atol=0.002
            )
        for i, row in enumerate(missing, start=1):
            case = row["case"]
            values = extract_lowres(case, model)
            if not np.isfinite(values).all():
                raise ValueError(f"Nonfinite calibration features for {case}")
            temporary = cache / f"{case}.part"
            with temporary.open("wb") as file:
                np.save(file, values)
            os.replace(temporary, cache / f"{case}.npy")
            if i % 20 == 0 or i == len(missing):
                print(f"Calibration ADC features: {i}/{len(missing)}", flush=True)
    clean, lowres = [], []
    for row in rows:
        with np.load(ROOT / "features" / f"{row['case']}.npz") as features:
            clean.append(features["clean"].mean(axis=0))
            if row["split"] == "test":
                lowres.append(features["lowres"])
            else:
                lowres.append(np.load(cache / f"{row['case']}.npy"))
    return np.stack(clean), np.stack(lowres)


def main():
    rows, representations, labels, centers = base()
    development = np.array([row["split"] == "train" for row in rows])
    assert development.sum() == 180 and (~development).sum() == 295
    clean, lowres = load_adc(rows)
    assert clean.shape == lowres.shape == (len(rows), 384)
    assert np.isfinite(clean).all() and np.isfinite(lowres).all()

    sites, stored = {}, {}
    rng = np.random.default_rng(SEED)
    with threadpool_limits(limits=2):
        for site in np.unique(centers):
            source = np.flatnonzero(development & (centers != site))
            test = np.flatnonzero(~development & (centers == site))
            t2, hbv = (project(representations[source, series])[0] for series in (0, 2))
            views = np.stack((t2, hbv), axis=1)
            gpa = Alignment("GPA", standardize=False).fit(views)
            aligned = gpa.transform(views)
            reference = aligned.mean(axis=1)
            head = logistic(0.01).fit(aligned[:, 0], labels[source])
            predictions = {
                f"{method}_{query}": []
                for method in (*WEIGHTS, "native_adc")
                for query in ("clean", "lowres")
            }
            calibration_masks = []
            for _ in range(10):
                damaged = np.zeros(len(source), dtype=bool)
                for source_site in np.unique(centers[source]):
                    group = np.flatnonzero(centers[source] == source_site)
                    damaged[rng.choice(group, len(group) // 2, replace=False)] = True
                calibration_masks.append(damaged)
                mixed = np.where(damaged[:, None], lowres[source], clean[source])
                fit, clean_test, lowres_test = project(mixed, clean[test], lowres[test])
                direct = logistic(0.01).fit(fit, labels[source])
                maps = {
                    key: rotation(fit, reference, np.where(damaged, weight, 1.0))
                    for key, weight in WEIGHTS.items()
                }
                for query, values in (("clean", clean_test), ("lowres", lowres_test)):
                    predictions[f"native_adc_{query}"].append(direct.decision_function(values))
                    for method, matrix in maps.items():
                        predictions[f"{method}_{query}"].append(
                            head.decision_function(values @ matrix)
                        )
            sample = boot(labels[test], centers[test])
            sites[site] = {
                key: np.mean([ranks(labels[test], score, sample) for score in values], axis=0)
                for key, values in predictions.items()
            }
            stored[f"{site}_test_cases"] = np.array([rows[i]["case"] for i in test])
            stored[f"{site}_source_cases"] = np.array([rows[i]["case"] for i in source])
            stored[f"{site}_damaged"] = np.stack(calibration_masks)
            stored[f"{site}_test_labels"] = labels[test]
            stored.update({f"{site}_{key}": np.stack(value) for key, value in predictions.items()})

    # Keep index zero as the point estimate and resample each center independently.
    order = {
        site: np.r_[0, rng.permutation(len(next(iter(stats.values()))) - 1) + 1]
        for site, stats in sites.items()
    }
    macro = {
        key: np.mean([stats[key][order[site]] for site, stats in sites.items()], axis=0)
        for key in predictions
    }
    pairs = {
        "primary_weighted_minus_unweighted_lowres": ("weighted_lowres", "unweighted_lowres"),
        "weighted_minus_unweighted_clean": ("weighted_clean", "unweighted_clean"),
        "weighted_minus_drop_lowres": ("weighted_lowres", "drop_lowres_lowres"),
        "weighted_minus_native_adc_lowres": ("weighted_lowres", "native_adc_lowres"),
    }
    report = {
        "development": int(development.sum()),
        "test": int((~development).sum()),
        "test_positive": int(labels[~development].sum()),
        "seed": SEED,
        "protocol_sha256": hashlib.sha256(PROTOCOL.read_bytes()).hexdigest(),
        "macro_auroc": {key: ci(value) for key, value in macro.items()},
        "paired_delta": {key: ci(macro[a] - macro[b]) for key, (a, b) in pairs.items()},
        "center_auroc": {
            site: {key: float(value[0]) for key, value in stats.items()}
            for site, stats in sites.items()
        },
    }
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    np.savez_compressed(OUTPUT / "predictions.npz", **stored)


if __name__ == "__main__":
    main()
