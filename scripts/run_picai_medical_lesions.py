"""Rank shared physical-grid candidates for significant prostate lesions."""

import argparse
import json
from pathlib import Path

import numpy as np
import SimpleITK as sitk
from scipy import ndimage as ndi
from threadpoolctl import threadpool_limits

from medicalprohrust.experiments.alignment import Alignment
from medicalprohrust.experiments.classical import logistic
from scripts.prepare_picai import write_json
from scripts.run_picai_center_adaptation import projected
from scripts.run_picai_t2_encoder_swap import orthogonal_predict
from scripts.run_picai_t2_selection import digest


def crop_image(path, reference, mode):
    image = sitk.ReadImage(str(path))
    affine = sitk.Transform()
    return sitk.GetArrayFromImage(
        sitk.Resample(image, reference, affine, mode, 0, sitk.sitkFloat32)
    )


def descriptors(volume, coordinates, gland):
    inside = volume[gland]
    scale = np.std(inside)
    z = (volume - np.mean(inside)) / max(scale, 1e-6)
    cols = [z[coordinates]]
    for size in (3, 5, 9):
        mean = ndi.uniform_filter(z, size)
        variance = np.maximum(ndi.uniform_filter(z**2, size) - mean**2, 0)
        cols.extend(
            filter_[coordinates]
            for filter_ in (
                mean,
                np.sqrt(variance),
                ndi.minimum_filter(z, size),
                ndi.maximum_filter(z, size),
            )
        )
    return np.column_stack(cols)


def load_case(row, args, *, coordinates=False):
    key = row["case"]
    t2_candidates = [d / f"{key}_t2w.mha" for d in args.t2]
    t2 = next((p for p in t2_candidates if p.is_file()), None)
    if t2 is None:
        raise ValueError("missing T2")
    adc = args.diffusion / f"{key}_adc.mha"
    hbv = args.diffusion / f"{key}_hbv.mha"
    gland_file = args.labels / "anatomical_delineations/whole_gland/AI/Bosma22b" / f"{key}.nii.gz"
    expert = args.labels / "csPCa_lesion_delineations/human_expert"
    contour = next(
        (
            expert / group / f"{key}.nii.gz"
            for group in ("Pooch25", "resampled")
            if (expert / group / f"{key}.nii.gz").is_file()
        ),
        None,
    )
    ref = sitk.ReadImage(str(gland_file))
    mask = sitk.GetArrayFromImage(ref) > 0
    bounds = np.array(np.where(mask))
    low = np.maximum(bounds.min(axis=1) - 5, 0)
    high = np.minimum(bounds.max(axis=1) + 6, mask.shape)
    region = tuple(slice(a, b) for a, b in zip(low, high))
    reference = sitk.RegionOfInterest(ref, (high - low)[::-1].tolist(), low[::-1].tolist())
    gland = mask[region]
    spacing = np.array(reference.GetSpacing()[::-1])
    stride = np.maximum(np.rint(6 / spacing).astype(int), 1)
    center = (bounds.min(axis=1) + bounds.max(axis=1)) // 2 - low
    axes = [np.arange(c % step, size, step) for c, step, size in zip(center, stride, gland.shape)]
    coords = np.array(np.meshgrid(*axes, indexing="ij")).reshape(3, -1)
    points = tuple(coords[:, gland[tuple(coords)]])
    if not len(points[0]):
        raise ValueError("empty candidate grid")
    components = np.zeros(gland.shape, dtype=int)
    count = 0
    if row["label"] == "1":
        if contour is None:
            raise ValueError("missing positive contour")
        tumor = crop_image(contour, reference, sitk.sitkNearestNeighbor) > 0
        if not tumor.any():
            raise ValueError("positive contour outside crop")
        components, count = ndi.label(tumor, structure=np.ones((3, 3, 3), dtype=int))
        distance, nearest = ndi.distance_transform_edt(
            ~tumor, sampling=spacing, return_indices=True
        )
        assignment = components[tuple(nearest[:, points[0], points[1], points[2]])]
        assignment[distance[points] > 3] = 0
    else:
        assignment = components[points]
    x = {}
    for name, path in (("t2", t2), ("adc", adc), ("hbv", hbv)):
        if name == "hbv" and not path.is_file():
            continue
        volume = crop_image(path, reference, sitk.sitkLinear)
        if not np.isfinite(volume).all() or np.mean(volume[gland] != 0) < 0.8:
            raise ValueError(f"{name} has inadequate gland coverage")
        x[name] = descriptors(volume, points, gland)
    if coordinates:
        xyz = np.asarray(points).T[:, ::-1] * np.asarray(reference.GetSpacing())
        direction = np.asarray(reference.GetDirection()).reshape(3, 3)
        return x, assignment, count, xyz @ direction.T + reference.GetOrigin()
    return x, assignment, count


def exact_froc(scores, test, offsets, weights, denom):
    """Count each lesion once and evaluate only attainable score thresholds."""
    true = np.zeros(len(scores), dtype=bool)
    for begin, end, (_, match, _) in zip(offsets[:-1], offsets[1:], test):
        values = scores[begin:end]
        for lesion in np.unique(match[match > 0]):
            candidates = np.flatnonzero(match == lesion)
            true[begin + candidates[np.argmax(values[candidates])]] = True
    order = np.argsort(-scores, kind="stable")
    ranks = np.r_[np.flatnonzero(np.diff(scores[order])), len(scores) - 1]
    patients = np.repeat(np.arange(len(test)), np.diff(offsets))[order]
    true = true[order]
    found = np.empty(len(weights))
    for start in range(0, len(weights), 64):
        batch = weights[start : start + 64]
        events = batch[:, patients]
        false_count = np.cumsum(events * ~true, axis=1)[:, ranks]
        true_count = np.cumsum(events * true, axis=1)[:, ranks]
        maximum = np.max(np.where(false_count <= len(test), true_count, 0), axis=1)
        found[start : start + len(batch)] = maximum / (batch @ denom)
    return found


def weighted_orthogonal_predict(source, target, weights, queries):
    a = np.average(source, axis=0, weights=weights)
    b = np.average(target, axis=0, weights=weights)
    covariance = ((source - a) * weights[:, None]).T @ (target - b)
    u, _, vt = np.linalg.svd(covariance, full_matrices=False)
    return (queries - a) @ (u @ vt) + b


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--t2", type=Path, nargs="+", required=True)
    parser.add_argument("--diffusion", type=Path, required=True)
    parser.add_argument("--weighted-lesions", action="store_true")
    args = parser.parse_args()
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(2)
    protocol = json.loads(args.protocol.read_text())
    loaded, exclusions = [], {}
    for row in protocol["development"] + protocol["test"]:
        if row["split"] == "val":
            continue
        try:
            loaded.append((row, *load_case(row, args)))
        except (RuntimeError, ValueError) as error:
            exclusions[row["case"]] = {
                "split": row["split"],
                "label": row["label"],
                "reason": str(error),
            }
    print(f"Extracted candidates from {len(loaded)} examinations", flush=True)
    if len({r["patient"] for r, *_ in loaded}) != len(loaded):
        raise ValueError("Duplicate patient")
    x = {
        name: np.concatenate([features[name] for _, features, _, _ in loaded])
        for name in ("t2", "adc")
    }
    test_flags = np.array([r["split"] == "test" for r, _, match, _ in loaded for _ in match])
    anchors = np.array(
        [
            r["split"] == "train" and "hbv" in features
            for r, features, match, _ in loaded
            for _ in match
        ]
    )
    labels = np.concatenate([match > 0 for _, _, match, _ in loaded])
    hbv_train = np.concatenate(
        [
            features["hbv"]
            for r, features, _, _ in loaded
            if r["split"] == "train" and "hbv" in features
        ]
    )
    with threadpool_limits(limits=2):
        t2, adc = (projected(x[name], ~test_flags) for name in ("t2", "adc"))
        hbv = projected(hbv_train, np.arange(len(hbv_train)))
        old = np.stack((t2[anchors], hbv), axis=1)
        gpa = Alignment("GPA", standardize=False).fit(old)
        common = gpa.transform(old).mean(axis=1)
        mapped = orthogonal_predict(adc[anchors], common, adc[test_flags])
        pair = orthogonal_predict(adc[anchors], t2[anchors], adc[test_flags])
        head = logistic(0.01).fit(t2[~test_flags], labels[~test_flags])
        direct = logistic(0.01).fit(adc[~test_flags], labels[~test_flags])
        base = head.decision_function(t2[test_flags])
        scores = {
            "t2": base,
            "native_fusion": (base + direct.decision_function(adc[test_flags])) / 2,
            "pair": (base + head.decision_function(pair)) / 2,
            "gpa": (base + head.decision_function(mapped @ gpa.rotations_[0].T)) / 2,
        }
        if args.weighted_lesions:
            mapped_weighted = weighted_orthogonal_predict(
                adc[anchors], common, 1 + 2 * labels[anchors], adc[test_flags]
            )
            scores["weighted_gpa"] = (
                base + head.decision_function(mapped_weighted @ gpa.rotations_[0].T)
            ) / 2
        test = [(r, match, count) for r, _, match, count in loaded if r["split"] == "test"]
        offsets = np.r_[0, np.cumsum([len(match) for _, match, _ in test])]
        denom = np.array([count for _, _, count in test])
        groups = np.array([f"{r['center']}_{r['label']}" for r, _, _ in test])
        rng = np.random.default_rng(20261222)
        weights = np.zeros((5001, len(test)), dtype=np.int16)
        weights[0] = 1
        for group in np.unique(groups):
            members = np.flatnonzero(groups == group)
            weights[1:, members] = rng.multinomial(
                len(members), np.full(len(members), 1 / len(members)), 5000
            )
        result, draws = {}, {}
        for name, predictions in scores.items():
            found = exact_froc(predictions, test, offsets, weights, denom)
            result[name] = float(found[0])
            draws[name] = found[1:]
        contrasts = {
            name: {
                "delta": result["gpa"] - result[name],
                "ci95": np.quantile(draws["gpa"] - draws[name], [0.025, 0.975]).tolist(),
            }
            for name in ("t2", "native_fusion", "pair")
        }
        if args.weighted_lesions:
            contrasts["weighted_minus_gpa"] = {
                "delta": result["weighted_gpa"] - result["gpa"],
                "ci95": np.quantile(draws["weighted_gpa"] - draws["gpa"], [0.025, 0.975]).tolist(),
            }
    args.output.mkdir(parents=True, exist_ok=True)
    name = "weighted_lesions" if args.weighted_lesions else "medical_lesions"
    provenance = {}
    if args.weighted_lesions:
        provenance["protocol_sha256"] = digest(Path("docs/picai_task_directed_protocol.md"))
    write_json(
        args.output / f"{name}.json",
        {
            "train": len(loaded) - len(test),
            "test": len(test),
            "lesions": int(denom.sum()),
            "covered_lesions": sum(len(set(match) - {0}) for _, match, _ in test),
            "test_candidates": int(offsets[-1]),
            "exclusions": exclusions,
            "sensitivity_at_one_false_candidate_per_exam": result,
            "contrasts": contrasts,
            **provenance,
        },
    )
    np.savez_compressed(
        args.output / f"{name}_scores.npz",
        **scores,
        offsets=offsets,
        counts=denom,
        assignments=np.concatenate([m for _, m, _ in test]),
        ids=np.array([r["case"] for r, _, _ in test]),
    )


if __name__ == "__main__":
    main()
