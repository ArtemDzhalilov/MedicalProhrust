"""Compare five T2W slices across the full field of view and within the prostate."""

import argparse
import csv
from collections import Counter
from pathlib import Path

import numpy as np
import SimpleITK as sitk

from scripts.prepare_picai import (
    LEVEL_QUANTILES,
    METADATA,
    ROOT,
    prostate_planes,
    resample_study,
    same_axial_planes,
    same_grid,
    select_studies,
    write_csv,
    write_json,
)


def levels_from_geometry(depth, prostate):
    """Geometry-only comparison on the published native T2W mask grid."""
    quantiles = np.asarray(LEVEL_QUANTILES)
    full_levels = np.rint(quantiles * (depth - 1)).astype(int)
    eligible = np.flatnonzero(prostate)
    fallback = len(eligible) < len(quantiles)
    gland_levels = (
        full_levels if fallback else eligible[np.rint(quantiles * (len(eligible) - 1)).astype(int)]
    )
    if len(set(full_levels)) != len(quantiles):
        raise ValueError("Too few native T2W planes")
    return full_levels, gland_levels, fallback


def lesion_count_by_plane(lesion, classes):
    """Count distinct connected regions for each grade, using face connectivity."""
    values = sitk.GetArrayViewFromImage(lesion)
    z, y, x = np.nonzero(values)
    if not z.size:
        raise ValueError("Empty expert mask on a clinically positive examination")
    grades = np.unique(values[z, y, x])
    if not np.isin(grades, classes).all():
        raise ValueError("Unexpected value in the expert lesion mask")
    crop = values[:, y.min() : y.max() + 1, x.min() : x.max() + 1]
    regions = []
    for grade in grades:
        components = sitk.ConnectedComponent(
            sitk.GetImageFromArray((crop == grade).astype(np.uint8))
        )
        component_values = sitk.GetArrayViewFromImage(components)
        count = int(component_values.max())
        on_planes = np.zeros((count, values.shape[0]), dtype=bool)
        z, y, x = np.nonzero(component_values)
        on_planes[component_values[z, y, x] - 1, z] = True
        regions.extend(on_planes)
    return np.stack(regions)


def selected_fields(components, full, gland, fallback):
    return dict(
        full_levels=" ".join(map(str, full)),
        gland_levels=" ".join(map(str, gland)),
        gland_fallback=int(fallback),
        full_lesions=int(components[:, full].any(axis=1).sum()),
        gland_lesions=int(components[:, gland].any(axis=1).sum()),
    )


def audit_case(key, labels, path):
    expert = labels / "csPCa_lesion_delineations" / "human_expert"
    source = "Pooch25" if (expert / "Pooch25" / f"{key}.nii.gz").is_file() else "resampled"
    lesion = sitk.ReadImage(str(expert / source / f"{key}.nii.gz"))
    gland = sitk.ReadImage(
        str(
            labels / "anatomical_delineations" / "whole_gland" / "AI" / "Bosma22b" / f"{key}.nii.gz"
        )
    )
    if not same_axial_planes(lesion, gland):
        raise ValueError("Lesion and gland masks do not share physical T2W planes")
    prostate = prostate_planes(gland, gland)
    components = lesion_count_by_plane(lesion, (1,) if source == "Pooch25" else (2, 3, 4, 5))
    full, selected, fallback = levels_from_geometry(lesion.GetSize()[2], prostate)
    geometry = selected_fields(components, full, selected, fallback)

    record = dict(
        case=key,
        lesion_source=source,
        components=len(components),
        different_in_plane_grid=int(not same_grid(lesion, gland)),
        **geometry,
    )
    verified = None
    if path is not None:
        image = sitk.ReadImage(str(path))
        if not same_axial_planes(lesion, image) or not same_grid(gland, image):
            raise ValueError("Published mask grids differ from the actual T2W volume")
        full_grid = resample_study({"t2w": image}, series="t2w")[3]
        gland_grid = resample_study({"t2w": image}, series="t2w", prostate_mask=gland)[3]
        verified = dict(
            case=key,
            lesion_source=source,
            components=len(components),
            **selected_fields(
                components,
                full_grid["z_indices"],
                gland_grid["z_indices"],
                gland_grid["prostate_selection_fallback"],
            ),
            constant_plane_fallback=int(full_grid["constant_plane_fallback"]),
        )
    return record, verified


def summarize(rows):
    if not rows:
        return None
    before = np.array([row["full_lesions"] for row in rows]) > 0
    after = np.array([row["gland_lesions"] for row in rows]) > 0
    delta = after.astype(int) - before.astype(int)
    bootstrap = (
        np.random.default_rng(20261111)
        .choice(delta, size=(10000, len(rows)), replace=True)
        .mean(axis=1)
    )
    return dict(
        examinations=len(rows),
        full_hit_examinations=int(before.sum()),
        gland_hit_examinations=int(after.sum()),
        gain_examinations=int((delta == 1).sum()),
        loss_examinations=int((delta == -1).sum()),
        paired_difference_percentage_points=float(100 * delta.mean()),
        paired_bootstrap_ci_percentage_points=(
            100 * np.quantile(bootstrap, [0.025, 0.975])
        ).tolist(),
        lesion_components=sum(row["components"] for row in rows),
        full_hit_components=sum(row["full_lesions"] for row in rows),
        gland_hit_components=sum(row["gland_lesions"] for row in rows),
        gland_fallbacks=sum(row["gland_fallback"] for row in rows),
        annotation_sources=dict(Counter(row["lesion_source"] for row in rows)),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", type=Path, required=True, help="Pinned picai_labels checkout")
    parser.add_argument(
        "--volumes", type=Path, help="Optional directory of actual *_t2w.mha volumes"
    )
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/picai_slice_coverage")
    args = parser.parse_args()
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(1)
    with (METADATA / "marksheet.csv").open(newline="") as stream:
        cases = select_studies(list(csv.DictReader(stream)))
    volume_paths = (
        {path.stem.removesuffix("_t2w"): path for path in args.volumes.glob("*_t2w.mha")}
        if args.volumes
        else {}
    )
    geometry_rows, verified_rows, failures = [], [], []
    positives = [case for case in cases if case["case_csPCa"] == "YES"]
    for case in positives:
        key = f"{case['patient_id']}_{case['study_id']}"
        try:
            geometry, verified = audit_case(key, args.labels, volume_paths.get(key))
        except (ValueError, RuntimeError) as error:
            failures.append(dict(case=key, error=str(error)))
            continue
        geometry_rows.append(geometry)
        if verified is not None:
            verified_rows.append(verified)
    args.output.mkdir(parents=True, exist_ok=True)
    for name, rows in (("t2w_mask_grid", geometry_rows), ("t2w_verified_volumes", verified_rows)):
        if rows:
            write_csv(args.output / f"{name}.csv", rows)
    geometry_levels = {
        row["case"]: (row["full_levels"], row["gland_levels"]) for row in geometry_rows
    }
    report = dict(
        positive_examinations=len(positives),
        geometry_only=summarize(geometry_rows),
        verified_native_volumes=summarize(verified_rows),
        geometry_disagreements=sum(
            (row["full_levels"], row["gland_levels"]) != geometry_levels[row["case"]]
            for row in verified_rows
        ),
        different_in_plane_grids=sum(row["different_in_plane_grid"] for row in geometry_rows),
        failures=failures,
    )
    write_json(args.output / "summary.json", report)
    print(args.output / "summary.json")
    if failures:
        raise SystemExit("Some cases failed the mask geometry or coverage checks")


if __name__ == "__main__":
    main()
