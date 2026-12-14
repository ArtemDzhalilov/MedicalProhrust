"""Audit lesion ranking with fixed Task-Aware GPA rotations and expert contours."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import SimpleITK as sitk
import torch
from scipy.spatial import cKDTree
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from medicalprohrust.experiments.metrics import bootstrap_counts
from medicalprohrust.models.provicnet import ProViCNetEncoder
from scripts.picai_lesion_gpa_extract import extract, paths
from scripts.run_picai_t2_native_head import load_head
from scripts.run_picai_task_aware_gpa import (
    LOCAL,
    C,
    ci,
    load_panel,
    logistic,
    representation,
)
from scripts.run_picai_task_aware_gpa import OUT as PRIOR

OUT = Path("outputs/picai_task_aware_contours")
PROTOCOL = Path("docs/picai_task_aware_gpa_contours.md")


def cases():
    for extra, block in ((False, "base"), (True, "extra")):
        keys, patients, y, sites = load_panel(extra, {})
        yield (
            block,
            [
                (case, patient, site)
                for case, patient, label, site in zip(
                    keys[180:], patients[180:], y[180:], sites[180:], strict=True
                )
                if label == 1
            ],
        )


def score_cases(shard, shards):
    OUT.mkdir(exist_ok=True, parents=True)
    (OUT / "scores").mkdir(exist_ok=True)
    models = [ProViCNetEncoder(k, device="cpu").eval() for k in ("t2w", "adc")]
    heads = [load_head(m) for m in models]
    keys, _, y, sites = load_panel(False, {})
    means = np.stack(
        [
            np.load(LOCAL / "pairs" / f"{case}.npz")["features"].mean(0, dtype=float)
            for case in keys[:180]
        ]
    )
    packs = {}
    with np.load(PRIOR / "parameters.npz") as params:
        for site in np.unique(sites):
            mean = params[site + "_standardizer_mean_"]
            scale = params[site + "_standardizer_scale_"]
            pca = params[site + "_pca"]
            source = sites[:180] != site
            t, a = np.einsum("...md,mdk->...mk", (means[source] - mean) / scale, pca).transpose(
                1, 0, 2
            )
            rotations = np.concatenate(
                [[params[site + "_start"], params[site + "_task"]], params[site + "_shuffled"]]
            )
            heads_fit = [
                logistic(C).fit(representation(t, a, r), y[:180][source]) for r in rotations
            ]
            packs[site] = (mean, scale, pca, rotations, heads_fit)
    entries = [(b, *entry) for b, group in cases() for entry in group]
    for i, (block, case, patient, site) in enumerate(entries[shard::shards], 1):
        output = OUT / "scores" / f"{case}.npz"
        if output.exists():
            continue
        views = [extract(p, m, h) for p, m, h in zip(paths(case), models, heads, strict=True)]
        pairs = []
        for j in (0, 1):
            idx = np.argsort(-views[j][2], kind="stable")[:26]
            _, other = cKDTree(views[1 - j][1]).query(views[j][1][idx])
            pairs.extend(zip(idx, other) if j == 0 else zip(other, idx))
        pairs = np.array(pairs)
        listed = np.stack([v[0][pairs[:, j]] for j, v in enumerate(views)], axis=1)
        with np.load(LOCAL / "pairs" / f"{case}.npz") as f:
            np.testing.assert_allclose(listed, f["features"], rtol=0, atol=2e-5)
        mean, scale, pca, rotations, heads_fit = packs[site]
        t, a = np.einsum("...md,mdk->...mk", (listed - mean) / scale, pca).transpose(1, 0, 2)
        patch = np.stack(
            [
                h.decision_function(representation(t, a, r))
                for h, r in zip(heads_fit, rotations, strict=True)
            ]
        )
        with np.load(PRIOR / f"{block}.npz") as f:
            k = np.flatnonzero(f[site + "_ids"] == patient).item()
            expected = np.r_[f[site + "_gpa"][k], f[site + "_task"][k], f[site + "_shuffled"][:, k]]
        np.testing.assert_allclose(
            torch.sigmoid(torch.tensor(patch.mean(1))).numpy(), expected, atol=1e-8
        )
        _, keep = np.unique(pairs, axis=0, return_index=True)
        keep = np.sort(keep)
        txyz, axyz = (v[1][pairs[keep, j]] for j, v in enumerate(views))
        score_decoder = np.mean([v[2][pairs[keep, j]] for j, v in enumerate(views)], axis=0)
        temp = output.with_suffix(".part.npz")
        np.savez_compressed(
            temp,
            coords=txyz,
            distance=np.linalg.norm(txyz - axyz, axis=1),
            decoder=score_decoder,
            patch=patch[:, keep],
        )
        temp.replace(output)
        if i % 10 == 0:
            print("Scored", i, flush=True)


def contour(case, points, root, hashes):
    for folder, threshold in (("Pooch25", 1), ("resampled", 2)):
        file = root / "csPCa_lesion_delineations/human_expert" / folder / f"{case}.nii.gz"
        if not file.is_file():
            continue
        b = file.read_bytes()
        assert (
            hashlib.sha1(f"blob {len(b)}\0".encode() + b).hexdigest()
            == hashes[str(file.relative_to(root))]
        )
        im = sitk.ReadImage(str(file))
        a = sitk.GetArrayFromImage(im) >= threshold
        if not a.any():
            continue
        direction = np.array(im.GetDirection()).reshape(3, 3)
        voxel = np.floor(
            (points - im.GetOrigin()) @ direction / np.array(im.GetSpacing()) + 0.5
        ).astype(int)[:, ::-1]
        valid = np.all((voxel >= 0) & (voxel < np.array(a.shape)), axis=1)
        hit = np.zeros(len(points), bool)
        hit[valid] = a[tuple(voxel[valid].T)]
        return valid, hit
    return None


def interval(rows, index, seed):
    if not rows:
        return None
    site = np.array([r["site"] for r in rows])
    counts = np.vstack(
        [np.ones(len(rows)), bootstrap_counts(np.zeros(len(rows), int), site, 5000, seed)]
    )
    values = np.stack([r[index] for r in rows])
    estimates = counts @ values / len(rows)
    names = ("gpa", "task", "shuffled", "decoder")
    result = {name: ci(estimates[:, i]) for i, name in enumerate(names)}
    for j in (0, 2, 3):
        result["task_minus_" + names[j]] = ci(estimates[:, 1] - estimates[:, j])
    return result


def evaluate(root, hashes_path):
    tree = json.loads(hashes_path.read_text())["tree"]
    hashes = {entry["path"]: entry["sha"] for entry in tree if entry["type"] == "blob"}
    report = dict(protocol_sha256=hashlib.sha256(PROTOCOL.read_bytes()).hexdigest())
    for i, (block, group) in enumerate(cases()):
        rows = []
        for case, patient, site in group:
            with np.load(OUT / "scores" / f"{case}.npz") as f:
                labels = contour(case, f["coords"], root, hashes)
                if labels is None:
                    continue
                valid, hit = labels
                scores = np.vstack([f["patch"], f["decoder"]])
                row = dict(
                    case=case,
                    patient=patient,
                    site=site,
                    valid=int(valid.sum()),
                    inside=int(hit.sum()),
                )

                def collapse(values):
                    return [
                        float(values[0]),
                        float(values[1]),
                        float(values[2:-1].mean()),
                        float(values[-1]),
                    ]

                row["top1"] = (
                    collapse(hit[valid][np.argmax(scores[:, valid], axis=1)])
                    if valid.any()
                    else [0] * 4
                )
                for name, keep in (("auc", valid), ("near_auc", valid & (f["distance"] <= 5))):
                    if hit[keep].any() and (~hit[keep]).any():
                        row[name] = collapse(
                            np.array([roc_auc_score(hit[keep], p[keep]) for p in scores])
                        )
                rows.append(row)
        summary = dict(
            positive=len(group), contour=len(rows), with_inside=sum(r["inside"] > 0 for r in rows)
        )
        for name in ("auc", "near_auc", "top1"):
            kept = [r for r in rows if name in r]
            summary[name] = dict(n=len(kept), estimates=interval(kept, name, 140811 + i))
        report[block] = summary
        (OUT / f"{block}_patients.json").write_text(json.dumps(rows, indent=2))
    (OUT / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--score", action="store_true")
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--labels", type=Path, default=Path("/tmp/picai-labels-audit"))
    parser.add_argument("--hashes", type=Path, default=Path("/tmp/picai-labels-pinned.json"))
    args = parser.parse_args()
    torch.set_num_threads(3)
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(1)
    with threadpool_limits(1):
        if args.score:
            assert 0 <= args.shard < args.shards
            score_cases(args.shard, args.shards)
        else:
            evaluate(args.labels, args.hashes)
