"""Pair decoder-selected MRI patches by physical position."""

import argparse
import json
from pathlib import Path

import numpy as np
import SimpleITK as sitk
import torch
from scipy.spatial import cKDTree
from torch.nn import functional as F

from medicalprohrust.models.provicnet import ProViCNetEncoder
from scripts.article_volumes import CACHE, cohort
from scripts.picai_level_replication_extract import DATA
from scripts.prepare_picai import reference_grid
from scripts.run_picai_t2_native_head import load_head, volume_inputs

OUT = Path("outputs/picai_lesion_gpa")


def paths(case):
    folder = DATA / "volumes" / case
    if folder.is_dir():
        return [folder / f"{case}_{k}.mha" for k in ("t2w", "adc")]
    name = case + "_t2w.mha"
    t2 = next(
        Path(d) / name
        for d in ("/tmp/picai-diagnostic-volumes", "/tmp/picai-triplet-holdout-volumes")
        if (Path(d) / name).exists()
    )
    return [t2, CACHE / (case + ".mha")]


@torch.inference_mode()
def extract(path, model, head):
    image = sitk.ReadImage(str(path))
    ref = reference_grid(image)
    x, valid, levels = volume_inputs(image, series=model.sequence)
    neighbors = np.clip(np.asarray(levels)[:, None] + [-1, 0, 1], 0, len(x) - 1)
    images = F.interpolate(x[neighbors], 448, mode="bilinear", align_corners=False)
    positions = torch.tensor([[z, len(x)] for z in levels], dtype=torch.float32)
    tokens = model.forward_tokens(images, positions)
    maps = head(tokens.transpose(1, 2).reshape(-1, 384, 32, 32)).softmax(1)[:, 3]
    mask = F.interpolate(valid[levels, None].float(), maps.shape[-2:], mode="nearest")[:, 0].bool()
    scores = np.array([float(torch.quantile(m[v], 0.99)) for m, v in zip(maps, mask, strict=True)])
    confidence = F.avg_pool2d(maps * mask, 8).numpy().ravel()
    keep = F.avg_pool2d(mask.float(), 8).numpy().ravel() >= 0.99
    z, y, u = np.meshgrid(levels, np.arange(32), np.arange(32), indexing="ij")
    step = ref.GetSize()[0] / 32
    grid = np.stack([(u + 0.5) * step - 0.5, (y + 0.5) * step - 0.5, z], axis=-1).reshape(-1, 3)
    coords = (
        ref.GetOrigin() + (grid * ref.GetSpacing()) @ np.array(ref.GetDirection()).reshape(3, 3).T
    )
    return tokens.numpy().reshape(-1, 384)[keep], coords[keep], confidence[keep], scores


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    args = parser.parse_args()
    assert 0 <= args.shard < args.shards
    torch.set_num_threads(3)
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(1)
    cache = OUT / "pairs"
    cache.mkdir(parents=True, exist_ok=True)
    models = [ProViCNetEncoder(k, device="cpu").eval() for k in ("t2w", "adc")]
    heads = [load_head(m) for m in models]
    rows = cohort()
    cases = (
        [r["case"] for r in rows if r["split"] == "train"]
        + json.loads((DATA / "cases.json").read_text())
        + [r["case"] for r in rows if r["split"] == "test"]
    )
    assert len(set(cases)) == len(cases) == 710
    for i, case in enumerate(cases[args.shard :: args.shards], 1):
        target = cache / (case + ".npz")
        if target.exists():
            continue
        views = [extract(p, m, h) for p, m, h in zip(paths(case), models, heads, strict=True)]
        pairs, distances = [], []
        for j in (0, 1):
            tokens, xyz, conf, _ = views[j]
            other, coords, _, _ = views[1 - j]
            indices = np.argsort(-conf, kind="stable")[:26]
            dist, closest = cKDTree(coords).query(xyz[indices])
            pair = np.stack([tokens[indices], other[closest]], axis=1)
            pairs.append(pair if j == 0 else pair[:, ::-1])
            distances.extend(dist)
        a = np.concatenate(pairs)
        scores = np.stack([v[3] for v in views])
        assert a.shape == (52, 2, 384) and np.isfinite(a).all() and np.isfinite(scores).all()
        tmp = target.with_suffix(".part.npz")
        np.savez_compressed(tmp, features=a, distances=distances, scores=scores)
        tmp.replace(target)
        if i % 50 == 0:
            print(i, flush=True)


if __name__ == "__main__":
    main()
