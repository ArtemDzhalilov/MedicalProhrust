"""Paired full versus sparse T2W using the published ProViCNet segmentation head."""

import argparse
import json
from pathlib import Path

import numpy as np
import SimpleITK as sitk
import torch
from sklearn.metrics import roc_auc_score
from torch import nn
from torch.nn import functional as F

from medicalprohrust.experiments.metrics import bootstrap_counts, weighted_rank_metrics
from medicalprohrust.models.provicnet import ProViCNetT2WEncoder
from scripts.prepare_picai import reference_grid, resample_study, write_csv, write_json
from scripts.run_picai_t2_pooling import read_csv

REVISION = "1b016ac90e4eb57f34114b33914f21ff079894f9"


def load_head(model):
    # conv_head8, pinned upstream revision above. The MIT notice is vendored with the encoder.
    head = nn.Module()
    head.segmentation_conv = nn.Sequential(
        nn.Upsample(scale_factor=2),
        nn.Conv2d(384, 128, 3, padding=1),
        nn.BatchNorm2d(128),
        nn.ReLU(),
        nn.Upsample(scale_factor=2),
        nn.Conv2d(128, 64, 3, padding=1),
        nn.BatchNorm2d(64),
        nn.ReLU(),
        nn.Upsample(scale_factor=2),
        nn.Conv2d(64, 4, 3, padding=1),
    )
    state = torch.load(model.checkpoint_path, map_location="cpu", weights_only=True, mmap=True)
    head.load_state_dict(
        {k.removeprefix("head."): v for k, v in state.items() if k.startswith("head.")}
    )
    return head.segmentation_conv.eval().to(model.device)


def volume_inputs(volume, *, series="t2w"):
    five, valid_five, _, grid = resample_study({series: volume}, series=series)
    ref = reference_grid(volume)
    full = sitk.Resample(volume, ref, sitk.Transform(), sitk.sitkLinear, 0, sitk.sitkFloat32)
    support = sitk.Image(volume.GetSize(), sitk.sitkUInt8) + 1
    support.CopyInformation(volume)
    support = sitk.Resample(
        support, ref, sitk.Transform(), sitk.sitkNearestNeighbor, 0, sitk.sitkUInt8
    )
    x = torch.from_numpy(sitk.GetArrayFromImage(full))
    mask = torch.from_numpy(sitk.GetArrayFromImage(support)).bool()
    pixels = torch.from_numpy(five[0][valid_five[0].astype(bool)])
    x = torch.where(mask, (x - pixels.mean()) / pixels.std(correction=0), 0.0)
    return x, mask, grid["z_indices"]


@torch.inference_mode()
def plane_scores(model, head, volume):
    x, valid, levels = volume_inputs(volume)
    depth = len(x)
    scores = []
    for start in range(0, depth, 5):
        centers = np.arange(start, min(start + 5, depth))
        triplets = np.clip(centers[:, None] + [-1, 0, 1], 0, depth - 1)
        images = F.interpolate(x[triplets], (448, 448), mode="bilinear", align_corners=False)
        positions = torch.tensor([[z, depth] for z in centers], dtype=torch.float32)
        tokens = model.forward_tokens(images.to(model.device), positions.to(model.device))
        maps = head(tokens.transpose(1, 2).reshape(-1, 384, 32, 32)).softmax(dim=1)[:, 3].cpu()
        inside = F.interpolate(valid[centers, None].float(), maps.shape[-2:], mode="nearest")[
            :, 0
        ].bool()
        scores.extend(
            float(torch.quantile(image[m], 0.99)) for image, m in zip(maps, inside, strict=True)
        )
    return max(scores), max(scores[z] for z in levels), depth


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--holdout", type=Path, required=True)
    parser.add_argument("--volumes", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="mps")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    cache = args.output / "cases"
    cache.mkdir(exist_ok=True)
    torch.set_num_threads(2)
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(1)
    rows = read_csv(args.holdout / "test_predictions.csv")
    model = ProViCNetT2WEncoder(device=args.device)
    head = load_head(model)
    result = []
    for i, row in enumerate(rows, 1):
        case = row["case"]
        path = cache / f"{case}.json"
        if not path.exists():
            volume = sitk.ReadImage(str(args.volumes / f"{case}_t2w.mha"))
            full, five, depth = plane_scores(model, head, volume)
            write_json(path, dict(full=full, five=five, depth=depth))
        result.append(
            dict(
                case=case,
                center=row["center"],
                label=row["label"],
                pooled=float(row["triplet"]),
                **json.loads(path.read_text()),
            )
        )
        if i % 20 == 0 or i == len(rows):
            print(f"Native maps ready for {i}/{len(rows)}", flush=True)
    write_csv(args.output / "test_predictions.csv", result)
    y = np.array([int(r["label"]) for r in result])
    counts = bootstrap_counts(y, [r["center"] for r in result], 10000, 20261212)
    auc, draws = {}, {}
    for key in ("full", "five", "pooled"):
        scores = np.array([r[key] for r in result])
        auc[key] = roc_auc_score(y, scores)
        draws[key] = weighted_rank_metrics(y, scores, counts)[0]
    contrasts = {}
    for first, second in (("full", "five"), ("five", "pooled")):
        contrasts[f"{first}_minus_{second}"] = dict(
            difference=auc[first] - auc[second],
            paired_95_ci=np.quantile(draws[first] - draws[second], [0.025, 0.975]).tolist(),
        )
    write_json(
        args.output / "summary.json",
        dict(
            patients=len(rows),
            positive=int(y.sum()),
            upstream_revision=REVISION,
            checkpoint_sha256=model.checkpoint_sha256,
            auroc=auc,
            contrasts=contrasts,
        ),
    )


if __name__ == "__main__":
    main()
