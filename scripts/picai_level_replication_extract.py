"""Cache five level features and pretrained decoder scores for the second block."""

import json
from pathlib import Path

import numpy as np
import SimpleITK as sitk
import torch
from torch.nn import functional as F

from medicalprohrust.models.provicnet import ProViCNetEncoder
from scripts.run_picai_t2_native_head import load_head, volume_inputs

DATA = Path("outputs/picai_combined")
OUT = Path("outputs/picai_level_replication")


@torch.inference_mode()
def extract(path, model, head):
    x, valid, levels = volume_inputs(sitk.ReadImage(str(path)), series=model.sequence)
    neighbors = np.clip(np.asarray(levels)[:, None] + [-1, 0, 1], 0, len(x) - 1)
    images = F.interpolate(x[neighbors], 448, mode="bilinear", align_corners=False)
    positions = torch.tensor([[z, len(x)] for z in levels], dtype=torch.float32)
    tokens = model.forward_tokens(images, positions)
    support = valid[levels, None].float()
    weights = F.avg_pool2d(F.interpolate(support, 448, mode="nearest"), 14).flatten(1)
    vectors = (tokens * weights[:, :, None]).sum(1) / weights.sum(1, keepdim=True)
    maps = head(tokens.transpose(1, 2).reshape(-1, 384, 32, 32)).softmax(1)[:, 3]
    mask = F.interpolate(support, maps.shape[-2:], mode="nearest")[:, 0].bool()
    scores = [float(torch.quantile(m[v], 0.99)) for m, v in zip(maps, mask, strict=True)]
    return vectors.numpy(), np.array(scores)


def main():
    torch.set_num_threads(4)
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(1)
    cache = OUT / "features"
    cache.mkdir(parents=True, exist_ok=True)
    models = {k: ProViCNetEncoder(k, device="cpu").eval() for k in ("t2w", "adc")}
    heads = {k: load_head(net) for k, net in models.items()}
    cases = json.loads((DATA / "cases.json").read_text())
    for i, case in enumerate(cases, 1):
        target = cache / f"{case}.npz"
        if target.exists():
            continue
        result = {}
        for key, model in models.items():
            path = DATA / "volumes" / case / f"{case}_{key}.mha"
            result[key], result[key + "_scores"] = extract(path, model, heads[key])
        assert all(np.isfinite(v).all() for v in result.values())
        tmp = target.with_suffix(".part.npz")
        np.savez_compressed(tmp, **result)
        tmp.replace(target)
        if i % 25 == 0 or i == len(cases):
            print(i, flush=True)


if __name__ == "__main__":
    main()
