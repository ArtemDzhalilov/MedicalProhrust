"""Fixed image perturbations and regional pooling on the same axial triplets."""

import time
from pathlib import Path

import numpy as np
import SimpleITK as sitk
import torch
from torch.nn import functional as F

from medicalprohrust.models.provicnet import ProViCNetEncoder
from scripts.article_volumes import CACHE, cohort
from scripts.run_picai_t2_native_head import load_head, volume_inputs

OUT = Path("outputs/article_2026/features")


@torch.inference_mode()
def extract(path, test, model, head):
    im = sitk.ReadImage(str(path))
    x, valid, z = volume_inputs(im, series="adc")
    triples = x[np.clip(np.array(z)[:, None] + [-1, 0, 1], 0, len(x) - 1)]
    pos = torch.tensor([[i, len(x)] for i in z], dtype=torch.float32, device=model.device)
    mask = F.interpolate(valid[z, None].float(), 448, mode="nearest")
    weights = F.avg_pool2d(mask, 14).flatten(1)

    def tokens(a):
        return model.forward_tokens(
            F.interpolate(a, 448, mode="bilinear", align_corners=False).to(model.device), pos
        )

    def pool(t):
        return ((t.cpu() * weights[:, :, None]).sum(1) / weights.sum(1, keepdim=True)).numpy()

    t = tokens(triples)
    prob = (
        F.avg_pool2d(head(t.transpose(1, 2).reshape(-1, 384, 32, 32)).softmax(1), 8)
        .flatten(2)
        .cpu()
    )
    gland = (1 - prob[:, 0]) * weights
    cancer = prob[:, 3] * weights
    flat = t.cpu().reshape(-1, 384)
    result = dict(
        clean=pool(t),
        gland=(flat.T @ gland.flatten() / gland.sum()).numpy(),
        local=flat[cancer.flatten().topk(52).indices].mean(0).numpy(),
        peak=float(cancer.max()),
        spacing=im.GetSpacing(),
        depth=len(x),
    )
    if test:
        g = torch.Generator().manual_seed(int(path.stem.split("_")[0]) + 1312)
        noise = torch.randn(x.shape, generator=g)[
            np.clip(np.array(z)[:, None] + [-1, 0, 1], 0, len(x) - 1)
        ]
        h, w = triples.shape[-2:]

        def blur(a):
            k = torch.arange(-6, 7, dtype=torch.float32)
            k = torch.softmax(-k.square() / 8, 0)
            return F.conv2d(
                F.pad(a, [6] * 4, "reflect"),
                torch.outer(k, k)[None, None].repeat(3, 1, 1, 1),
                groups=3,
            )

        corrupt = dict(
            noise=triples + 0.3 * noise * valid[z, None],
            blur=blur(triples),
            lowres=F.interpolate(
                F.avg_pool2d(triples, 4), (h, w), mode="bilinear", align_corners=False
            ),
            shift=F.pad(triples[:, :, :, :-16], (16, 0)),
        )
        for key, a in corrupt.items():
            result[key] = pool(tokens(a)).mean(0)
    return result


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(4)
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(1)
    model = ProViCNetEncoder("adc", device="mps" if torch.backends.mps.is_available() else "cpu")
    head = load_head(model)
    print(model.device, flush=True)
    start = time.time()
    for i, r in enumerate(cohort()):
        dst = OUT / (r["case"] + ".npz")
        if dst.exists():
            continue
        path = CACHE / (r["case"] + ".mha")
        if not path.exists():
            raise FileNotFoundError(path)
        res = extract(path, r["split"] == "test", model, head)
        assert all(np.isfinite(v).all() for v in res.values())
        np.savez_compressed(dst, **res)
        if i % 20 == 0:
            print(i + 1, round(time.time() - start, 1), flush=True)


if __name__ == "__main__":
    main()
