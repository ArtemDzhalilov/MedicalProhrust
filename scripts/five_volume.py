"""PI-CAI only. Keep top local descriptors, never retain extra images."""

import hashlib
import json
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import SimpleITK as sitk
import torch
from torch.nn import functional as F

from scripts.article_analysis import base
from scripts.local_confirmation import META
from scripts.local_confirmation import OUT as REF
from scripts.picai_lesion_gpa_extract import (
    ProViCNetEncoder,
    load_head,
    paths,
    reference_grid,
    volume_inputs,
)
from scripts.picai_remote import FOLDS, extract_members

OUT = Path("outputs/five_hypotheses")
SERIES = ("t2w", "adc", "hbv")


@torch.inference_mode()
def candidates(path, m, head):
    im = sitk.ReadImage(str(path))
    ref = reference_grid(im)
    x, mask, _ = volume_inputs(im, series=m.sequence)
    chunks = []
    for start in range(0, len(x), 8):
        levels = np.arange(start, min(start + 8, len(x)))
        nb = np.clip(levels[:, None] + [-1, 0, 1], 0, len(x) - 1)
        images = F.interpolate(x[nb], 224, mode="bilinear", align_corners=False)
        z = m.forward_tokens(
            images, torch.tensor([[j, len(x)] for j in levels], dtype=torch.float32)
        )
        maps = head(z.transpose(1, 2).reshape(-1, 384, 16, 16)).softmax(1)[:, 3]
        valid = F.interpolate(mask[levels, None].float(), maps.shape[-2:], mode="nearest")[:, 0]
        scores = F.avg_pool2d(maps * valid, 8).numpy().ravel()
        scores[F.avg_pool2d(valid, 8).numpy().ravel() < 0.99] = -1
        idx = np.argsort(-scores, kind="stable")[:26]
        chunks.append((scores[idx], z.reshape(-1, 384)[idx].numpy(), idx + start * 256))
    s, t, ind = [np.concatenate(v) for v in zip(*chunks, strict=True)]
    best = np.argsort(-s, kind="stable")[:26]
    assert s[best].min() >= 0 and np.isfinite(t[best]).all()
    k = ind[best]
    step = ref.GetSize()[0] / 16
    grid = np.stack([(k % 16 + 0.5) * step - 0.5, (k // 16 % 16 + 0.5) * step - 0.5, k // 256], 1)
    xyz = ref.GetOrigin() + (grid * ref.GetSpacing()) @ np.array(ref.GetDirection()).reshape(3, 3).T
    return t[best], xyz, s[best], len(x)


def main():
    torch.set_num_threads(3)
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(1)
    target = OUT / "volume"
    target.mkdir(exist_ok=True, parents=True)
    cases = [r["case"] for r in base()[0]] + list(
        json.loads((REF / "augmented_lock.json").read_text())
    )
    assert len(set(cases)) == 644
    todo = [k for k in cases if not (target / (k + ".npz")).exists()]
    if not todo:
        return
    index = {}
    for i in range(5):
        d = json.loads((META / f"fold{i}_index.json").read_text())
        assert (d["archive_size"], d["published_md5"]) == FOLDS[i]
        for e in d["entries"]:
            index[Path(e["name"]).name] = d, e
    models = [ProViCNetEncoder(s, device="cpu").eval() for s in SERIES]
    for m in models:
        m.image_size = 224
    heads = [load_head(m) for m in models]
    with TemporaryDirectory(dir=OUT) as tmp, ThreadPoolExecutor(5) as pool:

        def get(k):
            loc = Path(tmp) / k
            loc.mkdir()
            src = {}
            try:
                src.update(dict(zip(SERIES[:2], paths(k), strict=True)))
            except StopIteration:
                pass
            src["hbv"] = Path("/tmp/picai-center-adaptation-volumes") / (k + "_hbv.mha")
            if "t2w" not in src:
                src["t2w"] = Path("/tmp/picai-audit-volumes") / (k + "_t2w.mha")
            entries = {}
            hashes = {}
            for s in SERIES:
                d, e = index[k + "_" + s + ".mha"]
                if s in src and src[s].exists():
                    b = src[s].read_bytes()
                    if zlib.crc32(b) == e["crc32"]:
                        hashes[s] = hashlib.sha256(b).hexdigest()
                        continue
                entries[s] = e
                src[s] = loc / (s + ".mha")
            hashes.update(extract_members(d, entries, loc))
            return src, hashes, loc

        for start in range(0, len(todo), 24):
            batch = todo[start : start + 24]
            for k, (src, hashes, loc) in zip(batch, pool.map(get, batch), strict=True):
                views = [
                    candidates(src[s], m, h) for s, m, h in zip(SERIES, models, heads, strict=True)
                ]
                t, xyz, scores, depth = [np.stack(v) for v in zip(*views, strict=True)]
                temp = target / (k + ".part.npz")
                np.savez_compressed(
                    temp,
                    t=t,
                    xyz=xyz,
                    scores=scores,
                    depth=depth,
                    hashes=[hashes[s] for s in SERIES],
                )
                temp.replace(target / (k + ".npz"))
                for p in loc.glob("*.mha"):
                    p.unlink()
            print(min(start + 24, len(todo)), flush=True)


if __name__ == "__main__":
    main()
