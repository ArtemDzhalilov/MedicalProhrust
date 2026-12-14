"""Measure ADC encoder cost in isolated processes, using only local PI-CAI volumes."""

import json
import platform
import resource
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import SimpleITK as sitk
import torch
from torch.nn import functional as F

from medicalprohrust.models.provicnet import ProViCNetEncoder
from scripts.article_volumes import CACHE, cohort
from scripts.run_picai_t2_native_head import volume_inputs

OUT = Path("outputs/picai_preservation")
LEVELS = {1: [2], 3: [0, 2, 4], 5: list(range(5))}


@torch.inference_mode()
def measure(n):
    torch.set_num_threads(3)
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(1)
    model = ProViCNetEncoder("adc", device="cpu").eval()
    cases = [r["case"] for r in cohort() if r["split"] == "test"][:11]
    assert len(set(cases)) == 11
    elapsed, forward, errors = [], [], []
    for case in cases:
        t = time.perf_counter()
        x, valid, z = volume_inputs(sitk.ReadImage(str(CACHE / (case + ".mha"))), series="adc")
        z = np.array(z)[LEVELS[n]]
        images = x[np.clip(z[:, None] + [-1, 0, 1], 0, len(x) - 1)]
        pos = torch.tensor([[i, len(x)] for i in z], dtype=torch.float32)
        w = F.avg_pool2d(F.interpolate(valid[z, None].float(), 448, mode="nearest"), 14).flatten(1)
        mid = time.perf_counter()
        tokens = model.forward_tokens(
            F.interpolate(images, 448, mode="bilinear", align_corners=False), pos
        )
        feat = ((tokens * w[:, :, None]).sum(1) / w.sum(1, keepdim=True)).numpy()
        end = time.perf_counter()
        elapsed.append(end - t)
        forward.append(end - mid)
        with np.load(Path("outputs/article_2026/features") / (case + ".npz")) as f:
            errors.append(float(np.max(abs(f["clean"][LEVELS[n]] - feat))))
        del tokens, feat
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return dict(
        levels=n,
        patients=10,
        elapsed_s=elapsed[1:],
        median_s=float(np.median(elapsed[1:])),
        median_forward_s=float(np.median(forward[1:])),
        peak_process_MiB=rss / (1048576 if sys.platform == "darwin" else 1024),
        max_feature_error=max(errors),
        threads=3,
        device=platform.machine(),
        torch=torch.__version__,
    )


if __name__ == "__main__":
    if len(sys.argv) > 1:
        print(json.dumps(measure(int(sys.argv[1]))))
    else:
        OUT.mkdir(exist_ok=True, parents=True)
        for n in [5, 3, 1]:
            result = subprocess.check_output(
                [sys.executable, "-W", "ignore", "-m", "scripts.picai_levels_benchmark", str(n)],
                text=True,
            )
            data = json.loads(result.strip().splitlines()[-1])
            (OUT / f"benchmark_{n}.json").write_text(json.dumps(data, indent=2))
            print(
                n, data["median_s"], data["peak_process_MiB"], data["max_feature_error"], flush=True
            )
