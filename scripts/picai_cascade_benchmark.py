"""Measure the ADC stage in a paired comparison. T2 scores are already available."""

import json
import time

import numpy as np
import SimpleITK as sitk
import torch
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from torch.nn import functional as F

from medicalprohrust.models.provicnet import ProViCNetEncoder
from scripts.article_volumes import CACHE
from scripts.picai_early_exit import decide
from scripts.picai_levels_benchmark import LEVELS
from scripts.picai_preservation import OUT, SEED, head, read_features, scale, thresholds
from scripts.run_picai_t2_native_head import volume_inputs


@torch.inference_mode()
def main():
    torch.set_num_threads(3)
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(1)
    t, levels, _, _, _, y, c, cases = read_features()
    tr, te, val = np.arange(180), np.arange(180, 475), np.arange(475, 535)
    z = scale(t, tr)
    pt = head(z, y, tr)(z)
    scaler = StandardScaler().fit(levels[tr].mean(1))
    a = scaler.transform(levels.mean(1))
    adc = head(a, y, tr)
    full = (pt + adc(a)) / 2
    threshold = thresholds(y[val], full[val])["90"]
    model = ProViCNetEncoder("adc", device="cpu").eval()

    def infer(i):
        x, valid, z = volume_inputs(sitk.ReadImage(str(CACHE / (cases[i] + ".mha"))), series="adc")
        z = np.array(z)[LEVELS[5]]
        images = x[np.clip(z[:, None] + [-1, 0, 1], 0, len(x) - 1)]
        pos = torch.tensor([[j, len(x)] for j in z], dtype=torch.float32)
        w = F.avg_pool2d(F.interpolate(valid[z, None].float(), 448, mode="nearest"), 14).flatten(1)
        tok = model.forward_tokens(
            F.interpolate(images, 448, mode="bilinear", align_corners=False), pos
        )
        feats = ((tok * w[:, :, None]).sum(1) / w.sum(1, keepdim=True)).numpy()
        return adc(scaler.transform(feats.mean(0, dtype=float, keepdims=True)))

    infer(tr[0])
    selected = np.random.default_rng(SEED).choice(te, 40, replace=False)
    times = {"all": [], "cascade": []}
    skipped = 0
    for j, i in enumerate(selected):
        for k in ["all", "cascade"] if j % 2 == 0 else ["cascade", "all"]:
            start = time.perf_counter()
            if k == "all":
                pred = (pt[i] + infer(i)[0]) / 2 >= threshold
            else:
                result, needed = decide(pt[[i]], threshold, lambda _: infer(i))
                pred = result[0]
                skipped += int(not needed[0])
            times[k].append(time.perf_counter() - start)
            assert pred == (full[i] >= threshold)
        if j % 10 == 9:
            print("verified", j + 1, flush=True)
    total = {k: sum(v) for k, v in times.items()}
    result = dict(
        patients=len(selected),
        skipped=skipped,
        decision_changes=0,
        threshold=threshold,
        total_ADC_seconds=total,
        saved_fraction=1 - total["cascade"] / total["all"],
        threads=3,
        seed=SEED,
    )
    (OUT / "cascade_timing.json").write_text(json.dumps(result, indent=2))
    print(result)


if __name__ == "__main__":
    with threadpool_limits(3):
        main()
