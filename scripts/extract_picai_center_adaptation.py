"""Extract each diffusion series independently on the frozen center protocol."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import SimpleITK as sitk
import torch

from medicalprohrust.models.provicnet import CHECKPOINTS, ProViCNetEncoder
from scripts.run_picai_t2_native_head import volume_inputs
from scripts.run_picai_t2_sampling_context import encode


@torch.inference_mode()
def mean_feature(model, path):
    volume = sitk.ReadImage(str(path))
    x, valid, levels = volume_inputs(volume, series=model.sequence)
    neighbors = np.asarray(levels)[:, None] + [-1, 0, 1]
    clipped = np.clip(neighbors, 0, len(x) - 1)
    return encode(model, x[clipped], valid[levels], levels, len(x)).mean(axis=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("output", "volumes", "adc-checkpoint", "hbv-checkpoint"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--device", default="mps")
    args = parser.parse_args()
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(1)
    torch.set_num_threads(2)
    protocol = json.loads((args.output / "protocol.json").read_text())
    pool = set().union(*map(set, protocol["pools"].values()))
    cases = {r["case"] for r in protocol["development"] + protocol["test"]}
    pending = {(case, "adc") for case in cases} | {(case, "hbv") for case in pool}
    count = len(pending)
    models, changed = {}, time.monotonic()
    weights = {"adc": args.adc_checkpoint, "hbv": args.hbv_checkpoint}
    cache = args.output / "features"
    cache.mkdir(exist_ok=True)
    while pending:
        for case, series in sorted(pending):
            target = cache / f"{case}_{series}.npy"
            volume = args.volumes / f"{case}_{series}.mha"
            if not target.is_file():
                if not volume.is_file():
                    continue
                if series not in models:
                    if (
                        not weights[series].is_file()
                        or weights[series].stat().st_size != CHECKPOINTS[series]["bytes"]
                    ):
                        continue
                    models[series] = ProViCNetEncoder(
                        series, checkpoint=weights[series], device=args.device
                    )
                feature = mean_feature(models[series], volume)
                tmp = target.with_suffix(".tmp.npy")
                np.save(tmp, feature)
                tmp.replace(target)
            pending.remove((case, series))
            changed = time.monotonic()
            if (count - len(pending)) % 25 == 0 or not pending:
                print(
                    f"Extracted {count - len(pending)}/{count} diffusion representations",
                    flush=True,
                )
        if pending:
            if time.monotonic() - changed > 900:
                raise TimeoutError(f"{len(pending)} MRI inputs still missing")
            time.sleep(2)


if __name__ == "__main__":
    main()
