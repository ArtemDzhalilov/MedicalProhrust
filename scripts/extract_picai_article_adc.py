"""Rebuild the 99 added ADC representations from the pinned public PI-CAI fold."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import SimpleITK as sitk
import torch

from medicalprohrust.models.provicnet import ProViCNetEncoder
from scripts.extract_picai_center_adaptation import mean_feature
from scripts.picai_remote import FOLDS, extract_member
from scripts.prepare_picai import METADATA
from scripts.run_picai_t2_pooling import read_csv


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("previous_predictions", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    cases = {row["case"] for row in read_csv(args.previous_predictions)}
    index = json.loads((METADATA / "fold4_index.json").read_text())
    if (index["archive_size"], index["published_md5"]) != FOLDS[4]:
        raise ValueError("The archive index does not match the pinned public release")
    members = {Path(row["name"]).name: row for row in index["entries"]}
    names = sorted(f"{case}_adc" for case in cases)
    if len(cases) != 99 or not all(f"{name}.mha" in members for name in names):
        raise ValueError("The expansion requires 99 ADC volumes from the pinned fold 4")
    cache = args.output / "expansion_adc"
    cache.mkdir(parents=True, exist_ok=True)
    pending = [name for name in names if not (cache / f"{name}.npy").is_file()]
    if pending:
        sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(1)
        torch.set_num_threads(2)
        model = ProViCNetEncoder("adc", device=args.device)
        with TemporaryDirectory(prefix="picai-article-adc-") as temp, ThreadPoolExecutor(4) as pool:
            for start in range(0, len(pending), 4):
                jobs = {}
                for name in pending[start : start + 4]:
                    volume = Path(temp) / f"{name}.mha"
                    jobs[volume] = pool.submit(extract_member, index, members[volume.name], volume)
                for volume, job in jobs.items():
                    job.result()
                    path = cache / f"{volume.stem}.npy"
                    tmp = path.with_suffix(".tmp.npy")
                    np.save(tmp, mean_feature(model, volume))
                    tmp.replace(path)
                    volume.unlink()
    for name in names:
        feature = np.load(cache / f"{name}.npy", allow_pickle=False)
        if feature.shape != (ProViCNetEncoder.embedding_dim,) or not np.isfinite(feature).all():
            raise ValueError(f"Invalid cached representation: {name}")
    print(f"Verified {len(names)} ADC representations in {cache}")


if __name__ == "__main__":
    main()
