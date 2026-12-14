"""Extract HBV representations for the locked PI-CAI series comparison."""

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
    parser.add_argument("--cohort", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="mps")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    cases = sorted({row["case"] for row in read_csv(args.cohort)})
    index = json.loads((METADATA / "fold4_index.json").read_text())
    if (index["archive_size"], index["published_md5"]) != FOLDS[4]:
        raise ValueError("Unexpected release index")
    members = {Path(row["name"]).name: row for row in index["entries"]}
    if len(cases) != 295 or not all(f"{case}_hbv.mha" in members for case in cases):
        raise ValueError("Unexpected test cohort or missing archive members")
    pending = [case for case in cases if not (args.output / f"{case}_hbv.npy").is_file()]
    if pending:
        sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(1)
        torch.set_num_threads(2)
        model = ProViCNetEncoder("hbv", device=args.device)
        with (
            TemporaryDirectory(prefix="picai-preservation-hbv-") as directory,
            ThreadPoolExecutor(12) as pool,
        ):

            def download(case):
                path = Path(directory) / f"{case}_hbv.mha"
                extract_member(index, members[path.name], path)
                return path

            for offset in range(0, len(pending), 24):
                for volume in pool.map(download, pending[offset : offset + 24]):
                    feature = mean_feature(model, volume)
                    if feature.shape != (384,) or not np.isfinite(feature).all():
                        raise ValueError(f"Invalid representation for {volume.stem}")
                    target = args.output / f"{volume.stem}.npy"
                    temporary = target.with_suffix(".tmp.npy")
                    np.save(temporary, feature)
                    temporary.replace(target)
                    volume.unlink()
                print(
                    f"Extracted {min(offset + 24, len(pending))}/{len(pending)} new cases",
                    flush=True,
                )


if __name__ == "__main__":
    main()
