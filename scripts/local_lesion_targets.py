"""Recover expert targets for the 180 development patients only."""

import json
from pathlib import Path

import numpy as np
import SimpleITK as sitk
import torch
from scipy.spatial import cKDTree

from scripts.article_analysis import base
from scripts.picai_lesion_gpa_extract import OUT as PAIRS
from scripts.picai_lesion_gpa_extract import (
    ProViCNetEncoder,
    extract,
    load_head,
    paths,
)
from scripts.run_picai_task_aware_contours import contour

OUT = Path("outputs/local_lesion_probe")


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(3)
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(1)
    model = ProViCNetEncoder("t2w", device="cpu").eval()
    head = load_head(model)
    tree = json.loads(Path("/tmp/picai-labels-pinned.json").read_text())
    hashes = {e["path"]: e["sha"] for e in tree["tree"] if e["type"] == "blob"}
    rows, _, y, _ = base()
    labels = np.zeros((180, 52), dtype=int)
    for i, r in enumerate(rows[:180]):
        assert r["split"] == "train"
        if not y[i]:
            continue
        case = r["case"]
        tokens, xyz, _, _ = extract(paths(case)[0], model, head)
        with np.load(PAIRS / "pairs" / (case + ".npz")) as f:
            q = f["features"][:, 0]
        _, idx = cKDTree(tokens).query(q)
        np.testing.assert_allclose(tokens[idx], q, rtol=0, atol=2e-5)
        valid, hit = contour(case, xyz[idx], Path("/tmp/picai-labels-audit"), hashes)
        labels[i] = np.where(valid, hit.astype(int), -1)
    np.savez_compressed(
        OUT / "targets.npz",
        labels=labels,
        ids=[r["patient"] for r in rows[:180]],
        version=tree["sha"],
    )
    print((labels == 1).sum(), (labels == 1).any(1).sum())


if __name__ == "__main__":
    main()
