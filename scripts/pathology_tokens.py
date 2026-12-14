"""Recover ADC patch positions by exact token identity and pair with nearest HBV."""

import hashlib
import time

import numpy as np
import SimpleITK as sitk
import torch
from scipy.spatial import cKDTree

from scripts.pathology_hbv import CACHE, OUT, base
from scripts.picai_lesion_gpa_extract import OUT as LOCAL
from scripts.picai_lesion_gpa_extract import (
    ProViCNetEncoder,
    extract,
    load_head,
    paths,
)


def main():
    torch.set_num_threads(3)
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(1)
    target = OUT / "tokens"
    target.mkdir(exist_ok=True, parents=True)
    models = [ProViCNetEncoder(s, device="cpu").eval() for s in ("adc", "hbv")]
    heads = [load_head(m) for m in models]
    pending = {r["case"] for r in base()[0] if not (target / (r["case"] + ".npz")).exists()}
    start = last = time.monotonic()
    while pending:
        ready = sorted(k for k in pending if (CACHE / (k + "_hbv.mha")).exists())
        if not ready:
            if time.monotonic() - last > 240:
                raise RuntimeError("waiting for HBV")
            time.sleep(2)
        for k in ready:
            hb = CACHE / (k + "_hbv.mha")
            adc = paths(k)[1]
            a, xyz, _, _ = extract(adc, models[0], heads[0])
            h, loc, _, scores = extract(hb, models[1], heads[1])
            with np.load(LOCAL / "pairs" / (k + ".npz")) as f:
                q = f["features"][:, 1]
            _, idx = cKDTree(a).query(q)
            np.testing.assert_allclose(a[idx], q, rtol=0, atol=2e-5)
            dist, j = cKDTree(loc).query(xyz[idx])
            assert len(j) == 52 and np.isfinite(h[j]).all() and np.isfinite(scores).all()
            tmp = target / (k + ".part.npz")
            np.savez_compressed(
                tmp,
                h=h[j],
                dist=dist,
                scores=scores,
                hashes=[hashlib.sha256(p.read_bytes()).hexdigest() for p in (adc, hb)],
            )
            tmp.replace(target / (k + ".npz"))
            hb.unlink()
            pending.remove(k)
            last = time.monotonic()
            if len(pending) % 25 == 0 or len(pending) == 474:
                print(len(pending), last - start, flush=True)


if __name__ == "__main__":
    main()
