"""Image-only spatial features. No annotations are opened by this module."""

import hashlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import SimpleITK as sitk
from scipy import ndimage as ndi

from scripts.article_volumes import CACHE, cohort

OUT = Path("outputs/picai_second_read")
FEATURES = OUT / "features"
SHAPE = (21, 25, 25)
GRID = np.indices(SHAPE).reshape(3, -1).T
MM = (GRID - (np.array(SHAPE) - 1) / 2) * 3
SAMPLE = tuple((GRID * 2 + 10).T)


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def image(key, roots):
    adc = CACHE / (key + ".mha")
    t2 = next(p / (key + "_t2w.mha") for p in roots if (p / (key + "_t2w.mha")).is_file())
    a = sitk.ReadImage(str(adc))
    t = sitk.ReadImage(str(t2))
    center = t.TransformContinuousIndexToPhysicalPoint(((np.array(t.GetSize()) - 1) / 2).tolist())
    direction = np.array(t.GetDirection()).reshape(3, 3)
    shape = np.array(SHAPE)[::-1] * 2 - 1 + 20
    ref = sitk.Image(shape.tolist(), sitk.sitkFloat32)
    ref.SetSpacing([1.5] * 3)
    ref.SetDirection(t.GetDirection())
    ref.SetOrigin((center - direction @ ((shape - 1) * 0.75)).tolist())

    def extract(im):
        return sitk.GetArrayFromImage(
            sitk.Resample(im, ref, sitk.Transform(), sitk.sitkLinear, 0, sitk.sitkFloat32)
        )

    return extract(t), extract(a), np.array(center), direction, [digest(t2), digest(adc)]


def local(v, absolute):
    block = v[10:-10, 10:-10, 10:-10]
    q = np.percentile(block[block > 0], [10, 50, 90])
    x = np.clip((v - q[1]) / max(q[2] - q[0], 1e-5), -2, 2)
    cols = [x[SAMPLE]]
    if absolute:
        cols.append(v[SAMPLE] / 1000)
    for k in (3, 5, 9, 15):
        avg = ndi.uniform_filter(x, size=k)
        dev = np.sqrt(np.maximum(ndi.uniform_filter(x * x, size=k) - avg * avg, 0))
        cols.extend(
            (
                avg[SAMPLE],
                dev[SAMPLE],
                ndi.minimum_filter(x, size=k)[SAMPLE],
                ndi.maximum_filter(x, size=k)[SAMPLE],
            )
        )
        if absolute:
            cols.append(ndi.uniform_filter(v, size=k)[SAMPLE] / 1000)
        if k == 3:
            small = avg[SAMPLE]
        else:
            cols.append(small - avg[SAMPLE])
    return np.column_stack(cols)


def generate(args):
    key, roots = args
    dst = FEATURES / (key + ".npz")
    if dst.exists():
        return
    t, a, center, direction, hashes = image(key, roots)
    z, y, x = MM.T
    geom = np.stack([z, y, abs(x), np.hypot(y, x), np.linalg.norm(MM, axis=1)], axis=1)
    f = np.column_stack([geom, local(a, True), local(t, False)]).astype("float32")
    assert np.isfinite(f).all() and f.shape == (len(MM), 50), f.shape
    tmp = dst.with_suffix(".tmp.npz")
    np.savez(tmp, features=f, center=center, direction=direction, hashes=hashes)
    tmp.replace(dst)


if __name__ == "__main__":
    import sys

    roots = [Path(p) for p in sys.argv[1:]]
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(1)
    FEATURES.mkdir(exist_ok=True, parents=True)
    records = cohort()
    assert len(set(r["patient"] for r in records)) == len(records) == 535
    with ThreadPoolExecutor(4) as pool:
        for i, _ in enumerate(pool.map(generate, [(r["case"], roots) for r in records]), 1):
            if i % 100 == 0 or i == 535:
                print(i, flush=True)
