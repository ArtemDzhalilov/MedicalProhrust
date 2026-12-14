"""Frozen patient ranker and lesion coordinates on additional PI-CAI patients."""

import json
import time
from pathlib import Path
from types import SimpleNamespace

import joblib
import numpy as np
import SimpleITK as sitk
import torch
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from medicalprohrust.models.provicnet import ProViCNetEncoder
from scripts.article_analysis import logistic
from scripts.article_volumes import CACHE
from scripts.extract_picai_center_adaptation import mean_feature
from scripts.picai_combined_fetch import OUT, VOLS
from scripts.picai_combined_gpa import predict
from scripts.picai_discordance import TR, data
from scripts.picai_second_features import MM, image, local
from scripts.picai_second_train import peaks


def features(case, dir_):
    linked = CACHE / (case + ".mha")
    adc = dir_ / (case + "_adc.mha")
    if not linked.exists():
        linked.symlink_to(adc.resolve())
    t, a, center, direction, hashes = image(case, [dir_])
    z, y, x = MM.T
    geom = np.stack([z, y, abs(x), np.hypot(y, x), np.linalg.norm(MM, axis=1)], axis=1)
    f = np.column_stack([geom, local(a, True), local(t, False)]).astype("float32")
    return f, center, direction, hashes


def main():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--reference-t2",
        type=Path,
        nargs="+",
        default=[Path("/tmp/picai-diagnostic-volumes"), Path("/tmp/picai-triplet-holdout-volumes")],
        help="Directories with historical T2 images for encoder parity checks.",
    )
    args = parser.parse_args()
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(1)
    torch.set_num_threads(3)
    cases, x, _, _, y, _, _ = data()
    nets = {k: ProViCNetEncoder(k, device=args.device).eval() for k in ["t2w", "adc"]}
    scaler = StandardScaler().fit(x[TR].reshape(len(TR), -1))
    z = scaler.transform(x.reshape(len(x), -1)).reshape(x.shape)
    heads = [logistic(0.01).fit(z[TR, k], y[TR]) for k in (0, 1)]
    for i in [180, 185, 450]:
        case = cases[i]
        t = next(
            p / (case + "_t2w.mha") for p in args.reference_t2 if (p / (case + "_t2w.mha")).exists()
        )
        a = CACHE / (case + ".mha")
        check = np.stack([mean_feature(nets["t2w"], t), mean_feature(nets["adc"], a)])
        err = np.max(abs(x[i, :2] - check))
        print("encoder parity", float(err), flush=True)
        assert err < 0.0002
    stage = joblib.load(Path("outputs/picai_second_read/second_read.joblib"))
    gpa = joblib.load(OUT / "gpa.joblib")
    folder = OUT / "predictions"
    folder.mkdir(exist_ok=True)
    expected = json.loads((OUT / "cases.json").read_text())
    start = time.monotonic()
    while True:
        pending = 0
        for case in expected:
            file = folder / (case + ".json")
            if file.exists():
                continue
            dir_ = VOLS / case
            paths = [dir_ / (case + "_" + k + ".mha") for k in nets]
            if not all(p.is_file() for p in paths):
                pending += 1
                continue
            try:
                vector = np.stack(
                    [mean_feature(net, p) for net, p in zip(nets.values(), paths, strict=True)]
                )
                normalized = (vector - scaler.mean_[:768].reshape(2, 384)) / scaler.scale_[
                    :768
                ].reshape(2, 384)
                t, a = [
                    float(h.predict_proba(q[None, :])[0, 1])
                    for h, q in zip(heads, normalized, strict=True)
                ]
                f, center, direction, hashes = features(case, dir_)
                loc, summary = peaks(stage["detector"].predict_proba(f)[:, 1])
                prior = (t + a) / 2
                priority = float(
                    stage["ranker"].predict_proba(np.r_[prior, t, a, abs(t - a), summary][None])[
                        0, 1
                    ]
                )
                logits, points = predict(
                    gpa,
                    {"case": case},
                    SimpleNamespace(t2=[dir_], diffusion=dir_, labels=args.labels),
                )
                payload = dict(
                    score=prior,
                    adc=a,
                    primary=priority,
                    deepest=summary[0],
                    local=(center + MM[loc[0], ::-1] @ direction.T).tolist(),
                    gpa=points[logits.argmax()].tolist(),
                    hashes=hashes,
                )
            except (RuntimeError, ValueError, StopIteration) as error:
                payload = dict(error=str(error))
            temp = file.with_suffix(".tmp")
            temp.write_text(json.dumps(payload))
            temp.replace(file)
            n = len(list(folder.glob("*.json")))
            if n % 25 == 0:
                print("Scored", n, round(time.monotonic() - start), flush=True)
        if not pending or (OUT / "fetch_finished").exists():
            break
        time.sleep(3)


if __name__ == "__main__":
    with threadpool_limits(2):
        main()
