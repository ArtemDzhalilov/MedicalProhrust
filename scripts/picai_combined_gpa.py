"""Reproduce the existing GPA lesion detector and extend its predictions."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import joblib
import numpy as np
import SimpleITK as sitk
from sklearn.decomposition import PCA
from threadpoolctl import threadpool_limits

from medicalprohrust.experiments.alignment import Alignment
from medicalprohrust.experiments.classical import logistic, scale_fit, scale_transform
from scripts.article_volumes import BASE, CACHE, cohort
from scripts.picai_combined_fetch import OUT
from scripts.run_picai_medical_lesions import load_case
from scripts.run_picai_t2_encoder_swap import orthogonal_predict


def project(x):
    scale = scale_fit(x)
    return scale, PCA(n_components=8, whiten=True, svd_solver="full").fit(scale_transform(x, scale))


def transform(fit, x):
    return fit[1].transform(scale_transform(x, fit[0]))


def train(cases, root):
    ci = OUT / "base_adc"
    ci.mkdir(exist_ok=True)
    for r in cases:
        k = r["case"]
        for series, source in (
            ("adc", root.diffusion / f"{k}_adc.mha"),
            ("hbv", root.diffusion / f"{k}_hbv.mha"),
        ):
            if series == "adc" and not source.exists():
                source = (CACHE / (k + ".mha")).resolve()
            dest = ci / f"{k}_{series}.mha"
            if source.exists() and not dest.exists():
                dest.symlink_to(source.resolve())
    args = SimpleNamespace(t2=root.t2, diffusion=ci, labels=root.labels)
    rows = [r for r in cases if r["split"] == "train"]
    with ThreadPoolExecutor(4) as pool:
        paired = list(pool.map(lambda row: load_case(row, args), rows))
    x = {name: np.concatenate([v[name] for v, _, _ in paired]) for name in ("t2", "adc")}
    flags = np.concatenate([np.repeat("hbv" in v, len(y)) for v, y, _ in paired])
    target = np.concatenate([y > 0 for _, y, _ in paired])
    fits = {k: project(v) for k, v in x.items()}
    t, a = [transform(fits[k], x[k]) for k in ("t2", "adc")]
    h = np.concatenate([v["hbv"] for v, _, _ in paired if "hbv" in v])
    h = transform(project(h), h)
    gpa = Alignment("GPA", standardize=False)
    common = gpa.fit_transform(np.stack((t[flags], h), axis=1)).mean(1)
    coeff = (
        orthogonal_predict(a[flags], common, np.vstack([np.zeros((1, 8)), np.eye(8)]))
        @ gpa.rotations_[0].T
    )
    return dict(
        fits=fits,
        head=logistic(0.01).fit(t, target),
        direct=logistic(0.01).fit(a, target),
        matrix=coeff[1:] - coeff[0],
        bias=coeff[0],
        train=len(rows),
        anchor_patients=sum("hbv" in v for v, _, _ in paired),
    ), args


def predict(bundle, row, args):
    v, _, _, points = load_case(dict(row, label="0"), args, coordinates=True)
    t, a = [transform(bundle["fits"][k], v[k]) for k in ("t2", "adc")]
    base = bundle["head"].decision_function(t)
    return (
        base + bundle["head"].decision_function(a @ bundle["matrix"] + bundle["bias"])
    ) / 2, points


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--t2", type=Path, nargs="+", required=True)
    parser.add_argument("--diffusion", type=Path, required=True)
    root = parser.parse_args()
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(1)
    cases = cohort()
    bundle, args = train(cases, root)
    joblib.dump(bundle, OUT / "gpa.joblib", compress=3)
    records = {r["case"]: r for r in cases if r["split"] != "train"}
    saved = {}
    delta = []
    with np.load(BASE / "medical_lesions_scores.npz") as prev:
        ids = {k: j for j, k in enumerate(prev["ids"])}
        for i, k in enumerate(records, 1):
            score, coords = predict(bundle, records[k], args)
            saved[k] = coords[score.argmax()]
            if k in ids:
                j = ids[k]
                old = prev["gpa"][prev["offsets"][j] : prev["offsets"][j + 1]]
                assert len(score) == len(old), (k, len(score), len(old))
                delta.append([float(np.max(abs(score - old))), int(score.argmax() == old.argmax())])
            if i % 50 == 0:
                print("GPA", i, flush=True)
    print(
        "GPA concordance",
        np.max(np.asarray(delta)[:, 0]),
        sum(d[1] for d in delta),
        len(delta),
        bundle["anchor_patients"],
    )
    np.savez(OUT / "gpa_base.npz", **saved)
    (OUT / "replication.json").write_text(
        json.dumps(
            dict(
                n=len(saved),
                old_n=len(delta),
                max_abs=max(x[0] for x in delta),
                same_top1=sum(x[1] for x in delta),
                anchors=bundle["anchor_patients"],
            )
        )
    )


if __name__ == "__main__":
    with threadpool_limits(2):
        main()
