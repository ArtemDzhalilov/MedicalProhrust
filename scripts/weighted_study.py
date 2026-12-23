"""Run from MedicalProhrust. No images or patient identifiers exported."""

import csv
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from medicalprohrust.experiments.alignment import Alignment, _unit
from medicalprohrust.experiments.weighted_gcpa import WeightedGCPA, agreement_weights
from scripts.article_analysis import ROOT, base
from scripts.shift_missing import CENTERS, SETS, inputs, logit, masks

OUT = Path("outputs/weighted_gcpa")
SEEDS = (13, 37, 73)
CORR = ("gcpa", "weighted", "target_only", "fusion_only", "gcpa_norm", "weighted_norm")
STRESS = ("noise", "blur", "lowres", "shift")


def load(full):
    if full:
        keys, x, site, _, meta = inputs("full")
        assert len(set(k.split("_")[0] for k in keys)) == 1476
        y = np.array([int(meta[k]["case_ISUP"]) >= 2 for k in keys], int)
        return x, site, y, 0, {}
    rows, x, y, site = base()
    changes = {k: [] for k in STRESS}
    for i, r in enumerate(rows):
        with np.load(ROOT / "features" / (r["case"] + ".npz")) as file:
            np.testing.assert_allclose(file["clean"].mean(0), x[i, 1], atol=4e-6)
            if i >= 180:
                for k in changes:
                    changes[k].append(file[k])
    return x, site, y, 180, {k: np.stack(v) for k, v in changes.items()}


def representations(v, m, pair):
    a, b = pair
    z = v[:, m]
    w = agreement_weights(z)

    def mix(t):
        return np.einsum("nm,nmd->nd", w, t)

    unit = _unit(z)
    values = {
        "concat": (v * m[None, :, None]).reshape(len(v), -1),
        "gpa": z.mean(1),
        "unit": unit.mean(1),
        "wgpa": mix(unit),
    }
    norm = np.linalg.norm(z, axis=2, keepdims=True)
    for name, q in [("gcpa", a), ("weighted", b)]:
        with torch.inference_mode():
            t = q.corrector_(torch.tensor(z, dtype=torch.float32)).numpy().astype(float)
        values[name] = t.mean(1) if name == "gcpa" else mix(t)
        values[name + "_norm"] = (t * norm).mean(1) if name == "gcpa" else mix(t * norm)
        values["fusion_only" if name == "gcpa" else "target_only"] = (
            mix(t) if name == "gcpa" else t.mean(1)
        )
    return values, w


def run(full):
    x, site, y, n, changes = load(full)
    study = "full" if full else "stress"
    pred = {}
    weights = []
    for c in CENTERS:
        test = site[n:] == c
        tr = (site != c) & ((np.arange(len(x)) < n) if n else True)
        if n:
            assert not np.any(tr[n:])
        else:
            assert not np.any(tr & test)
        source = x[tr]
        target = x[n:][test]
        a = Alignment("GPA", pca_dim=16).fit(source)

        def rotate(q):
            return np.einsum("nmd,mdr->nmr", a._preprocess(q), a.rotations_)

        v = rotate(source)
        raw = rotate(target)
        heads = [logit().fit(u, y[tr]) for u in v.transpose(1, 0, 2)]
        scenarios = {s: (raw, m) for s, m in zip(SETS, masks())}
        for name, val in changes.items():
            tmp = target.copy()
            tmp[:, 1] = val[test]
            scenarios[name] = (rotate(tmp), np.ones(3, bool))
        for r, seed in enumerate(SEEDS):
            common = dict(pca_dim=16, seed=seed)
            pair = Alignment("GCPA", **common).fit(source), WeightedGCPA(**common).fit(source)
            for q in pair:
                np.testing.assert_allclose(q.rotations_, a.rotations_)
            train, _ = representations(v, np.ones(3, bool), pair)
            models = {name: logit().fit(data, y[tr]) for name, data in train.items()}
            if full:
                np.savez(
                    OUT / f"train_{c}_{seed}.npz",
                    **{k: train[k] for k in ("gcpa", "weighted", "concat")},
                    y=y[tr],
                )
            for s, (u, m) in scenarios.items():
                vectors, w = representations(u, m, pair)
                if r == 0 and m.all():
                    weights.append([study, c, s, *w.mean(0), np.mean(np.argmin(w, axis=1) == 1)])
                if s in SETS:
                    blank = target.copy()
                    blank[:, ~m] = np.nan
                    np.testing.assert_allclose(
                        pair[1].fuse(blank, m), vectors["weighted"], atol=2e-6
                    )
                if full and s == "TAH":
                    np.savez(
                        OUT / f"test_{c}_{seed}.npz",
                        **{k: vectors[k] for k in ("gcpa", "weighted", "concat")},
                        y=y[test],
                    )
                scores = {k: models[k].decision_function(data) for k, data in vectors.items()}
                scores["ensemble"] = np.mean(
                    [heads[j].predict_proba(u[:, j])[:, 1] for j in np.flatnonzero(m)], 0
                )
                for k, score in scores.items():
                    arr = pred.setdefault(k + "_" + s, np.full((3, len(test)), np.nan))
                    assert np.isnan(arr[r, test]).all()
                    arr[r, test] = score
            print(study, c, seed, flush=True)
    assert all(np.isfinite(v).all() for v in pred.values())
    np.savez(OUT / (study + ".npz"), **pred, site=site[n:], y=y[n:])
    with open(OUT / (study + "_weights.csv"), "w") as f:
        csv.writer(f).writerows(
            [["study", "center", "scenario", "T2", "ADC", "HBV", "adc_smallest"], *weights]
        )


if __name__ == "__main__":
    torch.set_num_threads(1)
    OUT.mkdir(exist_ok=True, parents=True)
    with threadpool_limits(1):
        run(False)
        run(True)
