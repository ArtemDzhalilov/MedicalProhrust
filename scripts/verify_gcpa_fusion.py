"""Replay trusted local run artifacts and verify all OOF estimates against sklearn."""

import argparse
import json

import joblib
import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

from medicalprohrust.experiments.classical import probability_ensemble
from medicalprohrust.experiments.data import read_csv, sha256
from medicalprohrust.experiments.gcpa_fusion import MASK, VARIANTS, Fusion, predict
from medicalprohrust.experiments.metrics import SUBSET_NAMES
from scripts.report_gcpa_fusion import write
from scripts.run_gcpa_fusion import ROOT, metadata, partitions, read_train


@torch.no_grad()
def verify(path):
    torch.set_num_threads(1)
    run = json.loads((path / "run.json").read_text())
    cfg = run["config"]
    if run["pilot"]:
        raise ValueError("Expected full CV")
    for f, h in json.loads((path / "sha256.json").read_text()).items():
        if sha256(path / f) != h:
            raise ValueError(f)
    rows, ids, center, y = metadata()
    x, h = read_train(rows)
    if run["source"] != h:
        raise ValueError("Feature hash")
    saved = np.load(path / "cohort.npz")
    for key, v in dict(ids=ids, center=center, y=y, x=x).items():
        np.testing.assert_array_equal(saved[key], v)
    totals = {}
    diagnostics = []
    seen = np.zeros(len(y), int)
    for k, (fit, val, test) in enumerate(partitions(y, center, cfg)):
        seen[test] += 1
        folder = path / str(k)
        gpa = joblib.load(folder / "anchors.joblib")
        np.testing.assert_allclose(gpa.standardizer_.mean_, x[fit].mean(0, dtype=float), atol=1e-8)
        probes, w, _ = joblib.load(folder / "weighted.joblib")
        values = {"Weighted": probability_ensemble(probes.probabilities(x[test]), w)}
        for name in ["RAW", "GPA", "GCPA", "Stack", *VARIANTS]:
            predictions = []
            for seed in cfg["seeds"][:1] if name in ("RAW", "GPA") else cfg["seeds"]:
                base = folder / f"{name}_{seed}"
                if name in VARIANTS:
                    model = Fusion(name, cfg)
                    model.load_state_dict(torch.load(base.with_suffix(".pt"), weights_only=True))
                    model.eval()
                    for label, i in [("fit", fit), ("outer", test)]:
                        features = torch.Tensor(gpa.standardizer_.transform(x[i]))
                        anchors = torch.Tensor(gpa.transform(x[i]))
                        unit = torch.nn.functional.normalize(anchors, dim=-1)
                        consensus = torch.nn.functional.normalize(unit.mean(1), dim=-1)
                        z = model(features, anchors, MASK[-1].expand(len(i), 3))[1]

                        def cosine(a, b):
                            return (a * b).sum(-1).mean().item()

                        diagnostics.append(
                            [
                                k,
                                name,
                                seed,
                                label,
                                cosine(unit, consensus[:, None]),
                                cosine(z, consensus[:, None]),
                                1 - cosine(z, unit),
                            ]
                        )
                    p = predict(model, features, anchors)
                elif name == "Stack":
                    stack, _, fold, _ = joblib.load(base.with_suffix(".joblib"))
                    np.testing.assert_array_equal(np.unique(fold), np.arange(5))
                    p = stack.predict(probes.logits(x[test]))
                else:
                    align, head = joblib.load(base.with_suffix(".joblib"))
                    p = head["model"].predict(align.transform(x[test]))
                np.testing.assert_allclose(p, np.load(base.with_suffix(".npy")), atol=1e-6)
                predictions.append(p)
            values[name] = np.mean(predictions, axis=0, dtype=float)
        stored = np.load(folder / "predictions.npz")
        if set(stored.files) != set(values):
            raise ValueError("Missing model")
        for name, p in values.items():
            np.testing.assert_allclose(p, stored[name], atol=1e-6)
            scores = np.array(
                [
                    [roc_auc_score(y[test], q), average_precision_score(y[test], q)]
                    for q in stored[name].T
                ]
            )
            totals[name] = totals.get(name, 0) + scores / cfg["outer"]
    np.testing.assert_array_equal(seen, 1)
    metrics = read_csv(path / "metrics.csv")
    if len(metrics) != 8 * len(totals):
        raise ValueError("Missing metrics")
    for row in metrics:
        vals = totals[row["model"]]
        score = (
            vals[:6].mean(0)
            if row["subset"] == "Mean-Missing"
            else vals[SUBSET_NAMES.index(row["subset"])]
        )
        np.testing.assert_allclose(score, [float(row["auc"]), float(row["ap"])], atol=1e-10)
    write(
        path / "geometry.csv",
        ["fold", "model", "seed", "split", "anchor_cos", "output_cos", "drift"],
        diagnostics,
    )
    print("Verified", len(y), "OOF patients,", len(metrics), "AUROC/AP pairs")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run")
    verify(ROOT / parser.parse_args().run)
