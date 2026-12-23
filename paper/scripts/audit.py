"""Run from MedicalProhrust with PYTHONPATH=. after the original LOCO experiment."""

import hashlib
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from medicalprohrust.experiments.metrics import SUBSET_NAMES
from scripts.t2_six import inputs
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

D = Path("outputs/loco_gcpa")
out = Path(__file__).resolve().parents[1] / "data"
cfg = json.loads((D / "config.json").read_text())
z = np.load(D / "pred.npz")
for f, h in json.loads((D / "hashes.json").read_text()).items():
    assert hashlib.sha256(Path(f).read_bytes()).hexdigest() == h, f
with zipfile.ZipFile(D / "manuscript.zip") as archive:
    for f in D.glob("*.csv"):
        assert f.read_bytes() == archive.read(f.name) == (out / f.name).read_bytes()
y = z["y"]
s = z["site"]
assert len({i.split("_")[0] for i in z["case"]}) == 1476
metrics = pd.read_csv(out / "metrics.csv").set_index(
    ["group", "site", "method", "metric"]
)


def best(grid):
    return max(grid, key=lambda r: r["validation_mean_missing_auroc"])["C"]


config = {k: v for k, v in cfg.items() if k != "folds"}
config["selected"] = {}
for c, r in cfg["folds"].items():
    ids = np.concatenate([r[k] for k in ("train", "val", "adapt", "eval")])
    assert np.array_equal(np.sort(ids), np.arange(len(s)))
    assert np.all(s[r["train"] + r["val"]] != c) and np.all(
        s[r["adapt"] + r["eval"]] == c
    )
    assert (
        len(r["adapt"]) == 100
        and np.all(z["pool"][r["adapt"]])
        and not z["pool"][r["eval"]].any()
    )
    sel = config["selected"][c] = {
        k: [best(a) for a in r[k]] for k in ("RAW", "GPA", "GCPA")
    }
    sel.update(
        stack=[best(a[1]) for a in r["stack"]],
        probe=r["probe_C"],
        weights=r["weights"],
        epochs=[a["epoch"] for a in r["fusion"]],
    )
    for k in ("train", "val", "eval"):
        sel[k] = [len(r[k]), int(sum(y[r[k]]))]
    for group, methods, ix in [
        ("LOCO", ["RAW", "GPA", "GCPA", "Fusion", "Weighted", "Stacking"], s == c),
        ("UDA", ["GCPA", "Norm", "CORAL"], r["eval"]),
    ]:
        for m in methods:
            for j, k in enumerate(SUBSET_NAMES):
                for tag, fn in [("", roc_auc_score), ("AP_", average_precision_score)]:
                    np.testing.assert_allclose(
                        fn(y[ix], z[m][ix, j]),
                        metrics.loc[(group, c, m, tag + k), "value"],
                        atol=1e-12,
                    )
(out / "settings.json").write_text(json.dumps(config, indent=2))
with threadpool_limits(1):
    keys, x, site, _, _ = inputs("full")
    x = x[:, [0, 2, 1]]
    assert hashlib.sha256(x.tobytes()).hexdigest() == cfg["features"]
    np.testing.assert_array_equal(keys, z["case"])
    np.testing.assert_array_equal(site, s)
    t = x.reshape(len(s), -1)
    pred = cross_val_predict(
        make_pipeline(StandardScaler(), LogisticRegression(C=0.01, max_iter=2000)),
        t,
        s,
        cv=StratifiedKFold(5, shuffle=True, random_state=9231),
    )
    assert (
        balanced_accuracy_score(s, pred)
        == json.loads((out / "shift.json").read_text())["All"]
    )
    labels = np.unique(s)
    cm = confusion_matrix(s, pred, labels=labels)
    pd.DataFrame(cm, index=labels, columns=labels).to_csv(out / "confusion.csv")
    pca = PCA(2, svd_solver="full")
    a = pca.fit_transform(StandardScaler().fit_transform(t))
    # Aggregate 2D histogram only, no patient records.
    rows = []
    for c in labels:
        b, xx, yy = np.histogram2d(
            *a[s == c].T, bins=32, range=list(zip(a.min(0), a.max(0)))
        )
        for i, j in zip(*np.where(b > 0)):
            rows.append(
                [
                    c,
                    (xx[i] + xx[i + 1]) / 2,
                    (yy[j] + yy[j + 1]) / 2,
                    b[i, j],
                    *pca.explained_variance_ratio_,
                ]
            )
    pd.DataFrame(rows, columns=["site", "x", "y", "n", "v1", "v2"]).to_csv(
        out / "pca.csv", index=False
    )
    print(cm, config["selected"])
