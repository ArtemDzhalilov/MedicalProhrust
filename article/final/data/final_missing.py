"""PI-CAI only. Run after t2_six full. Aggregate outputs only."""

import csv
import hashlib
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from scripts.t2_expand import CACHE, OUT
from scripts.t2_six import (
    CENTERS,
    Alignment,
    bootstrap_counts,
    gpa,
    inputs,
    logistic,
    weighted_rank_metrics,
)

SETS = {"TAH": [0, 1, 2], "TA": [0, 1], "TH": [0, 2], "AH": [1, 2], "T": [0], "A": [1], "H": [2]}
FOLDER = Path("outputs/final_missing")


def write(name, rows):
    with (FOLDER / (name + ".csv")).open("w") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def fit(train, labels, full=False):
    a = Alignment("RAW", pca_dim=16).fit(train)
    z = a.standardizer_.transform(train) if full else a._preprocess(train)
    heads = [logistic(0.01).fit(z[:, j], labels) for j in range(3)]
    r = gpa(z)

    def predict(x, s, subset):
        native = []
        absent = []
        for i in subset:
            q = (x[:, i] - a.standardizer_.mean_[i]) / a.standardizer_.scale_[i]
            if not full:
                q = q @ a.pca_[i]
            native.append(heads[i].predict_proba(q)[:, 1])
            for j in range(3):
                if j not in subset:
                    absent.append(heads[j].predict_proba(q @ r[i] @ r[j].T)[:, 1])
        return np.stack(
            [
                np.mean(native, 0),
                (np.sum(native, 0) + np.sum(absent, 0) / len(subset)) / 3,
                s[:, subset].mean(1),
            ]
        )

    return predict


def decide(calib, y, scores):
    neg = np.sort(calib[:, y == 0], axis=1)[:, ::-1]
    return scores > neg[:, [neg.shape[1] // 5]]


def run():
    FOLDER.mkdir(exist_ok=True)
    keys, x, site, _, meta = inputs("full")
    grade = np.array([int(meta[k]["case_ISUP"]) for k in keys])
    y = (grade >= 2).astype(int)
    age = np.array([float(meta[k]["patient_age"] or "nan") for k in keys])
    print(
        "counts",
        np.bincount(grade),
        "age",
        np.isnan(age).sum(),
        np.nanpercentile(age, [25, 50, 75]),
    )
    print(
        "histopath",
        np.unique(
            [meta[k]["histopath_type"] for k in keys if int(meta[k]["case_ISUP"]) < 2],
            return_counts=True,
        ),
    )
    s = []
    depths = []
    for i, k in enumerate(keys):
        with np.load((CACHE if i < 644 else OUT) / "volume" / (k + ".npz")) as f:
            assert f["scores"].shape == (3, 26) and np.all(np.diff(f["scores"], axis=1) <= 0)
            s.append(f["scores"].mean(1, dtype=float))
            depths.append(f["depth"])
    s = np.stack(s)
    print(
        "slices",
        np.sum(depths, 0),
        "sha",
        hashlib.sha256(x.tobytes() + s.tobytes() + grade.tobytes() + site.tobytes()).hexdigest(),
    )
    assert np.isfinite(s).all() and s.min() >= 0 and s.max() <= 1
    names = [m + k for k in SETS for m in "LGDFP"]
    pred = np.empty((len(names), len(y)))
    matched = np.zeros_like(pred, dtype=bool)
    train_cut = matched.copy()
    folds = []
    cohort = []
    for b, c in enumerate(CENTERS):
        test = site == c
        tr = ~test
        t = y[test]
        cohort.append(
            dict(
                center=c,
                n=len(t),
                pos=t.sum(),
                high=(grade[test] >= 3).sum(),
                neg=(t == 0).sum(),
                train=tr.sum(),
                train_pos=y[tr].sum(),
                age=np.nanpercentile(age[test], [25, 50, 75]),
            )
        )
        predict = fit(x[tr], y[tr])
        direct = fit(x[tr], y[tr], True)
        p = []
        for subset in SETS.values():
            masked = x.copy()
            scores = s.copy()
            for j in set(range(3)) - set(subset):
                masked[:, j] = np.nan
                scores[:, j] = np.nan
            p.extend(predict(masked, scores, subset))
            p.extend(direct(masked, scores, subset)[:2])
        p = np.stack(p)
        assert np.isfinite(p).all()
        v = p[:, test]
        pred[:, test] = v
        matched[:, test] = decide(v, t, v)
        assert (matched[:, test][:, t == 0].sum(1) == (t == 0).sum() // 5).all()
        train_cut[:, test] = decide(p[:, tr], y[tr], v)
        counts = np.vstack([np.ones(len(t)), bootstrap_counts(t, site[test], 5000, 198427 + b)])
        auc = np.array([weighted_rank_metrics(t, a, counts)[0] for a in v])
        np.testing.assert_allclose(auc[:, 0], [roc_auc_score(t, a) for a in v])
        folds.append(auc)
    with np.load(OUT / "full.npz") as ref:
        np.testing.assert_array_equal(ref["site"], site)
        for key, model in [("LT", "T2"), ("GT", "GPA")]:
            np.testing.assert_allclose(
                pred[names.index(key)], ref["pred"][list(ref["models"]).index(model)], atol=1e-10
            )
    write("cohort", cohort)
    a = np.stack(folds, axis=1)
    vectors = dict(zip(names, a, strict=True))
    for m in "LGDFP":
        for tag, lens in [("all", [1, 2]), ("one", [1]), ("two", [2])]:
            vectors[m + tag] = np.mean([vectors[m + k] for k in SETS if len(k) in lens], axis=0)

    def summary(v):
        cm = v[:, 0]
        avg = v.mean(0)
        low, high = np.quantile(avg[1:], [0.025, 0.975])
        b0, b1 = np.quantile(avg[1:], [0.025 / 6, 1 - 0.025 / 6])
        return {
            k: round(z, 6)
            for k, z in zip(
                [*CENTERS, "mean", "sd", "low", "high", "b0", "b1"],
                [*cm, avg[0], cm.std(ddof=1), low, high, b0, b1],
                strict=True,
            )
        }

    write("auc", [dict(model=k, **summary(v)) for k, v in vectors.items()])
    diffs = []
    for k in [*SETS, "all", "one", "two"]:
        for left, right in [
            ("D" + k, "L" + k),
            ("G" + k, "L" + k),
            ("D" + k, "DTAH"),
            ("L" + k, "LTAH"),
            ("G" + k, "LTAH"),
            ("D" + k, "G" + k),
            ("P" + k, "F" + k),
            ("F" + k, "L" + k),
            ("F" + k, "D" + k),
            ("F" + k, "FTAH"),
            ("P" + k, "FTAH"),
        ]:
            diffs.append(dict(delta=left + "-" + right, **summary(vectors[left] - vectors[right])))
    write("delta", diffs)
    rows = []
    for k, d, tc in zip(names, matched, train_cut, strict=True):
        base = matched[names.index(k[0] + "TAH")]
        pos = y == 1
        rows.append(
            dict(
                model=k,
                fp=d[~pos].sum(),
                fn=(~d[pos]).sum(),
                fn_high=(~d[grade >= 3]).sum(),
                lost=(pos & base & ~d).sum(),
                gained=(pos & ~base & d).sum(),
                train_fp=tc[~pos].sum(),
                train_fn=(~tc[pos]).sum(),
                train_high=(~tc[grade >= 3]).sum(),
            )
        )
    write("decisions", rows)


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
