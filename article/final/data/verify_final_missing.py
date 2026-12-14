"""Cross-check the primary no-transfer analysis using sklearn, without GPA or the project estimator."""

import csv

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from scripts.final_missing import CENTERS, FOLDER, SETS
from scripts.t2_expand import CACHE, META, OUT, selection


def read(name, key="model"):
    with (FOLDER / (name + ".csv")).open() as f:
        return {r[key]: r for r in csv.DictReader(f)}


def verify():
    keys = sorted(selection())
    assert len(set(keys)) == 1476
    with (META / "marksheet.csv").open() as f:
        meta = {r["patient_id"] + "_" + r["study_id"]: r for r in csv.DictReader(f)}
    site = np.array([meta[k]["center"] for k in keys])
    gr = np.array([int(meta[k]["case_ISUP"]) for k in keys])
    y = gr >= 2
    x = []
    s = []
    for k in keys:
        src = CACHE / "volume" / (k + ".npz")
        with np.load(src if src.exists() else OUT / "volume" / (k + ".npz")) as f:
            x.append(f["t"].astype(float).mean(1))
            s.append(f["scores"].astype(float).mean(1))
    x = np.array(x)
    s = np.array(s)
    v = read("auc")
    op = read("decisions")
    masks = {k: np.zeros(len(y), bool) for k in op if k.startswith(("D", "L", "F"))}
    for c in CENTERS:
        test = site == c
        tr = ~test
        for model in ["L", "F", "D"]:
            scores = s[test].copy()
            if model != "D":
                for j in range(3):
                    a = StandardScaler().fit(x[tr, j]).transform(x[:, j])
                    if model == "L":
                        a = PCA(n_components=16, svd_solver="full").fit(a[tr]).transform(a)
                    clf = LogisticRegression(C=0.01, tol=1e-6, max_iter=2000).fit(a[tr], y[tr])
                    scores[:, j] = clf.predict_proba(a[test])[:, 1]
            for k, subset in SETS.items():
                p = scores[:, subset].mean(1)
                name = model + k
                np.testing.assert_allclose(roc_auc_score(y[test], p), float(v[name][c]), atol=1e-6)
                idx = np.argsort(-p)
                neg = idx[~y[test][idx]]
                masks[name][test] = p > p[neg[len(neg) // 5]]
    for k, z in masks.items():
        full = masks[k[0] + "TAH"]
        for field, res in dict(
            fn=(~z & y).sum(),
            fn_high=(~z & (gr >= 3)).sum(),
            fp=(z & ~y).sum(),
            lost=(y & full & ~z).sum(),
            gained=(y & ~full & z).sum(),
        ).items():
            assert int(op[k][field]) == res, (k, field, res, op[k][field])
    print("Verified 63 center-specific AUCs and 105 operating counts.")


if __name__ == "__main__":
    with threadpool_limits(1):
        verify()
