"""Recompute the main comparisons by direct ranks, independent of bootstrap code."""

import csv
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

root = Path("outputs/shift_missing")


def auc(y, v):
    n = int(y.sum())
    return (rankdata(v)[y == 1].sum() - n * (n + 1) / 2) / (n * (len(y) - n))


def table(name):
    with open(root / (name + ".csv")) as f:
        return {r["method"]: r for r in csv.DictReader(f)}


def main():
    a = dict(np.load(root / "scores.npz"))
    y, site, fold = [a.pop(key) for key in ("y", "site", "split")]
    assert len(y) == 1476 and y.sum() == 419 and set(fold) == set(range(5))
    assert all(v.shape == y.shape and np.all((0 <= v) & (v <= 1)) for v in a.values())
    d, m = table("design"), table("methods")
    for c in np.unique(site):
        t = site == c
        for name, v in a.items():
            if name in d:
                f = [(fold == j) & t for j in range(5)]
                val = np.mean([auc(y[u], v[u]) for u in f])
                assert abs(val - float(d[name][c])) < 1e-6
            if name in m:
                assert abs(auc(y[t], v[t]) - float(m[name][c])) < 1e-6
        with open("outputs/final_missing/auc.csv") as f:
            for r in csv.DictReader(f):
                k = r["model"]
                if k[0] in "LG" and k[1:] in ["TAH", "TA", "TH", "AH", "T", "A", "H"]:
                    p = "zero_" if k[0] == "L" or k == "GTAH" else "gpa_"
                    assert abs(auc(y[t], a[p + k[1:]][t]) - float(r[c])) < 1e-6
    v = np.genfromtxt(root / "repeat.csv", delimiter=",", skip_header=1).reshape(3, 5, 20, 7, 7)
    u = v[:, :, :, :, 4:].mean((0, 1))
    interaction = (u[:, 1, 0] - u[:, 1, 1]) - (u[:, 0, 0] - u[:, 0, 1])
    assert abs(interaction[0] - float(d["interaction_mixed_T"]["mean"])) < 1e-6
    assert np.all(u[:, -1, 2] > u[:, 1, 2])
    assert (
        len({p.parent.name for p in Path("outputs/picai_combined/volumes").glob("*/*_t2w.mha")})
        == 235
    )
    print(
        len(a),
        "prediction vectors, 3 centers, 15 folds, 20 draws, original AUROCs and interaction verified",
    )


if __name__ == "__main__":
    main()
