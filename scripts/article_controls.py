"""Exploratory controls prompted by the first probe analysis."""

import numpy as np
import torch
from sklearn.metrics import balanced_accuracy_score
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits

from scripts.article_analysis import (
    SEED,
    Alignment,
    base,
    boot,
    ci,
    fit_views,
    logistic,
    ranks,
    score,
    write,
)


def main():
    rows, x, y, site = base()
    n = 180
    b = boot(y[n:], site[n:])
    output = {}
    pred = {}
    for m in [
        "RAW",
        "PCA",
        "PW",
        "GPA",
        "GCPA",
        "Ridge",
        "PW384",
        "GPA384",
        "GCPA384",
        "GCPA-rescaled",
    ]:
        if m.endswith("384"):
            z = Alignment(m[:-3], seed=SEED).fit(x[:n]).transform(x)
        elif m == "GCPA-rescaled":
            z = fit_views(x, n, "GCPA")
            z *= np.sqrt(np.mean(np.sum(fit_views(x, n, "GPA")[:n] ** 2, axis=2)))
        else:
            z = fit_views(x, n, m)
        sim = normalize(z[n:, 0]) @ normalize(z[n:, 1]).T
        within = site[n:, None] == site[None, n:]
        diag = y[n:, None] == y[None, n:]
        index = np.arange(len(sim))
        d = output[m] = {}
        for name, keep in [
            ("all", np.ones_like(diag)),
            ("site", within),
            ("matched", within & diag),
        ]:
            hit = (np.where(keep, sim, -np.inf).argmax(1) == index).astype(float)
            d[name] = ci(b @ hit / len(hit))
            pred[m + "_" + name] = hit
        p = score(z, y, n)
        pred[m] = p
        d["transfer"] = ci(ranks(y[n:], p, b))
        d["direct"] = ci(ranks(y[n:], score(z, y, n, 1, 1), b))
        d["center"] = balanced_accuracy_score(
            site[n:], logistic(0.01).fit(z[:n, 1], site[:n]).predict(z[n:, 1])
        )
        d["auc_by_center"] = {
            s: float(ranks(y[n:][j], p[j], np.ones((1, j.sum())))[0])
            for s in np.unique(site)
            if (j := site[n:] == s).any()
        }
    for a, c in [
        ("GPA384", "RAW"),
        ("GPA384", "GPA"),
        ("GCPA384", "GPA384"),
        ("GCPA384", "RAW"),
        ("GPA", "RAW"),
    ]:
        output[a + "-" + c] = dict(
            delta=ci(ranks(y[n:], pred[a], b) - ranks(y[n:], pred[c], b)),
            hit=ci(b @ (pred[a + "_all"] - pred[c + "_all"]) / len(sim)),
            matched=ci(b @ (pred[a + "_matched"] - pred[c + "_matched"]) / len(sim)),
        )
    write("controls", output, **pred)


if __name__ == "__main__":
    torch.set_num_threads(1)
    with threadpool_limits(1):
        main()
