"""Exploratory follow-up. Reproduce the article's 16-component models and audit predictions."""

import json

import numpy as np
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from scripts.article_analysis import ROOT, SEED, Alignment, base
from scripts.picai_preservation import LEVELS, OUT, Evaluation, head, read_features, thresholds


def audit(report):
    count = 0
    for name in ["fixed", "swap", "paired", "PCNN", "RUMC", "ZGT"]:
        with np.load(OUT / (name + ".npz")) as file:
            y = file["y"]
            assert len(y) == report[name]["n"] and y.sum() == report[name]["positive"]
            for k, r in report[name]["metrics"].items():
                p = file[k]
                old = file[k + "_original"]
                assert np.isclose(
                    np.mean([roc_auc_score(y, x) for x in p]) - roc_auc_score(y, old), r["delta"][0]
                )
                for op in r["operating"].values():
                    np.testing.assert_allclose(
                        op["missed"] - op["original_missed"],
                        op["newly_missed"] - op["rescued"],
                        atol=1e-10,
                    )
                    assert np.isclose(
                        op["sensitivity_change"][0],
                        (op["original_missed"] - op["missed"]) / y.sum(),
                    )
                count += 1
    return count


def main():
    report = json.loads((OUT / "report.json").read_text())
    checked = audit(report)
    t, levels, _, _, _, y, c, _ = read_features()
    tr, te, val = np.arange(180), np.arange(180, 475), np.arange(475, 535)
    # Match the original pooling precision before conversion to float64.
    levels = levels.astype(np.float32)
    x = np.stack([t, levels.mean(1), np.zeros_like(t)], axis=1)
    x[tr, 2] = base()[1][tr, 2]
    ev = Evaluation(te, y, c)
    old = json.loads((ROOT / "stress.json").read_text())["stress"]
    for method in ["ensemble", "concat", "GPA"]:
        alg = Alignment("GPA" if method == "GPA" else "RAW", pca_dim=16, seed=SEED).fit(x[tr])
        z = alg.transform(x)[:, :2]
        if method == "ensemble":
            t2 = head(z[:, 0], y, tr)
            adc = head(z[:, 1], y, tr)

            def predict(u, t2=t2, adc=adc):
                return (t2(u[:, 0]) + adc(u[:, 1])) / 2

            fallback = t2(z[te, 0])
        elif method == "concat":
            clf = head(z.reshape(len(z), -1), y, tr)

            def predict(u, clf=clf):
                return clf(u.reshape(len(u), -1))

            partial = z[te].copy()
            partial[:, 1] = 0
            fallback = predict(partial)
        else:
            clf = head(z.mean(1), y, tr)

            def predict(u, clf=clf):
                return clf(u.mean(1))

            fallback = clf(z[te, 0])
        ref = predict(z)
        cut = thresholds(y[val], ref[val])
        ev.add(method + "_absent", fallback, ref[te], cut)
        for n, ids in LEVELS.items():
            inp = x[te].copy()
            inp[:, 1] = levels[te][:, ids].mean(1)
            p = predict(alg.transform(inp)[:, :2])
            ev.add(method + "_" + str(n), p, ref[te], cut)
        for suffix, key in [("3", "drop"), ("5", "clean"), ("absent", "absent")]:
            score = ev.metrics[method + "_" + suffix]["auc"][0]
            assert abs(score - old[method][key]["auc"][0]) < 0.0001, (
                method,
                key,
                score,
                old[method][key],
            )
    data = {"verified_comparisons": checked, "article16": ev.export("article16")}
    with np.load(OUT / "fixed.npz") as f:
        for site in np.unique(c):
            keep = c[te] == site
            local = Evaluation(te[keep], y, c)
            for k in ("ensemble_3", "concat_3", "adc_3", "ensemble_1", "int8"):
                cuts = {
                    name: op["threshold"]
                    for name, op in report["fixed"]["metrics"][k]["operating"].items()
                }
                local.add(k, f[k][:, keep], f[k + "_original"][keep], cuts)
            data[site] = local.metrics
    (OUT / "checks.json").write_text(json.dumps(data, indent=2, allow_nan=False))
    print("Verified", checked, "comparisons and reproduced nine article AUROCs")


if __name__ == "__main__":
    with threadpool_limits(1):
        main()
