"""Matched 384-dimensional baselines for extended leave-center-out probes."""

import json

import numpy as np
from threadpoolctl import threadpool_limits

from scripts.run_local_lesion_probe import OUT, REF, Alignment, base, load_inputs, logistic, report


def main():
    rows, _, y, site = base()
    ids = [r["patient"] for r in rows]
    patch = load_inputs(rows)[0]
    extra = []
    for k in json.loads((REF / "augmented_lock.json").read_text()):
        with np.load(REF / "extra" / (k + ".npz")) as f:
            extra.append(f["features"])
        ids.append(k.split("_")[0])
    x = np.concatenate([patch, np.stack(extra)])
    with np.load(REF / "augmented_predictions.npz") as f:
        site = np.r_[site, f["site"]]
    ids = np.array(ids)
    scores = {}
    for c in np.unique(site):
        tr = np.flatnonzero(site[:475] != c)
        te = np.flatnonzero((site == c) & (np.arange(len(ids)) >= 180))
        data = x[np.r_[tr, te]].reshape(-1, 3, 384)
        n = len(tr)
        z = Alignment("RAW").fit(data[: 52 * n]).transform(data).reshape(-1, 52, 3, 384)
        a, b = z.mean(1, dtype=float), z.std(1)

        def predict(v):
            return logistic(0.01).fit(v[:n], y[tr]).predict_proba(v[n:])[:, 1]

        for tag, v in [("mean", a), ("moments", np.concatenate([a, b], axis=2))]:
            single = [predict(v[:, j]) for j in range(3)]
            for name, p in zip(
                ["T2", "ADC", "HBV", "ensemble"], [*single, np.mean(single, 0)], strict=True
            ):
                scores.setdefault(name + tag, np.full(len(ids), np.nan))[te] = p
    results = {}
    for group, idx in [("old", slice(180, 475)), ("augmented", slice(475, None))]:
        with np.load(OUT / "extended" / (group + ".npz")) as f:
            np.testing.assert_array_equal(ids[idx], f["ids"])
            p = {k: v[idx] for k, v in scores.items()}
            for k in ["raw384_patient", "raw384_moments", "expanded_mil", "gpa384_moments"]:
                p[k] = f[k]
            results[group] = report(p, f["site"], f["y"])
            print(
                group,
                {k: round(v["auc"][0], 4) for k, v in results[group]["summary"].items()},
                results[group]["delta"]["gpa384_moments"]["ensemblemoments"],
            )
    (OUT / "extended" / "ensemble.json").write_text(json.dumps(results, indent=2, allow_nan=False))


if __name__ == "__main__":
    with threadpool_limits(1):
        main()
