"""Exploratory paired contrasts and alignment distance audit after initial analysis."""

import json

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from scripts.run_picai_pathology import (
    LOCAL,
    OUT,
    base,
    bootstrap_counts,
    ci,
    weighted_rank_metrics,
)


def main():
    report = json.loads((OUT / "report.json").read_text())
    rows, _, y, site = base()
    dist = []
    for r in rows[180:]:
        with np.load(LOCAL / "pairs" / (r["case"] + ".npz")) as f:
            dist.append(f["distances"])
    d = np.array(dist)
    data = dict(over10=int((d > 10).sum()), patients=int((d.max(1) > 10).sum()), patches=d.size)
    with np.load(OUT / "predictions.npz") as f:
        assert len(set(f["ids"])) == 295
        np.testing.assert_array_equal(f["y"], y[180:])
        np.testing.assert_array_equal(f["site"], site[180:])
        names = list(report["summary"])
        for group, mask in [("all", np.ones(295, bool)), ("within10", d.max(1) <= 10)]:
            measures = {k: [] for k in names}
            for i, c in enumerate(sorted(set(f["site"]))):
                sel = (f["site"] == c) & mask
                truth = f["y"][sel]
                counts = np.vstack(
                    [np.ones(len(truth)), bootstrap_counts(truth, f["site"][sel], 5000, 198427 + i)]
                )
                for k in names:
                    v = f[k][sel]
                    if group == "all":
                        np.testing.assert_allclose(
                            roc_auc_score(truth, v), report["summary"][k]["centers"][i]
                        )
                        if k.startswith("decoder"):
                            assert np.isfinite(average_precision_score(truth, v))
                    measures[k].append(weighted_rank_metrics(truth, v, counts)[0])
            m = {k: np.mean(v, 0) for k, v in measures.items()}
            pairs = [
                (a, b)
                for a in ("local_flat_111", "local_flat_211")
                for b in (
                    "pair",
                    "local_concat",
                    "local_ensemble",
                    "concat_mil",
                    "local_HBV",
                    "global_flat_111",
                )
            ]
            pairs.extend(
                [
                    ("full", "concat_mil"),
                    ("local_concat", "pair_concat"),
                    ("local_ensemble", "pair_ensemble"),
                    ("concat_mil", "local_concat"),
                ]
            )
            data[group] = dict(
                n=int(mask.sum()),
                auc={k: ci(v) for k, v in m.items()},
                delta={a + " vs " + b: ci(m[a] - m[b]) for a, b in pairs},
            )
    (OUT / "followup.json").write_text(json.dumps(data, indent=2))
    print(data["over10"], data["patients"])
    for k, v in data["all"]["delta"].items():
        print(k, np.round(v, 4))
    print(data["within10"]["delta"]["full vs concat_mil"])


if __name__ == "__main__":
    main()
