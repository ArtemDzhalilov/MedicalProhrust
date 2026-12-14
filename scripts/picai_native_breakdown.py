"""Exploratory breakdown of decoder scores by input and center."""

import json

import numpy as np

from medicalprohrust.experiments.metrics import bootstrap_counts
from scripts.article_analysis import boot, ci, ranks
from scripts.picai_level_replication_extract import DATA, OUT


def main():
    maps = {}
    for case in json.loads((DATA / "cases.json").read_text()):
        with np.load(OUT / "features" / (case + ".npz")) as f:
            maps[case.split("_")[0]] = np.array(
                [np.sort(f[k + "_scores"])[-2:].mean() for k in ("t2w", "adc")]
            )
    stats, pooled, details = [], [], {}
    with np.load(OUT / "extra.npz") as f:
        for i, site in enumerate(("PCNN", "RUMC", "ZGT")):
            y = f[site + "_y"]
            t, a = np.stack([maps[k] for k in f[site + "_ids"]]).T
            scores = {
                k: f[site + "_" + k]
                for k in ("native_top2", "native_max", "gpa_top2", "late_top2", "concat_top2")
            }
            np.testing.assert_allclose(scores["native_top2"], (t + a) / 2)
            scores.update(t2=t, adc=a)
            b = np.vstack(
                [np.ones(len(y)), bootstrap_counts(y, np.repeat(site, len(y)), 5000, 144021 + i)]
            )
            stats.append({k: ranks(y, p, b) for k, p in scores.items()})
            details[site] = dict(
                positive=int(y.sum()), n=len(y), auc={k: float(v[0]) for k, v in stats[-1].items()}
            )
            pooled.append((y, np.repeat(site, len(y)), scores))
    macro = {k: np.mean([s[k] for s in stats], axis=0) for k in scores}
    y = np.concatenate([p[0] for p in pooled])
    b = boot(y, np.concatenate([p[1] for p in pooled]))
    overall = {k: ranks(y, np.concatenate([p[2][k] for p in pooled]), b) for k in scores}
    result = dict(centers=details)
    for name, d in (("equal_center", macro), ("pooled", overall)):
        result[name] = {k: ci(v) for k, v in d.items()}
        result[name + "_delta"] = {
            k: ci(d["native_top2"] - v) for k, v in d.items() if k != "native_top2"
        }
    (OUT / "native.json").write_text(json.dumps(result, indent=2) + chr(10))
    print(details)
    for k in result:
        if k != "centers":
            print(k, {n: [round(a, 4) for a in v] for n, v in result[k].items()})


if __name__ == "__main__":
    main()
