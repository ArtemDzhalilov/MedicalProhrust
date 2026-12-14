"""Exploratory comparison at observed workload and sensitivity to the validation cutoff."""

import json

import numpy as np
from scipy.stats import binomtest
from threadpoolctl import threadpool_limits

from scripts.article_analysis import boot, ci
from scripts.picai_discordance import take
from scripts.picai_second_train import CUT, OUT, SEED, TE, VA, data


def main():
    cases, _, _, _, y, c, grade = data()
    d = json.loads((OUT / "report.json").read_text())
    with np.load(OUT / "predictions.npz") as p, np.load(OUT / "evaluation.npz") as e:
        valid = VA[p["score"][VA] < CUT]
        idx = TE[e["negative"]]
        assert np.array_equal(e["case"], y[TE])
        assert np.array_equal(idx, TE[p["score"][TE] < CUT])
        cut = np.quantile(p["primary"][valid], 0.90, method="higher")
        flagged = p["primary"][idx] >= cut
        n = int(flagged.sum())
        case = y[idx]
        hits = e["hit"][idx - 180]
        high = grade[idx - 180] >= 3
        assert np.all(hits <= case)
        out = dict(
            n=n, expected_random=float(case.mean() * n), comparison={}, by_center={}, validation={}
        )
        for site in np.unique(c[idx]):
            use = c[idx] == site
            keep = use & flagged
            out["by_center"][site] = dict(
                negative=int(use.sum()),
                flagged=int(keep.sum()),
                missed=int(case[use].sum()),
                found=int(case[keep].sum()),
                localized=int(hits[keep].sum()),
            )
        weights = boot(y[idx], c[idx]).astype(float)
        capacity = np.full(len(weights), n)
        ref = take(p["score"][idx], weights, capacity)
        for key in ["score", "global", "primary", "plus_hbv", "adc", "hbv", "peak", "geo"]:
            q = take(p[key][idx], weights, capacity)
            if key == "primary":
                assert np.array_equal(q[0].astype(bool), flagged)
            out["comparison"][key] = {
                k: dict(n=int(q[0] @ v), delta=ci((q - ref) @ v))
                for k, v in [("found", case), ("high", high), ("localized", hits)]
            }
        for name, a, b in [
            ("yield", case[flagged].sum(), n),
            ("recall", case[flagged].sum(), case.sum()),
            ("high", high[flagged].sum(), high.sum()),
        ]:
            out[name] = dict(
                rate=float(a / b), exact=list(binomtest(int(a), int(b)).proportion_ci())
            )
        rng = np.random.default_rng(SEED)
        sampled = rng.choice(p["primary"][valid], (5000, len(valid)))
        thresholds = np.quantile(sampled, 0.90, method="higher", axis=1)
        chosen = p["primary"][idx][None, :] >= thresholds[:, None]
        for k, v in [("n", chosen.sum(1)), ("found", chosen @ case), ("threshold", thresholds)]:
            out["validation"][k] = np.quantile(v, [0.025, 0.5, 0.975]).tolist()
        assert d["automatic"]["methods"]["primary"]["case"] == case[flagged].sum()
        (OUT / "sensitivity.json").write_text(json.dumps(out, indent=2))
        print(
            out["by_center"],
            out["comparison"]["score"],
            out["comparison"]["primary"],
            out["validation"],
            out["yield"],
            out["recall"],
        )


if __name__ == "__main__":
    with threadpool_limits(1):
        main()
