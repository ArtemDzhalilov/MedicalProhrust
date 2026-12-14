"""Exploratory decision-only cascade for the fixed, equally weighted PI-CAI ensemble."""

import json

import numpy as np
from threadpoolctl import threadpool_limits

from scripts.picai_preservation import OUT, boot, ci, head, read_features, scale, thresholds


def decide(t2, threshold, adc_predict):
    # The unseen ADC probability is bounded by [0, 1].
    lower = t2 / 2
    upper = (t2 + 1) / 2
    need_adc = (lower < threshold) & (upper >= threshold)
    result = lower >= threshold
    if need_adc.any():
        result[need_adc] = (t2[need_adc] + adc_predict(need_adc)) / 2 >= threshold
    return result, need_adc


def main():
    t, levels, _, _, _, y, c, _ = read_features()
    tr, te, val = np.arange(180), np.arange(180, 475), np.arange(475, 535)
    t2 = scale(t, tr)
    adc = scale(levels.mean(1), tr)
    pt = head(t2, y, tr)(t2)
    model = head(adc, y, tr)
    p = (pt + model(adc)) / 2
    cuts = thresholds(y[val], p[val])
    # Additional thresholds fixed on validation only, including a non-extreme target.
    for percent in [50, 70, 80]:
        scores = np.sort(p[val][y[val] == 1])[::-1]
        cuts[str(percent)] = float(scores[int(np.ceil(percent * len(scores) / 100)) - 1])
    cuts["fixed_half"] = 0.5
    with np.load(OUT / "fixed.npz") as data:
        np.testing.assert_allclose(data["ensemble_5"][0], p[te], atol=1e-10)
    b = boot(y[te], c[te])
    d = {}
    for key, cut in cuts.items():
        pred, needed = decide(pt[te], cut, lambda keep: model(adc[te[keep]]))
        assert np.array_equal(pred, p[te] >= cut)
        d[key] = dict(
            threshold=cut,
            skipped=int(sum(~needed)),
            skip_rate=ci(b @ (~needed).astype(float) / len(te)),
            disagreements=int(sum(pred != (p[te] >= cut))),
            tp=int(sum(pred & (y[te] == 1))),
            fp=int(sum(pred & (y[te] == 0))),
            centers={s: int(sum(~needed & (c[te] == s))) for s in np.unique(c)},
        )
    (OUT / "cascade.json").write_text(json.dumps(d, indent=2, allow_nan=False))
    for k, r in d.items():
        print(
            k, round(r["threshold"], 3), r["skipped"], r["tp"], r["fp"], np.round(r["skip_rate"], 3)
        )


if __name__ == "__main__":
    with threadpool_limits(1):
        main()
