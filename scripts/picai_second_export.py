"""Refit the locked primary specification and verify before exporting local weights."""

import json

import joblib
import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from scripts.picai_second_features import FEATURES, MM
from scripts.picai_second_infer import review
from scripts.picai_second_train import (
    CUT,
    OUT,
    SEED,
    TE,
    TR,
    VA,
    arguments,
    data,
    digest,
    logistic,
    sampled,
    score_maps,
    train_maps,
)


def run():
    labels, hashes = arguments()
    cases, _, _, _, y, _, _ = data()
    parts, _ = sampled(cases, y, labels, hashes)
    with np.load(OUT / "predictions.npz") as f:
        common = np.column_stack([f[k] for k in ["score", "t2", "adc", "disagreement"]])
        predicted = f["primary"]
        points = f["loc_joint"]
        assert np.array_equal(f["cases"], cases)
    loc = {"joint": np.zeros((len(y), 3), int)}
    summary = {"joint": np.zeros((len(y), 7))}
    for tr, hold in StratifiedKFold(5, shuffle=True, random_state=SEED).split(TR, y[TR]):
        score_maps(cases, hold, train_maps(parts, tr, False), loc, summary)
    np.testing.assert_array_equal(points[TR], loc["joint"][TR])
    ranker = make_pipeline(StandardScaler(), logistic(0.1)).fit(
        np.c_[common[TR], summary["joint"][TR]], y[TR]
    )
    valid = VA[common[VA, 0] < CUT]
    bundle = dict(
        detector=train_maps(parts, TR, False)["joint"],
        ranker=ranker,
        gate=CUT,
        cut=float(np.quantile(predicted[valid], 0.90, method="higher")),
    )
    np.testing.assert_allclose(
        bundle["cut"],
        json.loads((OUT / "report.json").read_text())["automatic"]["methods"]["primary"][
            "threshold"
        ],
    )
    temp = OUT / "second_read.tmp"
    joblib.dump(bundle, temp, compress=3)
    bundle = joblib.load(temp)
    verified = flags = 0
    for i in np.r_[TE, VA]:
        if common[i, 0] >= CUT:
            continue
        with np.load(FEATURES / (cases[i] + ".npz")) as grid:
            result = review(
                bundle,
                common[i, 1],
                common[i, 2],
                grid["features"],
                grid["direction"],
                grid["center"],
            )
            np.testing.assert_allclose(result["priority"], predicted[i], atol=1e-10)
            np.testing.assert_allclose(
                result["points_lps_mm"], grid["center"] + MM[points[i], ::-1] @ grid["direction"].T
            )
            verified += 1
            if i in TE:
                flags += int(result["review"])
    temp.replace(OUT / "second_read.joblib")
    print(verified, flags, digest(OUT / "second_read.joblib"))


if __name__ == "__main__":
    with threadpool_limits(2):
        run()
