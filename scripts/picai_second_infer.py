"""PI-CAI research only. Run on a cached case and the previous model's T2 and ADC probabilities."""

import argparse
import json

import joblib
import numpy as np

from scripts.picai_second_features import FEATURES, MM, OUT
from scripts.picai_second_train import peaks


def review(bundle, t2, adc, features, direction, center):
    if not (0 <= t2 <= 1 and 0 <= adc <= 1):
        raise ValueError("Expected probabilities in [0,1]")
    score = (t2 + adc) / 2
    if score >= bundle["gate"]:
        return dict(eligible=False)
    if features.shape != (len(MM), 50) or not np.isfinite(features).all():
        raise ValueError("Expected finite candidate descriptors on the PI-CAI review grid")
    v = bundle["detector"].predict_proba(features)[:, 1]
    idx, summary = peaks(v)
    value = float(
        bundle["ranker"].predict_proba(np.r_[score, t2, adc, abs(t2 - adc), summary][None])[0, 1]
    )
    return dict(
        eligible=True,
        priority=value,
        review=value >= bundle["cut"],
        points_lps_mm=(center + MM[idx, ::-1] @ direction.T).tolist(),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case")
    parser.add_argument("--t2", type=float, required=True)
    parser.add_argument("--adc", type=float, required=True)
    args = parser.parse_args()
    with np.load(FEATURES / (args.case + ".npz")) as grid:
        print(
            json.dumps(
                review(
                    joblib.load(OUT / "second_read.joblib"),
                    args.t2,
                    args.adc,
                    grid["features"],
                    grid["direction"],
                    grid["center"],
                )
            )
        )
