"""Descriptive center predictability, isolated from diagnostic models."""

import hashlib
import json

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from scripts.loco_stats import D
from scripts.t2_six import inputs


def main():
    keys, x, s, _, _ = inputs("full")
    x = x[:, [0, 2, 1]]
    assert (
        hashlib.sha256(x.tobytes()).hexdigest()
        == json.loads((D / "config.json").read_text())["features"]
    )
    np.testing.assert_array_equal(keys, np.load(D / "pred.npz")["case"])
    out = {}
    for k, t in zip(
        ["T2W", "HBV", "ADC", "All"], [*x.transpose(1, 0, 2), x.reshape(len(x), -1)], strict=True
    ):
        pred = cross_val_predict(
            make_pipeline(StandardScaler(), LogisticRegression(C=0.01, max_iter=2000)),
            t,
            s,
            cv=StratifiedKFold(5, shuffle=True, random_state=9231),
        )
        out[k] = balanced_accuracy_score(s, pred)
    (D / "shift.json").write_text(json.dumps(out))


if __name__ == "__main__":
    with threadpool_limits(1):
        main()
