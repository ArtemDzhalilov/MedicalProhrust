"""Evaluate the frozen second-read score as a patient-level classifier."""

import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from scripts.article_analysis import boot, ci, logistic, ranks, read
from scripts.picai_discordance import TE, TR, VA, data, threshold

DATA = Path("outputs/picai_combined")
SOURCE = Path("outputs/picai_second_read")
PROTOCOL = Path("docs/picai_full_head_protocol.md")


def common(scores):
    return np.column_stack([scores[k] for k in ("score", "t2", "adc", "disagreement")])


def evaluate(scores, labels, centers, cuts):
    draws = boot(labels, centers)
    stats = {key: ranks(labels, scores[key], draws) for key in cuts}
    decisions = {key: scores[key] >= cut for key, cut in cuts.items()}
    return dict(
        n=len(labels),
        positive=int(labels.sum()),
        auc={k: ci(v) for k, v in stats.items()},
        delta={k: ci(stats["primary"] - v) for k, v in stats.items() if k != "primary"},
        counts={
            k: dict(tp=int(v[labels == 1].sum()), fp=int(v[labels == 0].sum()))
            for k, v in decisions.items()
        },
    )


def main():
    known, _, _, _, labels, centers, _ = data()
    path = SOURCE / "predictions.npz"
    assert (
        hashlib.sha256(path.read_bytes()).hexdigest()
        == json.loads((SOURCE / "record.json").read_text())["predictions"]
    )
    with np.load(path) as old:
        np.testing.assert_array_equal(old["cases"], known)
        global_head = make_pipeline(StandardScaler(), logistic(0.1)).fit(
            common(old)[TR], labels[TR]
        )
        recovered = global_head.predict_proba(common(old)[TE])[:, 1]
        np.testing.assert_allclose(recovered, old["global"][TE], atol=1e-8)
        cuts = {
            k: float(threshold(labels[VA], old[k][VA], 0.8))
            for k in ("score", "global", "peak", "primary")
        }
        base = evaluate({k: old[k][TE] for k in cuts}, labels[TE], centers[TE], cuts)
    cases = json.loads((DATA / "cases.json").read_text())
    ids = {case.split("_")[0] for case in cases}
    assert len(ids) == len(cases) == 235 and not ids.intersection(
        case.split("_")[0] for case in known
    )
    meta = {
        r["patient_id"] + "_" + r["study_id"]: r
        for r in read(Path("data/picai_metadata/marksheet.csv"))
    }
    y = np.array([int(int(meta[k]["case_ISUP"]) >= 2) for k in cases])
    site = np.array([meta[k]["center"] for k in cases])
    predictions = [json.loads((DATA / "predictions" / (k + ".json")).read_text()) for k in cases]
    extra = {
        k: np.array([r[k] for r in predictions]) for k in ("score", "adc", "primary", "deepest")
    }
    extra["peak"] = extra["deepest"]
    extra["t2"] = 2 * extra["score"] - extra["adc"]
    extra["disagreement"] = abs(extra["t2"] - extra["adc"])
    extra["global"] = global_head.predict_proba(common(extra))[:, 1]
    result = dict(
        protocol=hashlib.sha256(PROTOCOL.read_bytes()).hexdigest(),
        cuts=cuts,
        base=base,
        extra=evaluate(extra, y, site, cuts),
    )
    dest = Path("outputs/picai_level_replication/full_head.json")
    dest.parent.mkdir(exist_ok=True, parents=True)
    dest.write_text(json.dumps(result, indent=2, allow_nan=False) + chr(10))
    print(result)


if __name__ == "__main__":
    main()
