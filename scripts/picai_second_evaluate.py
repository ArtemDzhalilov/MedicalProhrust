"""Patient-level evaluation of frozen review queues, with paired bootstrap."""

import csv
import json

import numpy as np
from threadpoolctl import threadpool_limits

from scripts.article_analysis import boot, ci
from scripts.article_volumes import BASE
from scripts.picai_discordance import TE, VA, assess, data, take, threshold
from scripts.picai_second_features import MM, OUT, digest
from scripts.picai_second_train import CUT, MODELS, PROTOCOL, annotation, arguments


def queue_summary(scores, neg, outcomes, weights, full):
    idx = np.flatnonzero(neg)
    w = weights[:, idx]
    yy = outcomes["case"][idx]
    result = dict(n=len(idx), total={k: int(sum(v[idx])) for k, v in outcomes.items()}, queues={})
    if not len(idx):
        return result
    if full:
        result["auc"] = assess(yy, {k: v[idx] for k, v in scores.items()}, w, "score")
        result["auc_localized"] = assess(
            outcomes["hit"][idx], {k: v[idx] for k, v in scores.items()}, w, "score"
        )
    for budget in [5, 10, 20, 30, "fixed30"] if full else [10, 20]:
        capacity = (
            np.minimum(w.sum(1), 30) if budget == "fixed30" else np.ceil(w.sum(1) * budget / 100)
        )
        control = take(scores["score"][idx], w, capacity)
        compare = take(scores["global"][idx], w, capacity)
        k = int(capacity[0])
        entry = dict(size=k, random=float(k * yy.mean()), methods={})
        for name, v in scores.items():
            n = len(w) if budget == 10 and full else 1
            q = take(v[idx], w[:n], capacity[:n])
            indices = idx[q[0] > 0]
            assert len(indices) == k
            r = {key: int(vec[indices].sum()) for key, vec in outcomes.items()}
            if n > 1:
                for key in ["case", "hit", "three"]:
                    for tag, ref in [("score", control), ("global", compare)]:
                        r[key + "_vs_" + tag] = ci((q - ref) @ outcomes[key][idx].astype(float))
            entry["methods"][name] = r
        result["queues"][budget] = entry
    return result


def old_gpa(cases, miss, hit):
    with np.load(BASE / "medical_lesions_scores.npz") as f:
        idx = np.array([list(cases).index(k) for k in f["ids"]])
        offsets = f["offsets"]
        old = np.array(
            [
                f["assignments"][a + np.argmax(f["gpa"][a:b])] > 0
                for a, b in zip(offsets[:-1], offsets[1:])
            ]
        )
    subset = miss[idx]
    return dict(
        n=len(idx),
        missed=int(subset.sum()),
        previous=int(sum(old & subset)),
        joint=int(sum(hit[idx] & subset)),
        overlap=int(sum(hit[idx] & subset & old)),
    )


def main():
    labels, hashes = arguments()
    rec = json.loads((OUT / "record.json").read_text())
    assert rec["predictions"] == digest(OUT / "predictions.npz") and rec["protocol"] == digest(
        PROTOCOL
    )
    cases, x, _, _, y, c, grade = data()
    with np.load(OUT / "predictions.npz") as preds:
        assert np.array_equal(cases, preds["cases"])
        scores = {k: preds[k][TE] for k in preds.files if not k.startswith("loc_") and k != "cases"}
        val = {k: preds[k][VA] for k in scores}
        coords = {k: preds["loc_" + k][TE] for k in MODELS}
    with np.load("outputs/picai_discordance/clinical.npz") as prev:
        for k in ["score", "geo", "adc", "t2", "hbv"]:
            np.testing.assert_allclose(scores[k], prev[k], atol=1e-7)
    volume = np.zeros(len(TE))
    matches = {k: np.zeros((len(TE), 3), bool) for k in MODELS}
    strict = {k: np.zeros((len(TE), 3), bool) for k in MODELS}
    possible = np.zeros(len(TE), bool)
    for i in np.flatnonzero(y[TE]):
        near, inside, volume[i] = annotation(cases[TE[i]], labels, hashes)
        possible[i] = near.any()
        for k in MODELS:
            matches[k][i] = near[coords[k][i]]
            strict[k][i] = inside[coords[k][i]]
    test = y[TE].astype(bool)
    neg = scores["score"] < CUT
    assert (sum(neg), sum(neg & test)) == (78, 15)
    hit = matches["joint"][:, 0]
    outcomes = {
        "case": test,
        "high": grade >= 3,
        "small": test & (volume < 0.5),
        "hit": hit,
        "inside": strict["joint"][:, 0],
        "three": matches["joint"].any(1),
        "hit_high": hit & (grade >= 3),
        "hit_small": hit & (volume < 0.5),
    }
    for k in MODELS:
        outcomes[k + "_hit"] = matches[k][:, 0]
    b = boot(y[TE], c[TE]).astype(float)
    report = dict(
        record=digest(OUT / "record.json"),
        previous=old_gpa(cases[TE], test & neg, hit),
        local={},
        cuts={},
        centers={},
    )
    for key, mask in [("positive", test), ("missed", test & neg)]:
        summary = dict(n=int(sum(mask)), reachable=int(sum(possible & mask)))
        for k in MODELS:
            summary[k] = dict(
                first=int(sum(matches[k][mask, 0])),
                three=int(sum(matches[k][mask].any(1))),
                strict=int(sum(strict[k][mask, 0])),
            )
        report["local"][key] = summary
    for target in (80, 70, 90):
        cut = threshold(y[VA], val["score"], target / 100)
        result = queue_summary(scores, scores["score"] < cut, outcomes, b, target == 80)
        report["cuts"][target] = dict(threshold=cut, **result)
    for site in np.unique(c[TE]):
        report["centers"][site] = queue_summary(scores, neg & (c[TE] == site), outcomes, b, False)
    valid = val["score"] < CUT
    report["automatic"] = {"validation_negative": int(sum(valid)), "methods": {}}
    for k, v in val.items():
        if not np.isfinite(v).all():
            continue
        cut = float(np.quantile(v[valid], 0.90, method="higher"))
        selected = neg & (scores[k] >= cut)
        report["automatic"]["methods"][k] = dict(
            threshold=cut,
            n=int(selected.sum()),
            **{name: int(sum(vec & selected)) for name, vec in outcomes.items()},
        )
    order = np.flatnonzero(neg)[np.argsort(-scores["primary"][neg])]
    # This file is local only. Coordinates are physical LPS in mm, not voxel numbers.
    with (OUT / "review_local.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "rank",
                "case",
                "within_budget",
                "automatic_flag",
                "prior_score",
                "priority",
                "x_mm",
                "y_mm",
                "z_mm",
            ]
        )
        for rank, i in enumerate(order, 1):
            key = cases[TE[i]]
            with np.load(OUT / "features" / (key + ".npz")) as grid:
                point = grid["center"] + grid["direction"] @ MM[coords["joint"][i, 0]][::-1]
            w.writerow(
                [
                    rank,
                    key,
                    int(rank <= 8),
                    int(
                        scores["primary"][i]
                        >= report["automatic"]["methods"]["primary"]["threshold"]
                    ),
                    scores["score"][i],
                    scores["primary"][i],
                    *point,
                ]
            )
    np.savez_compressed(OUT / "evaluation.npz", **outcomes, negative=neg)
    (OUT / "report.json").write_text(
        json.dumps(report, indent=2, allow_nan=False, default=lambda v: v.item())
    )
    print(report["local"], report["previous"])


if __name__ == "__main__":
    with threadpool_limits(1):
        main()
