"""Secondary PI-CAI checks. Ranking, localization and paired quality control."""

import json

import numpy as np
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from scripts.picai_discordance import (
    BASE,
    OUT,
    SEED,
    TE,
    TR,
    Alignment,
    boot,
    data,
    interval,
    save,
    vector_auc,
)


def full_pair_audit(x, y, c):
    # Enumerate every within-centre, same-class swap. Each query gets equal weight.
    groups = np.char.add(c[TE], y[TE].astype(str))
    masks = (groups[:, None] == groups[None, :]) & ~np.eye(len(TE), dtype=bool)
    stats = {}
    for name, method, dim in [("raw", "RAW", None), ("gpa16", "GPA", 16), ("gpa384", "GPA", None)]:
        z = Alignment(method, pca_dim=dim, seed=SEED).fit(x[TR]).transform(x[TE]).astype(float)
        z /= np.linalg.norm(z, axis=2, keepdims=True)
        for tag, i, j in [("t2_adc", 0, 1), ("adc_hbv", 1, 2), ("t2_hbv", 0, 2)]:
            gap = 1 - z[:, i] @ z[:, j].T
            true = np.diag(gap)
            bad = gap[masks]
            weights = (masks / masks.sum(axis=1, keepdims=True))[masks]
            score = roc_auc_score(
                np.r_[np.zeros(len(true)), np.ones(len(bad))],
                np.r_[true, bad],
                sample_weight=np.r_[np.ones(len(true)), weights],
            )
            by_site = {}
            for site in np.unique(c):
                rows = c[TE] == site
                sub = masks[rows]
                observed = true[rows]
                false = gap[rows][sub]
                by_site[site] = float(
                    roc_auc_score(
                        np.r_[np.zeros(len(observed)), np.ones(len(false))],
                        np.r_[observed, false],
                        sample_weight=np.r_[
                            np.ones(len(observed)), (sub / sub.sum(1, keepdims=True))[sub]
                        ],
                    )
                )
            stats[name + "_" + tag] = dict(auc=float(score), by_site=by_site)
    return dict(pairs=int(masks.sum()), methods=stats)


def joint_review(cases, s, y, grade, small, cut):
    with np.load(BASE / "medical_lesions_scores.npz") as f:
        idx = np.array([list(cases).index(k) for k in f["ids"]])
        offsets = f["offsets"]
        target = f["assignments"]
        scores = {k: f[k] for k in ["t2", "native_fusion", "gpa"]}
        scores["gap"] = abs(scores["t2"] - scores["gpa"])
    negative = s["score"][idx] < cut
    missed = negative & (y[idx] == 1)
    assert np.all((target >= 0))
    n = int(negative.sum())
    locations = {}
    queues = {
        k: s[k][idx]
        for k in ["geo", "geo384", "disagreement", "spread", "hbv", "adc", "score", "combined"]
    }
    for k, v in scores.items():
        best = np.array([a + v[a:b].argmax() for a, b in zip(offsets[:-1], offsets[1:])])
        locations[k] = target[best] > 0
        queues["peak_" + k] = v[best]
    assert not np.any(locations["gpa"] & (y[idx] == 0))
    out = dict(
        negative=n,
        missed=int(missed.sum()),
        high=int(sum(missed & (grade[idx] >= 3))),
        small=int(sum(missed & small[idx])),
        queues={},
    )
    for frac in [10, 20, 30, 100]:
        count = int(np.ceil(n * frac / 100))
        out["queues"][frac] = {}
        for k, r in queues.items():
            selected = np.argsort(-np.where(negative, r, -np.inf), kind="stable")[:count]
            assert negative[selected].all()
            out["queues"][frac][k] = dict(
                n=count,
                flagged=int(y[idx][selected].sum()),
                localized={m: int(g[selected].sum()) for m, g in locations.items()},
            )
    return out


def main():
    report = json.loads((OUT / "clinical.json").read_text())
    with np.load(OUT / "clinical.npz") as f:
        s = dict(f)
    cases, x, _, _, y, c, grade = data()
    np.testing.assert_array_equal(y[TE], s["y"])
    base = report["score_80"]
    cut = base["cut"]
    neg = s["score"] < cut
    label = y[TE]
    small = (s["volume"] > 0) & (s["volume"] < 0.5)
    b = boot(label, c[TE]).astype(float)
    err = (~neg) != label
    out = dict(incremental={}, directional={}, centers={}, consistency={})
    for key in ["base_risk", "with_geo", "combined"]:
        a = vector_auc(err, np.where(neg, s[key], 1 - s[key]), b)
        if key == "base_risk":
            reference = a
        out["incremental"][key] = interval(a - reference)
    for k in ["score", "geo", "disagreement", "adc", "hbv", "spread", "three", "combined"]:
        top = np.flatnonzero(neg)[np.argsort(-s[k][neg])[:8]]
        assert (
            int(label[top].sum())
            == base["queues"]["10"]["methods"]["near" if k == "score" else k]["found"]
        )
    for k, r in [
        ("hbv", s["hbv"]),
        ("hbv_minus_ensemble", s["hbv"] - s["score"]),
        ("adc_minus_t2", s["adc"] - s["t2"]),
        ("t2_minus_adc", s["t2"] - s["adc"]),
    ]:
        rec = out["directional"][k] = {}
        for cond in [70, 80, 90]:
            chosen = s["score"] < report[f"score_{cond}"]["cut"]
            n = int(np.ceil(sum(chosen) * 0.1))
            top = np.flatnonzero(chosen)[np.argsort(-r[chosen])[:n]]
            rec[cond] = dict(
                n=n,
                missed=int(label[chosen].sum()),
                found=int(sum(label[top])),
                high=int(sum(grade[top] >= 3)),
                small=int(small[top].sum()),
            )
    for site in np.unique(c):
        use = neg & (c[TE] == site)
        out["centers"][site] = dict(
            negative=int(use.sum()),
            missed=int(label[use].sum()),
            auc={
                k: float(roc_auc_score(label[use], s[k][use]))
                for k in ["score", "geo", "hbv", "disagreement"]
            },
        )
    out["local"] = joint_review(cases[TE], s, label, grade, small, cut)
    out["all_pairs"] = full_pair_audit(x, y, c)
    with np.load(OUT / "learning.npz") as f:
        assert all(set(order) == set(TR) for order in f["orders"])
        summary = json.loads((OUT / "learning.json").read_text())
        for n in summary:
            for k, rec in summary[n].items():
                assert (
                    abs(np.mean([roc_auc_score(label, v) for v in f[f"{n}_{k}"]]) - rec["auc"][0])
                    < 1e-10
                )
    save("checks", out)


if __name__ == "__main__":
    with threadpool_limits(1):
        main()
