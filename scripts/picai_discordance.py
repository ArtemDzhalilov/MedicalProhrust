"""PI-CAI discordance, review queues, synthetic QC, limited labels and lesion audit."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import SimpleITK as sitk
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler, normalize
from threadpoolctl import threadpool_limits

from scripts.article_analysis import ROOT, SEED, Alignment, base, boot, ci, logistic
from scripts.article_volumes import BASE, cohort
from scripts.picai_preservation import paired_auc
from scripts.prepare_picai import LABELS_COMMIT

OUT = Path("outputs/picai_discordance")
PROTOCOL = Path("docs/picai_discordance_protocol.md")
TR = np.arange(180)
TE = np.arange(180, 475)
VA = np.arange(475, 535)


def data():
    rows, x, y, c = base()
    val = [r for r in cohort() if r["split"] == "val"]
    rows += val
    assert len({r["patient"] for r in rows}) == len(rows) == 535
    cases = np.array([r["case"] for r in rows])

    def feature(k, key, folder=ROOT / "features"):
        with np.load(folder / f"{k}.npz") as f:
            return f[key]

    levels = np.stack([feature(k, "clean") for k in cases]).astype(float)
    val_t = np.stack(
        [
            feature(k, "features", Path("outputs/picai_t2_operating_budget/validation_features"))[1]
            for k in cases[VA]
        ]
    )
    assert np.max(abs(levels[:475].mean(1) - x[:, 1])) < 1e-4
    x = np.concatenate([x, np.stack([val_t, levels[VA].mean(1), np.zeros_like(val_t)], axis=1)])
    x[:, 1] = levels.mean(1)
    # No HBV is used or inferred for validation. Transforms operate per series.
    noise = {
        key: np.stack([feature(k, key) for k in cases[TE]])
        for key in ("noise", "blur", "shift", "lowres")
    }
    noise["outer_levels"] = levels[TE][:, [0, 4]].mean(1)
    y = np.array([int(r["label"]) for r in rows])
    c = np.array([r["center"] for r in rows])
    grade = np.array([int(r["case_ISUP"]) for r in rows[:475]])
    assert np.array_equal(grade >= 2, y[:475])
    return cases, x, levels, noise, y, c, grade[TE]


def cosine_gap(a, b):
    return 1 - np.sum(normalize(a) * normalize(b), axis=1)


def signals(x, levels, y, tr, te):
    raw = Alignment("RAW", seed=SEED).fit(x[tr])
    # Match the float64 baseline logistic regressions in the previous fixed model.
    scaler = StandardScaler().fit(x[tr].reshape(len(tr), -1))
    z = scaler.transform(x.reshape(len(x), -1)).reshape(x.shape)
    models = [logistic(0.01).fit(z[tr, j], y[tr]) for j in range(3)]
    p = np.stack([m.predict_proba(z[te, j])[:, 1] for j, m in enumerate(models)], axis=1)

    def adc(a):
        return models[1].predict_proba((a - scaler.mean_[384:768]) / scaler.scale_[384:768])[:, 1]

    alt = np.stack(
        [adc(levels[te][:, indices].mean(1)) for indices in [[0, 2, 4], [2], [1, 3]]], axis=1
    )
    alg = Alignment("GPA", pca_dim=16, seed=SEED).fit(x[tr])
    g = alg.transform(x[te])
    big = Alignment("GPA", seed=SEED).fit(x[tr]).transform(x[te])
    coords = z[:, :2].reshape(len(z), -1)
    distances = np.linalg.norm(coords[te, None] - coords[tr][None], axis=2)
    gap = cosine_gap(g[:, 0], g[:, 1])
    out = dict(
        geo=gap,
        geo384=cosine_gap(big[:, 0], big[:, 1]),
        three=(gap + cosine_gap(g[:, 0], g[:, 2]) + cosine_gap(g[:, 1], g[:, 2])) / 3,
        disagreement=abs(p[:, 0] - p[:, 1]),
        spread=p.std(1),
        ood=np.partition(distances, 4, axis=1)[:, :5].mean(1),
        instability=abs(alt - p[:, 1, None]).mean(1),
        t2=p[:, 0],
        adc=p[:, 1],
        hbv=p[:, 2],
        score=p[:, :2].mean(1),
    )
    return out, alg, raw


def crossfit(x, levels, y):
    folds = StratifiedKFold(5, shuffle=True, random_state=SEED)
    oof = {}
    for train, test in folds.split(TR, y[TR]):
        z, _, _ = signals(x, levels, y, train, test)
        for k, v in z.items():
            oof.setdefault(k, np.zeros(len(TR)))[test] = v
    return oof


def ancillary(oof, s, y):
    for name, keys in {
        "base_risk": ["score"],
        "with_geo": ["score", "geo"],
        "combined": [
            "score",
            "geo",
            "geo384",
            "three",
            "disagreement",
            "spread",
            "ood",
            "instability",
        ],
    }.items():
        a = np.column_stack([oof[k] for k in keys])
        b = np.column_stack([s[k] for k in keys])
        sc = StandardScaler().fit(a)
        s[name] = logistic(0.1).fit(sc.transform(a), y[TR]).predict_proba(sc.transform(b))[:, 1]


def threshold(y, s, target):
    return float(np.sort(s[y == 1])[::-1][int(np.ceil(target * y.sum())) - 1])


def ratio_ci(n, d):
    valid = d > 0
    return ci(n[valid] / d[valid]) if valid[0] else None


def vector_auc(y, p, b):
    y = np.asarray(y, dtype=int)
    if len(np.unique(y)) < 2:
        return None
    pos = y == 1
    wins = 0.5 + 0.5 * np.sign(p[pos, None] - p[None, ~pos])
    denom = b[:, pos].sum(1) * b[:, ~pos].sum(1)
    num = ((b[:, pos] @ wins) * b[:, ~pos]).sum(1)
    return np.divide(num, denom, out=np.full(len(num), np.nan), where=denom > 0)


def interval(v):
    return None if v is None else ci(v[np.isfinite(v)])


def assess(y, methods, b, ref):
    if len(np.unique(y)) < 2:
        return {}
    reference = vector_auc(y, methods[ref], b)
    result = {}
    for k, v in methods.items():
        score = vector_auc(y, v, b)
        assert np.isclose(score[0], roc_auc_score(y, v))
        result[k] = dict(
            auc=interval(score),
            vs_control=interval(score - reference),
            ap=float(average_precision_score(y, v)),
            valid_boot=int(np.isfinite(score).sum() - 1),
        )
    return result


def take(v, b, capacity):
    order = np.argsort(-v, kind="stable")
    ordered = b[:, order]
    # At the boundary, count only the copies that still fit in the review queue.
    count = np.minimum(
        ordered, np.maximum(capacity[:, None] - np.cumsum(ordered, axis=1) + ordered, 0)
    )
    return count[:, np.argsort(order)]


def review(s, y, c, grade, small, cut, main=False, base_key="score"):
    p = s[base_key]
    neg = p < cut
    fn = neg & (y == 1)
    error = (~neg) != y
    b = boot(y, c).astype(float)
    result = dict(
        cut=cut,
        negative=int(neg.sum()),
        missed=int(fn.sum()),
        missed_high=int(sum(fn & (grade >= 3))),
        missed_small=int(sum(fn & small)),
        false_alarms=int(sum((~neg) & (y == 0))),
        errors=int(error.sum()),
    )
    candidates = {"near": -abs(p - cut)}
    for k in ("geo", "three", "geo384", "disagreement", "spread", "ood", "instability"):
        candidates[k] = s[k]
    if main:
        err = candidates.copy()
        for k in ["base_risk", "with_geo", "combined"]:
            err[k] = np.where(neg, s[k], 1 - s[k])
        result["error"] = assess(error, err, b, "near")
    if not neg.any():
        return result
    for k in ("t2", "adc", "hbv", "base_risk", "with_geo", "combined"):
        candidates[k] = s[k]
    candidates = {k: v[neg] for k, v in candidates.items()}
    y0 = y[neg]
    w = b[:, neg]
    if main:
        result["fn"] = assess(y0, candidates, w, "near")
        result["high"] = assess(grade[neg] >= 3, candidates, w, "near")
        result["small"] = assess(small[neg], candidates, w, "near")
    result["queues"] = {}
    for label, frac in (
        [("5", 0.05), ("10", 0.1), ("20", 0.2), ("30", 0.3), ("all10", 0.1)]
        if main
        else [("10", 0.1), ("all10", 0.1)]
    ):
        n = w.sum(1)
        capacity = np.minimum(n, np.ceil((len(y) if label == "all10" else n) * frac))
        k = int(capacity[0])
        base = take(candidates["near"], w, capacity) @ y0
        q = dict(n=k, random=float(k * y0.mean()), methods={})
        for name, v in candidates.items():
            if not main and name not in (
                "near",
                "geo",
                "three",
                "disagreement",
                "t2",
                "adc",
                "combined",
                "geo384",
                "spread",
            ):
                continue
            if label == "10" and main:
                selected = take(v, w, capacity)
                hit = selected @ y0
                more = ci(hit - base)
                rate = ratio_ci(hit, w @ y0)
            else:
                selected = take(v, w[:1], capacity[:1])
                hit = selected @ y0
                more = rate = None
            chosen = selected[0].astype(bool)
            q["methods"][name] = dict(
                found=int(hit[0]),
                high=int(sum(chosen & (grade[neg] >= 3))),
                small=int(sum(chosen & small[neg])),
                additional_vs_near=more,
                recall=rate,
            )
        result["queues"][label] = q
    return result


def volume_flags(cases, y, folder, tree):
    manifest = json.loads(tree.read_text())
    assert manifest["sha"] == LABELS_COMMIT
    hashes = {r["path"]: r["sha"] for r in manifest["tree"]}
    volume = np.zeros(len(y))
    for i in np.flatnonzero(y):
        path = next(
            folder / "csPCa_lesion_delineations/human_expert" / group / (cases[i] + ".nii.gz")
            for group in ("Pooch25", "resampled")
            if (
                folder / "csPCa_lesion_delineations/human_expert" / group / (cases[i] + ".nii.gz")
            ).exists()
        )
        raw = path.read_bytes()
        assert (
            hashlib.sha1(f"blob {len(raw)}\0".encode() + raw).hexdigest()
            == hashes[str(path.relative_to(folder))]
        )
        im = sitk.ReadImage(str(path))
        a = sitk.GetArrayFromImage(im)
        volume[i] = (
            np.sum(a >= (1 if path.parent.name == "Pooch25" else 2))
            * np.prod(im.GetSpacing())
            / 1000
        )
        assert volume[i] > 0
    return volume


def localization(cases, y, grade, small, s, cut):
    with np.load(BASE / "medical_lesions_scores.npz") as f:
        idx = np.array([list(cases).index(k) for k in f["ids"]])
        offsets, counts, match = f["offsets"], f["counts"], f["assignments"]
        assert np.array_equal(counts > 0, y[idx]) and len(np.unique(idx)) == 196
        methods = {k: f[k] for k in ("t2", "native_fusion", "gpa")}
        methods["gap"] = abs(methods["t2"] - methods["gpa"])
    negative = s["score"][idx] < cut
    missed = negative & (y[idx] == 1)
    res = dict(
        n=len(idx),
        positive=int(y[idx].sum()),
        lesions=int(counts.sum()),
        missed=int(missed.sum()),
        missed_lesions=int(counts[missed].sum()),
        methods={},
    )
    for k, v in methods.items():
        pos = [start + np.argmax(v[start:end]) for start, end in zip(offsets[:-1], offsets[1:])]
        found = match[pos] > 0
        res["methods"][k] = dict(
            hit=int(found.sum()),
            missed_hit=int(sum(found & missed)),
            high_missed_hit=int(sum(found & missed & (grade[idx] >= 3))),
            small_missed_hit=int(sum(found & missed & small[idx])),
        )
    return res


def label_efficiency(x, y, c):
    def projection(idx, method):
        return Alignment(method, pca_dim=16, seed=SEED).fit(x[idx]).transform(x[:475]).astype(float)

    def mean_head(z, idx):
        return logistic(0.01).fit(z[idx].mean(1), y[idx]).predict_proba(z[TE].mean(1))[:, 1]

    def separate(z, idx):
        return np.stack(
            [logistic(0.01).fit(z[idx, j], y[idx]).predict_proba(z[TE, j])[:, 1] for j in range(3)]
        )

    g = projection(TR, "GPA")
    p = projection(TR, "RAW")
    raw = Alignment("RAW").fit(x[TR]).transform(x[:475]).astype(float)
    rng = np.random.default_rng(SEED)
    orders = [rng.permutation(TR) for _ in range(30)]
    preds = {}
    result = {}
    b = boot(y[TE], c[TE]).astype(float)
    ref = None
    for n in (180, 100, 50, 20):
        runs = []
        for order in orders[: 1 if n == 180 else 30]:
            idx = np.sort(order[:n])
            assert len(np.unique(y[idx])) == 2
            prob = separate(raw, idx)
            runs.append(
                dict(
                    t2=prob[0],
                    raw=prob.mean(0),
                    pca=separate(p, idx).mean(0),
                    gpa=mean_head(g, idx),
                    pca_subset=separate(projection(idx, "RAW"), idx).mean(0),
                    gpa_subset=mean_head(projection(idx, "GPA"), idx),
                )
            )
        scores = {k: np.stack([run[k] for run in runs]) for k in runs[0]}
        preds.update({f"{n}_{k}": v for k, v in scores.items()})
        aucs = {k: paired_auc(y[TE], v, b) for k, v in scores.items()}
        if ref is None:
            ref = aucs["raw"]
        result[n] = {}
        for key, v in aucs.items():
            vals = [roc_auc_score(y[TE], a) for a in scores[key]]
            result[n][key] = dict(
                auc=ci(v),
                sd=float(np.std(vals, ddof=1)) if n < 180 else None,
                vs_raw=ci(v - aucs["raw"]),
                vs_full=ci(v - ref),
                vs_subset=ci(v - aucs[key + "_subset"]) if key in ["pca", "gpa"] else None,
            )
        print("label budget", n, flush=True)
    np.savez_compressed(OUT / "learning.npz", **preds, orders=orders)
    return result


def save(name, d):
    (OUT / (name + ".json")).write_text(
        json.dumps(d, indent=2, allow_nan=False, default=lambda v: v.item())
    )


def wrong_pairs(groups):
    rng = np.random.default_rng(SEED)
    for _ in range(50):
        perm = np.arange(len(groups))
        for group in np.unique(groups):
            idx = rng.permutation(np.flatnonzero(groups == group))
            assert len(idx) > 1
            perm[idx] = np.roll(idx, 1)
        assert not np.any(perm == np.arange(len(groups)))
        yield perm


def audit_qc(x, y, c, noise, models):
    outputs = {}
    saved = {}
    weights = boot(y[TE], c[TE]).astype(float)
    for model, alg in models.items():
        z = alg.transform(x)
        t, a, h = z[TE].transpose(1, 0, 2)
        clean = cosine_gap(t, a)
        val = cosine_gap(z[VA, 0], z[VA, 1])
        threshold95 = float(np.quantile(val, 0.95, method="higher"))
        rec = outputs[model] = dict(
            threshold=threshold95, fp=int(sum(clean > threshold95)), results={}
        )
        for condition, groups in [
            ("site", c[TE]),
            ("site_class", np.char.add(c[TE], y[TE].astype(str))),
        ]:
            indices = np.stack(list(wrong_pairs(groups)))
            for kind, other in [("adc", a), ("hbv", h)]:
                bad = np.array([cosine_gap(t, other[j]) for j in indices])
                normal = cosine_gap(t, other)
                name = condition + "_" + kind
                rec["results"][name] = qc_stats(
                    normal, bad, weights, threshold95 if kind == "adc" else None
                )
                saved[model + name] = bad
            normal = (clean + cosine_gap(t, h) + cosine_gap(a, h)) / 3
            bad = np.stack(
                [
                    (cosine_gap(t, a[j]) + cosine_gap(t, h[j]) + cosine_gap(a[j], h[j])) / 3
                    for j in indices
                ]
            )
            rec["results"][condition + "_both"] = qc_stats(normal, bad, weights, None)
        for key, v in noise.items():
            inp = x[TE].copy()
            inp[:, 1] = v
            bad = cosine_gap(t, alg.transform(inp)[:, 1])[None]
            rec["results"][key] = qc_stats(clean, bad, weights, threshold95)
            saved[model + key] = bad
        saved[model + "_clean"] = clean
    np.savez_compressed(OUT / "qc.npz", **saved)
    return outputs


def qc_stats(normal, bad, w, cut):
    diff = bad[:, :, None] - normal[None, None, :]
    wins = (0.5 + 0.5 * np.sign(diff)).mean(0)
    auc = ((w @ wins) * w).sum(1) / len(normal) ** 2
    assert np.isclose(
        auc[0],
        np.mean([roc_auc_score(np.repeat([0, 1], len(normal)), np.r_[normal, row]) for row in bad]),
    )
    return dict(
        auc=ci(auc),
        detected=float((bad > cut).mean()) if cut is not None else None,
        paired_increase=float((bad > normal).mean()),
        repeats=len(bad),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--tree", type=Path, required=True)
    parser.add_argument("--part", choices=["all", "clinical", "qc", "learning"], default="all")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    cases, x, levels, noise, y, c, grade = data()
    if args.part in ["all", "learning"]:
        save("learning", label_efficiency(x, y, c))
    if args.part == "learning":
        return
    s, alg, raw = signals(x, levels, y, TR, TE)
    val, _, _ = signals(x, levels, y, TR, VA)
    with np.load(Path("outputs/picai_preservation/fixed.npz")) as prior:
        np.testing.assert_allclose(s["score"], prior["ensemble_5"][0], atol=1e-8)
    if args.part in ["all", "clinical"]:
        vol = volume_flags(cases[TE], y[TE], args.labels, args.tree)
        small = (vol > 0) & (vol < 0.5)
        oof = crossfit(x, levels, y)
        ancillary(oof, s, y)
        np.savez_compressed(OUT / "clinical.npz", **s, y=y[TE], c=c[TE], grade=grade, volume=vol)
        report = dict(
            seed=SEED,
            protocol_sha256=hashlib.sha256(PROTOCOL.read_bytes()).hexdigest(),
            n=len(TE),
            positive=int(y[TE].sum()),
            high=int(sum(grade >= 3)),
            small=int(small.sum()),
        )
        for model in ["score", "t2", "adc"]:
            for target in [80, 70, 90, 95, 0] if model == "score" else [80]:
                cut = threshold(y[VA], val[model], target / 100) if target else 0.5
                report[f"{model}_{target}"] = review(
                    s, y[TE], c[TE], grade, small, cut, model == "score" and target == 80, model
                )
                if target == 80 and model == "score":
                    report["localization"] = localization(cases[TE], y[TE], grade, small, s, cut)
                    report["by_center"] = {}
                    for site in np.unique(c):
                        keep = c[TE] == site
                        report["by_center"][site] = review(
                            {k: v[keep] for k, v in s.items()},
                            y[TE][keep],
                            c[TE][keep],
                            grade[keep],
                            small[keep],
                            cut,
                        )
        save("clinical", report)
        print("clinical OK", flush=True)
    if args.part in ["all", "qc"]:
        big = Alignment("GPA", seed=SEED).fit(x[TR])
        save("qc", audit_qc(x, y, c, noise, {"raw": raw, "gpa16": alg, "gpa384": big}))
        print("QC OK", flush=True)


if __name__ == "__main__":
    with threadpool_limits(1):
        main()
