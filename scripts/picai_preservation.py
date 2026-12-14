"""PI-CAI only. Run from repository root after building the article feature caches."""

import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from scripts.article_analysis import ROOT, SEED, base, boot, ci, logistic, read
from scripts.article_volumes import cohort
from scripts.picai_levels_benchmark import LEVELS, OUT

DATA = Path("outputs")
BUDGETS = (10, 20, 50)
REPEATS = 20
MARGIN = 0.02


def read_features():
    rows, x, y, c = base()
    val = [r for r in cohort() if r["split"] == "val"]
    assert len(val) == 60
    rows += val
    assert len(set(r["patient"] for r in rows)) == 535
    cases = [r["case"] for r in rows]
    labels = np.array([int(r["label"]) for r in rows])
    centers = np.array([r["center"] for r in rows])
    assert np.array_equal(y, labels[:475]) and np.array_equal(c, centers[:475])

    def feature(path, key):
        with np.load(path) as a:
            return a[key]

    t = np.vstack(
        [
            x[:, 0],
            *[
                feature(
                    DATA / "picai_t2_operating_budget/validation_features" / f"{k}.npz", "features"
                )[1]
                for k in cases[475:]
            ],
        ]
    )
    adc = np.stack([feature(ROOT / "features" / f"{k}.npz", "clean") for k in cases]).astype(float)
    assert np.max(abs(adc[:475].mean(1) - x[:, 1])) < 1e-4
    noise = {
        key: np.stack([feature(ROOT / "features" / f"{k}.npz", key) for k in cases[180:475]])
        for key in ("noise", "blur", "shift", "lowres")
    }
    subset = {r["case"] for r in read(DATA / "picai_t2_triplet_holdout/holdout_cohort.csv")}
    swap = np.array([i for i, k in enumerate(cases) if k in subset])
    assert len(swap) == 196 and np.all((swap >= 180) & (swap < 475))
    ef = np.zeros((535, 1280))
    for i in np.r_[0:180, swap, 475:535]:
        ef[i] = feature(DATA / "picai_t2_encoder_swap/features" / f"{cases[i]}.npz", "efficient")
    return t, adc, noise, ef, swap, labels, centers, cases


def thresholds(y, p):
    pos = np.sort(p[y == 1])[::-1]
    return {str(k): float(pos[int(np.ceil(k * len(pos) / 100)) - 1]) for k in (90, 95)}


def head(x, y, tr):
    model = logistic(0.01).fit(x[tr], y[tr])
    return lambda v: model.predict_proba(v)[:, 1]


def scale(x, tr):
    return StandardScaler().fit(x[tr]).transform(x)


def paired_auc(y, p, b):
    # Average pair comparisons over adapter fits before resampling test patients.
    p = np.atleast_2d(p)
    pos, neg = y == 1, y == 0
    diff = p[:, pos, None] - p[:, None, neg]
    wins = ((diff > 0) + 0.5 * (diff == 0)).mean(0)
    result = ((b[:, pos] @ wins) * b[:, neg]).sum(1) / (pos.sum() * neg.sum())
    assert abs(result[0] - np.mean([roc_auc_score(y, v) for v in p])) < 1e-10
    return result


class Evaluation:
    def __init__(self, indices, y, c, seed=SEED):
        self.idx = indices
        self.y = y[indices]
        self.b = boot(self.y, c[indices]).astype(float) if seed == SEED else None
        if self.b is None:
            from medicalprohrust.experiments.metrics import bootstrap_counts

            self.b = np.vstack(
                [np.ones(len(indices)), bootstrap_counts(self.y, c[indices], 5000, seed)]
            )
        self.metrics = {}
        self.aucs = {}
        self.pred = {}
        self.refs = {}
        self.sens = {}

    def add(self, key, prob, reference, cut):
        p = np.atleast_2d(prob)
        ref = np.asarray(reference)
        assert p.shape[1:] == ref.shape == self.y.shape and np.isfinite(p).all()
        assert p.min() >= 0 and p.max() <= 1
        self.pred[key] = p
        self.pred[key + "_original"] = ref
        y = self.y
        auc = paired_auc(y, p, self.b)
        self.aucs[key] = auc
        if ref.tobytes() not in self.refs:
            self.refs[ref.tobytes()] = paired_auc(y, ref, self.b)
        orig = self.refs[ref.tobytes()]
        delta = ci(auc - orig)
        rec = self.metrics[key] = dict(
            auc=ci(auc),
            original=ci(orig),
            delta=delta,
            within_margin=bool(delta[1] > -MARGIN),
            mae=float(abs(p - ref).mean()),
            rho=float(np.mean([spearmanr(row, ref).statistic for row in p])),
            fits=len(p),
            auc_range=np.quantile([roc_auc_score(y, row) for row in p], [0, 1]).tolist(),
            operating={},
        )
        for name, value in cut.items():
            decisions = p >= value
            expected = ref >= value
            diff = decisions.mean(0) - expected
            ds = self.b @ (diff * y) / y.sum()
            self.sens[key, name] = ds
            rec["operating"][name] = dict(
                threshold=value,
                missed=float((~decisions[:, y == 1]).sum(1).mean()),
                false_alarms=float(decisions[:, y == 0].sum(1).mean()),
                original_missed=int(sum(~expected[y == 1])),
                original_false_alarms=int(sum(expected[y == 0])),
                sensitivity_change=ci(ds),
                newly_missed=float(np.mean(np.sum((~decisions) & expected & (y == 1), axis=1))),
                rescued=float(np.mean(np.sum(decisions & (~expected) & (y == 1), axis=1))),
                disagreement=float(np.mean(decisions != expected)),
            )

    def export(self, name):
        np.savez_compressed(OUT / (name + ".npz"), idx=self.idx, y=self.y, **self.pred)
        return dict(n=len(self.idx), positive=int(self.y.sum()), metrics=self.metrics)


def ridge(x, target, pairs, te):
    z = scale(x, pairs)
    fit = Ridge(alpha=x.shape[1], solver="cholesky").fit(z[pairs], target[pairs])
    return fit.predict(z[te]).clip(0, 1)


def draws(pool):
    rng = np.random.default_rng(SEED)
    assert len(pool) >= max(BUDGETS)
    return [rng.permutation(pool)[: max(BUDGETS)] for _ in range(REPEATS)]


def map_scores(x, source, model, scores, pairs, te):
    z = scale(x, pairs)

    def pcs(matrix):
        fit = PCA(8, svd_solver="full").fit(matrix[pairs])
        return fit, fit.transform(matrix)

    _, new = pcs(z)
    pca, old = pcs(source)
    u, _, vt = np.linalg.svd(new[pairs].T @ old[pairs], full_matrices=False)
    return {
        "procrustes": model(pca.inverse_transform(new[te] @ u @ vt)),
        "distill": ridge(x, scores, pairs, te),
    }


def adapt(ev, x, t, y, tr, val, pool, prefix):
    te = ev.idx
    assert not set(pool) & (set(tr) | set(te) | set(val))
    assert not set(tr) & (set(val) | set(te))
    src = scale(t, tr)
    model = head(src, y, tr)
    ref = model(src)
    cut = thresholds(y[val], ref[val])
    supervised = scale(x, tr)
    ev.add(prefix + "_supervised", head(supervised, y, tr)(supervised[te]), ref[te], cut)
    if x.shape[1] == t.shape[1]:
        ev.add(prefix + "_raw", model(supervised[te]), ref[te], cut)
    for k in BUDGETS:
        repeats = [map_scores(x, src, model, ref, order[:k], te) for order in draws(pool)]
        for method in repeats[0]:
            ev.add(f"{prefix}_{method}_{k}", np.stack([r[method] for r in repeats]), ref[te], cut)


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    t, levels, noise, efficient, swap, y, c, cases = read_features()
    a = levels.mean(1)
    tr, te, val = np.arange(180), np.arange(180, 475), np.arange(475, 535)
    assert [int(y[i].sum()) for i in (tr, te, val)] == [51, 90, 16]
    data = dict(
        seed=SEED,
        case_order_sha256=hashlib.sha256("\n".join(cases).encode()).hexdigest(),
        protocol_sha256=hashlib.sha256(Path("docs/picai_preservation.md").read_bytes()).hexdigest(),
    )
    ev = Evaluation(te, y, c)
    zt, za = scale(t, tr), scale(a, tr)
    tm, am = head(zt, y, tr), head(za, y, tr)
    joint = head(np.c_[zt, za], y, tr)
    pt, pa = tm(zt), am(za)
    ref = {"adc": pa, "ensemble": (pt + pa) / 2, "concat": joint(np.c_[zt, za])}

    def add(key, p, base):
        ev.add(key, p, base[te], thresholds(y[val], base[val]))

    def variants(key, z):
        pred = am(z)
        for name, p in [
            ("adc", pred),
            ("ensemble", (pt[te] + pred) / 2),
            ("concat", joint(np.c_[zt[te], z])),
        ]:
            add(name + "_" + key, p, ref[name])

    transform = StandardScaler().fit(a[tr])
    for n, ids in LEVELS.items():
        variants(str(n), transform.transform(levels[te][:, ids].mean(1)))
    for k, v in noise.items():
        variants(k, transform.transform(v))
    for missing in ("adc", "t2"):
        add("ensemble_missing_" + missing, (pt if missing == "adc" else pa)[te], ref["ensemble"])
        partial = np.c_[zt[te], za[te]]
        partial[:, slice(384, None) if missing == "adc" else slice(0, 384)] = 0
        add("concat_missing_" + missing, joint(partial), ref["concat"])
    pc = PCA(128, svd_solver="full").fit(za[tr])
    for d in (16, 32, 64, 128):
        basis = pc.components_[:d]
        recovered = (za[te] - pc.mean_) @ basis.T @ basis + pc.mean_
        add("pca_" + str(d), am(recovered), pa)
    add("fp16", am(za[te].astype(np.float16).astype(float)), pa)
    unit = np.max(abs(za[te]), axis=1, keepdims=True) / 127
    quant = np.rint(za[te] / unit).astype("int8")
    add("int8", am(quant * unit.astype("float32")), pa)
    data["fixed"] = ev.export("fixed")
    print("fixed ready", flush=True)
    order = np.random.default_rng(SEED).permutation(tr)
    train, pool = order[50:], order[:50]
    data["source_positive"] = int(y[train].sum())
    sub = Evaluation(swap, y, c)
    adapt(sub, efficient, t, y, train, val, pool, "encoder")
    data["swap"] = sub.export("swap")
    ev = Evaluation(te, y, c)
    adapt(ev, a, t, y, train, val, pool, "adc")
    t0, a0 = scale(t, train), scale(a, train)
    single = head(t0, y, train)(t0)
    original = (single + head(a0, y, train)(a0)) / 2
    add("fallback", single[te], original)
    for k in BUDGETS:
        for residual in [False, True]:
            baseline = single if residual else np.zeros(len(y))
            pred = []
            for idx in draws(pool):
                pairs = idx[:k]
                z = scale(t, pairs)
                model = Ridge(alpha=t.shape[1], solver="cholesky").fit(
                    z[pairs], (original - baseline)[pairs]
                )
                pred.append((model.predict(z[te]) + baseline[te]).clip(0, 1))
            add(("residual_" if residual else "score_") + str(k), np.array(pred), original)
    data["paired"] = ev.export("paired")
    print("paired ready", flush=True)
    centers = []
    weights = []
    for i, site in enumerate(np.unique(c)):
        test = te[c[te] == site]
        train = tr[c[tr] != site]
        calibration = val[c[val] != site]
        target = np.r_[tr[c[tr] == site], val[c[val] == site]]
        center = Evaluation(test, y, c, SEED + 1 + i)
        adapt(center, a, t, y, train, calibration, target, "local")
        # Source-only adapters may reuse source training images, never target images.
        src = scale(t, train)
        model = head(src, y, train)
        teacher = model(src)
        cut = thresholds(y[calibration], teacher[calibration])
        for k in BUDGETS:
            repeats = [map_scores(a, src, model, teacher, idx[:k], test) for idx in draws(train)]
            for method in repeats[0]:
                center.add(
                    f"source_{method}_{k}",
                    np.stack([r[method] for r in repeats]),
                    teacher[test],
                    cut,
                )
        data[site] = center.export(site)
        centers.append(center)
        weights.append(int(y[test].sum() * (len(test) - y[test].sum())))
        print(site, flush=True)
    data["centers"] = {}
    for k in centers[0].aucs:
        if k.startswith("local_") and k.split("_")[-1].isdigit():

            def average(key):
                return np.average([e.aucs[key] for e in centers], weights=weights, axis=0)

            local = average(k)
            source = average(k.replace("local", "source"))
            orig = np.average(
                [next(iter(e.refs.values())) for e in centers], weights=weights, axis=0
            )
            data["centers"][k] = dict(
                auc=ci(local),
                source=ci(source),
                reference=ci(orig),
                delta_source=ci(local - source),
                delta=ci(local - orig),
            )
    (OUT / "report.json").write_text(json.dumps(data, indent=2, allow_nan=False))


if __name__ == "__main__":
    with threadpool_limits(1):
        main()
