import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from scripts.shift_missing import CENTERS, OUT, SEED, SETS, csv, prob, threadpool_limits


def bootstrap(y, scores, seed):
    rng = np.random.default_rng(seed)
    pos, neg = scores[:, y == 1], scores[:, y == 0]

    def counts(n):
        return rng.multinomial(n, np.full(n, 1 / n), size=5000) / n

    p, n = counts(pos.shape[1]), counts(neg.shape[1])
    out = []
    for a, b in zip(pos, neg):
        m = (a[:, None] > b).astype(float) + 0.5 * (a[:, None] == b)
        out.append(np.r_[m.mean(), ((p @ m) * n).sum(1)])
    return np.array(out)


def table(file, arr):
    with open(OUT / (file + ".csv"), "w") as f:
        writer = csv.writer(f)
        writer.writerow(["method", *CENTERS, "mean", "low", "high"])
        for key, a in arr.items():
            score = a.mean(0)
            writer.writerow(
                [
                    key,
                    *np.round(np.r_[a[:, 0], score[0], np.quantile(score[1:], [0.025, 0.975])], 6),
                ]
            )


def main():
    data = dict(np.load(OUT / "scores.npz"))
    y, site, fold = [data.pop(k) for k in ("y", "site", "split")]
    scores = np.stack(list(data.values()))
    stat = []
    for i, c in enumerate(CENTERS):
        t = site == c
        # These models never use target training data, so predictions share one scale.
        stat.append(
            bootstrap(
                y[t],
                scores[
                    [
                        k
                        for k, name in enumerate(data)
                        if name.split("_")[0]
                        in (
                            "zero",
                            "separate",
                            "drop",
                            "kd",
                            "ridge",
                            "mlp",
                            "pair",
                            "gpa",
                            "cca",
                            "remove",
                        )
                    ]
                ][:, t],
                SEED + i,
            )
        )
    raw = dict(
        zip(
            [
                name
                for name in data
                if name.split("_")[0]
                in (
                    "zero",
                    "separate",
                    "drop",
                    "kd",
                    "ridge",
                    "mlp",
                    "pair",
                    "gpa",
                    "cca",
                    "remove",
                )
            ],
            np.stack(stat, 1),
            strict=True,
        )
    )
    for k in ["zero", "separate", "drop", "kd", "ridge", "mlp", "pair", "gpa", "cca", "remove"]:
        raw[k + "_avg"] = np.mean([raw[k + "_" + s] for s in SETS[1:]], 0)
    for k in ["drop", "kd", "ridge", "mlp", "pair", "gpa", "cca", "remove", "separate"]:
        ref = "separate" if k in ("drop", "kd") else "zero"
        for s in SETS[1:] + ["avg"]:
            raw[k + "-" + ref + "_" + s] = raw[k + "_" + s] - raw[ref + "_" + s]
    table("methods", raw)
    names = [
        k
        for k in data
        if k.split("_")[0]
        in ("zero", "mixed", "coral", "add5", "add10", "add25", "add50", "add100")
    ]
    mat = np.stack([data[k] for k in names])
    stat = []
    for i, c in enumerate(CENTERS):
        parts = []
        for j in range(5):
            t = (site == c) & (fold == j)
            assert len(np.unique(y[t])) == 2
            arr = bootstrap(y[t], mat[:, t], SEED + 100 + 5 * i + j)
            np.testing.assert_allclose(arr[:, 0], [roc_auc_score(y[t], v[t]) for v in mat])
            parts.append(arr)
        stat.append(np.mean(parts, 0))
    d = dict(zip(names, np.stack(stat, 1), strict=True))
    for k in ["zero", "mixed", "coral", "add5", "add10", "add25", "add50", "add100"]:
        d[k + "_avg"] = np.mean([d[k + "_" + s] for s in SETS[1:]], 0)
        for s in SETS + ["avg"]:
            d[k + "-zero_" + s] = d[k + "_" + s] - d["zero_" + s]
            d[k + "_loss_" + s] = d[k + "_TAH"] - d[k + "_" + s]
            d["interaction_" + k + "_" + s] = d["zero_loss_" + s] - d[k + "_loss_" + s]
    table("design", d)
    e = []
    for name in ["random", "dino", "provi"]:
        a = np.load(OUT / (name + ".npz"))
        x = a["x"].astype(float)
        if e:
            assert np.array_equal(site, a["site"]) and np.array_equal(y, a["y"])
        site, y = a["site"], a["y"]
        q = np.zeros(len(y))
        for c in CENTERS:
            t = site == c
            z = StandardScaler().fit(x[~t]).transform(x)
            q[t] = prob(z[~t], y[~t], z[t])
        e.append(q)
    z = np.stack(
        [
            bootstrap(y[site == c], np.stack(e)[:, site == c], SEED + i)
            for i, c in enumerate(CENTERS)
        ],
        1,
    )
    table(
        "encoders",
        dict(
            random=z[0],
            dino=z[1],
            provi=z[2],
            provi_dino=z[2] - z[1],
            provi_random=z[2] - z[0],
            dino_random=z[1] - z[0],
        ),
    )


if __name__ == "__main__":
    with threadpool_limits(1):
        main()
