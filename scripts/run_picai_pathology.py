"""Patient-level PI-CAI ablations. See docs/picai_pathology_plan.md."""

import hashlib
import json
import platform
import time
from itertools import combinations
from pathlib import Path

import numpy as np
import sklearn
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from threadpoolctl import threadpool_limits
from torch import nn

from medicalprohrust.experiments.metrics import bootstrap_counts, weighted_rank_metrics
from scripts.article_analysis import base, ci, logistic
from scripts.pathology_hbv import OUT
from scripts.picai_lesion_gpa_extract import OUT as LOCAL
from scripts.run_picai_gpa_four_variants import aligned, project
from scripts.run_picai_robust_three_view_gpa import fit, initial_rotation

SEEDS = (13, 37, 73)
PLAN = Path("docs/picai_pathology_plan.md")
REF = Path("outputs/picai_gpa_four_variants/predictions.npz")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def hierarchy(z, train, last, weights):
    """Compose the second rotation with both rotations from the first stage."""
    pair = [m for m in range(3) if m != last]
    a = aligned(z[:, pair], train, (1, 1))
    diffuse = np.average(a, axis=1, weights=np.asarray(weights)[pair])
    stage = np.stack([z[:, last], diffuse], axis=1)
    r, _ = fit(stage[train], (1, 1), initial_rotation(stage[train]), np.inf)
    out = np.empty_like(z)
    out[:, last] = z[:, last] @ r[0]
    out[:, pair] = a @ r[1]
    return out


def join(z):
    mean = np.average(z, axis=1, weights=(2, 1, 1))
    dist = np.column_stack(
        [np.linalg.norm(z[:, i] - z[:, j], axis=1) for i, j in combinations(range(3), 2)]
    )
    return np.column_stack([mean, dist])


class Bag(nn.Module):
    def __init__(self, width, attention):
        super().__init__()
        self.head = nn.Linear(width, 1)
        self.pool = (
            nn.Sequential(nn.Linear(width, 16), nn.Tanh(), nn.Linear(16, 1, bias=False))
            if attention
            else None
        )

    def forward(self, x):
        avg = x.mean(1) if self.pool is None else (self.pool(x).softmax(1) * x).sum(1)
        return self.head(avg).flatten()


def mil(x, y, train, test, attention=True):
    source = x[train]
    v = torch.tensor(
        (x - source.mean((0, 1))) / np.maximum(source.std((0, 1)), 1e-8), dtype=torch.float32
    )
    a, b = v[train], v[test]
    target = torch.tensor(y[train], dtype=torch.float32)
    runs, patches = [], []
    for seed in SEEDS:
        torch.manual_seed(seed)
        model = Bag(a.size(-1), attention)
        optim = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.01)
        for _ in range(50):
            optim.zero_grad()
            loss = nn.functional.binary_cross_entropy_with_logits(model(a), target)
            loss.backward()
            optim.step()
        with torch.no_grad():
            runs.append(model(b).sigmoid().numpy())
            patches.append(model.head(b).squeeze(-1).numpy())
    return np.stack(runs), np.mean(patches, axis=0)


def fold(x, patch, y, train, test, decoder):
    scores = {}
    runs, instances = {}, {}
    n = len(x)

    def predict(f):
        return logistic(0.01).fit(f[train], y[train]).predict_proba(f[test])[:, 1]

    def bag(f):
        return f.reshape(n, 52, -1)

    def linear(f):
        return predict(bag(f).mean(1))

    def attention(name, f, use=True):
        runs[name], instances[name] = mil(bag(f), y, train, test, use)
        scores[name] = runs[name].mean(0, dtype=float)

    for prefix, data, mask in [
        ("global", x, train),
        ("local", patch.reshape(-1, 3, 384), train.repeat(52)),
    ]:
        z = project(data, mask)
        head = predict if prefix == "global" else linear
        scores[prefix + "_concat"] = head(z.reshape(len(z), -1))
        single = []
        for i, name in enumerate(("T2", "ADC", "HBV")):
            p = head(z[:, i])
            single.append(p)
            scores[prefix + "_" + name] = p
        scores[prefix + "_ensemble"] = np.mean(single, 0)
        for tag, w in [("111", (1, 1, 1)), ("211", (2, 1, 1))]:
            flat = aligned(z, mask, w)
            scores[f"{prefix}_flat_{tag}"] = head(np.average(flat, axis=1, weights=w))
            for last, name in enumerate(("T2", "ADC", "HBV")):
                h = hierarchy(z, mask, last, w)
                scores[f"{prefix}_{tag}_last_{name}"] = head(np.average(h, axis=1, weights=w))
                if tag == "211" and last == 0:
                    main = h
    pair = aligned(z[:, :2], mask, (1, 1)).mean(1)
    scores["pair"] = linear(pair)
    scores["pair_concat"] = linear(z[:, :2])
    scores["pair_ensemble"] = np.mean(single[:2], 0)
    full = join(main)
    scores["hier_dist_lr"] = linear(full)
    attention("full", full)
    attention("uniform", full, False)
    attention("concat_mil", z)
    attention("raw_mil", join(z))
    attention("flat_mil", join(flat))
    attention("hier_mil", full[:, :16])
    attention("dist_mil", full[:, 16:])
    attention("pair_mil", pair)
    rng = np.random.default_rng(13122026)
    shuffled = z.copy()
    for patient in shuffled.reshape(n, 52, 3, 16):
        patient[:, 2] = patient[rng.permutation(52), 2]
    attention("shuffle_mil", join(hierarchy(shuffled, mask, 0, (2, 1, 1))))
    for i, name in enumerate(("T2", "ADC", "HBV")):
        scores["decoder_" + name] = decoder[test, i]
    scores["decoder_pair"] = decoder[test, :2].mean(1)
    scores["decoder_all"] = decoder[test].mean(1)
    return scores, runs, instances


def load_inputs(rows):
    patch = np.empty((len(rows), 52, 3, 384), dtype=np.float32)
    distances = []
    scores = []
    hashes = []
    for i, r in enumerate(rows):
        name = r["case"] + ".npz"
        a, b = LOCAL / "pairs" / name, OUT / "tokens" / name
        with np.load(a) as f, np.load(b) as h:
            patch[i, :, :2] = f["features"]
            patch[i, :, 2] = h["h"]
            scores.append(np.vstack([f["scores"], h["scores"]]))
            distances.append(np.stack([f["distances"], h["dist"]]))
            hashes.append([digest(a), digest(b), *h["hashes"].tolist()])
    assert all(len(set(col)) == len(rows) for col in zip(*hashes, strict=True))
    assert len({hashlib.sha256(v.tobytes()).digest() for v in patch}) == len(rows)
    assert np.isfinite(patch).all() and np.isfinite(scores).all() and np.isfinite(distances).all()
    return patch, np.sort(scores, axis=2)[:, :, -2:].mean(2), np.array(distances), hashes


def metrics(y, site, preds):
    values = []
    for i, center in enumerate(np.unique(site)):
        idx = site == center
        truth = y[idx]
        counts = np.vstack(
            [np.ones(idx.sum(), int), bootstrap_counts(truth, site[idx], 5000, 198427 + i)]
        )
        result = {}
        for name, p in preds.items():
            score = p[idx]
            auc, ap = weighted_rank_metrics(truth, score, counts)
            np.testing.assert_allclose(
                [auc[0], ap[0]],
                [roc_auc_score(truth, score), average_precision_score(truth, score)],
            )
            other = (
                []
                if name.startswith("decoder")
                else [
                    np.mean((score - truth) ** 2),
                    np.mean(score[truth == 1] >= 0.5),
                    np.mean(score[truth == 0] < 0.5),
                ]
            )
            result[name] = (auc, ap, other)
        values.append(result)
    summary = {}
    aucs = {}
    for name in preds:
        aucs[name] = np.mean([r[name][0] for r in values], 0)
        summary[name] = dict(
            auc=ci(aucs[name]),
            ap=ci(np.mean([r[name][1] for r in values], 0)),
            centers=[float(r[name][0][0]) for r in values],
            operating=np.mean([r[name][2] for r in values], 0).tolist(),
        )
    pairs = [("full", k) for k in preds if k != "full"]
    pairs.extend(
        [
            ("local_211_last_T2", k)
            for k in ("global_211_last_T2", "pair", "local_concat", "local_ensemble")
        ]
    )
    pairs.extend(
        [
            ("pair", "pair_concat"),
            ("pair", "pair_ensemble"),
            ("hier_mil", "pair_mil"),
            ("hier_dist_lr", "local_211_last_T2"),
        ]
    )
    for pre in ("local", "global"):
        for tag in ("111", "211"):
            pairs.extend(
                [
                    (f"{pre}_{tag}_last_T2", f"{pre}_{k}")
                    for k in (f"{tag}_last_HBV", f"{tag}_last_ADC", f"flat_{tag}")
                ]
            )
    return summary, {a + " vs " + b: ci(aucs[a] - aucs[b]) for a, b in pairs}


def main():
    start = time.monotonic()
    torch.set_num_threads(1)
    rows, x, y, site = base()
    ids = np.array([r["patient"] for r in rows])
    dev = np.array([r["split"] == "train" for r in rows])
    assert len(set(ids)) == 475 and dev.sum() == 180 and y[~dev].sum() == 90
    patch, dec, dist, hashes = load_inputs(rows)
    pred, runs, details = {}, {}, {}
    with np.load(REF) as prior, threadpool_limits(1):
        for center in np.unique(site):
            train = dev & (site != center)
            test = ~dev & (site == center)
            idx = site[~dev] == center
            np.testing.assert_array_equal(prior[center + "_ids"], ids[test])
            np.testing.assert_array_equal(prior[center + "_source_ids"], ids[train])
            scores, seeds, instances = fold(x, patch, y, train, test, dec)
            for name, key in [
                ("global_211_last_T2", "hierarchy"),
                ("global_ensemble", "ensemble"),
                ("pair", "local_mean"),
            ]:
                ref = prior[center + "_" + key]
                if name == "pair":
                    ref = 1 / (1 + np.exp(-ref))
                np.testing.assert_allclose(scores[name], ref, atol=2e-6, rtol=0)
            for name, p in scores.items():
                pred.setdefault(name, np.full(295, np.nan))[idx] = p
            for name, v in seeds.items():
                runs.setdefault(name, np.full((3, 295), np.nan))[:, idx] = v
            details[center] = [int(train.sum()), int(test.sum()), int(y[test].sum())]
            np.savez_compressed(
                OUT / f"{center}.npz",
                ids=ids[test],
                source=ids[train],
                y=y[test],
                **scores,
                **{"patch_" + k: v for k, v in instances.items()},
                **{"seed_" + k: v for k, v in seeds.items()},
            )
            print(center, "verified", flush=True)
    assert all(np.isfinite(v).all() and v.min() >= 0 and v.max() <= 1 for v in pred.values())
    np.savez_compressed(OUT / "predictions.npz", ids=ids[~dev], site=site[~dev], y=y[~dev], **pred)
    summary, delta = metrics(y[~dev], site[~dev], pred)
    for name, v in runs.items():
        summary[name]["seeds"] = [
            float(
                np.mean(
                    [roc_auc_score(y[~dev][site[~dev] == c], p[site[~dev] == c]) for c in details]
                )
            )
            for p in v
        ]
    sources = [
        PLAN,
        REF,
        Path(__file__),
        Path("scripts/pathology_tokens.py"),
        Path("scripts/pathology_hbv.py"),
        Path("scripts/picai_lesion_gpa_extract.py"),
        Path("scripts/run_picai_robust_three_view_gpa.py"),
        Path("medicalprohrust/experiments/alignment.py"),
        *Path("data/models/provicnet").glob("*.pth"),
    ]
    report = dict(
        summary=summary,
        delta=delta,
        counts=details,
        seed_order=SEEDS,
        dist_mm=np.quantile(dist[~dev], [0.5, 0.95, 1], axis=(0, 2)).T.tolist(),
        versions=[
            platform.python_version(),
            torch.__version__,
            sklearn.__version__,
            np.__version__,
        ],
        seconds=time.monotonic() - start,
        files={str(p): digest(p) for p in sources},
        global_sha256=hashlib.sha256(x.tobytes()).hexdigest(),
    )
    (OUT / "inputs.json").write_text(json.dumps(dict(zip(ids.tolist(), hashes, strict=True))))
    (OUT / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    print(delta["full vs concat_mil"])


if __name__ == "__main__":
    main()
