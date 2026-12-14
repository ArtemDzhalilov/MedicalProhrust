"""Full-dimensional fusion and within-center paired retrieval."""

import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import Ridge
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits

from medicalprohrust.experiments.alignment import Alignment
from medicalprohrust.experiments.metrics import bootstrap_counts
from scripts.article_analysis import ci, ranks
from scripts.run_picai_adc_level_head import slice_heads
from scripts.run_picai_level_replication import OUT, panel

PROTOCOL = Path("docs/picai_level_dimensions.md")


def evaluate(extra):
    rows, x, y, site, levels, _ = panel(extra)
    dev = np.arange(len(y)) < 180
    paired = np.stack([np.broadcast_to(x[:, 0, None], levels.shape), levels], axis=2).reshape(
        -1, 2, 384
    )
    estimates, details, stored = {}, {}, {}
    for index, center in enumerate(np.unique(site)):
        source = dev & (site != center)
        test = ~dev & (site == center)
        aligned = (
            Alignment("PW").fit(x[source]).transform(paired).astype(float).reshape(-1, 5, 2, 384)
        )
        raw = Alignment("RAW").fit(x[source]).transform(paired).astype(float).reshape(-1, 5, 2, 384)
        counts = bootstrap_counts(y[test], site[test], 5000, 7265 + index)
        draws = np.vstack([np.ones(test.sum(), dtype=int), counts])
        stats = {}
        for name, values in (
            ("pa", aligned.mean(2)),
            ("raw", raw.mean(2)),
            ("concat", raw.reshape(len(x), 5, 768)),
        ):
            means, top = slice_heads(values, y, source, test)
            for head, p in (("mean", means), ("top2", top)):
                key = name + "_" + head
                stored[center + "_" + key] = p
                stats[key] = ranks(y[test], p, draws)
        t, a = raw.mean(1).transpose(1, 0, 2)
        ridge = Ridge(alpha=1).fit(a[source], t[source])
        for method, queries, gallery in (
            ("raw", t[test], a[test]),
            ("pa", aligned[test, :, 0].mean(1), aligned[test, :, 1].mean(1)),
            ("ridge", t[test], ridge.predict(a[test])),
        ):
            similarity = normalize(queries) @ normalize(gallery).T
            order = np.argsort(-similarity, axis=1, kind="stable")
            rank = np.argmax(order == np.arange(len(order))[:, None], axis=1) + 1
            stored[center + "_" + method + "_rank"] = rank
            for k in (1, 5):
                stats[f"{method}_hit{k}"] = draws @ (rank <= k).astype(float) / len(rank)
        stored[center + "_ids"] = np.array([r["patient"] for r in rows])[test]
        stored[center + "_y"] = y[test]
        estimates[center] = stats
        details[center] = {k: float(v[0]) for k, v in stats.items()}
    macro = {k: np.mean([s[k] for s in estimates.values()], axis=0) for k in stats}
    deltas = {
        f"pa_minus_{method}_{key}": ci(macro["pa_" + key] - macro[method + "_" + key])
        for method in ("raw", "ridge", "concat")
        for key in (("mean", "top2") if method == "concat" else ("hit1", "hit5"))
    }
    np.savez_compressed(OUT / ("dim_extra.npz" if extra else "dim_base.npz"), **stored)
    return dict(centers=details, estimates={k: ci(v) for k, v in macro.items()}, delta=deltas)


if __name__ == "__main__":
    torch.set_num_threads(1)
    with threadpool_limits(2):
        report = dict(protocol_sha256=hashlib.sha256(PROTOCOL.read_bytes()).hexdigest())
        report["base"] = evaluate(False)
        report["extra"] = evaluate(True)
        (OUT / "dimensions.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + chr(10)
        )
