"""Evaluate saved instance logits only after patient predictions have been frozen."""

import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

from scripts.run_picai_pathology import LOCAL, OUT, base, bootstrap_counts, ci, digest
from scripts.run_picai_task_aware_contours import OUT as COORDS
from scripts.run_picai_task_aware_contours import contour


def main():
    frozen = {p.name: digest(p) for p in OUT.glob("*.npz")}
    assert "predictions.npz" in frozen and (OUT / "report.json").is_file()
    tree = json.loads(Path("/tmp/picai-labels-pinned.json").read_text())
    hashes = {e["path"]: e["sha"] for e in tree["tree"] if e["type"] == "blob"}
    rows, _, y, site = base()
    names = ["full", "concat_mil", "hier_mil", "decoder_pair"]
    records = []
    for c in np.unique(site):
        with np.load(OUT / f"{c}.npz") as f:
            for i in np.flatnonzero((site == c) & (y == 1) & (np.arange(len(y)) >= 180)):
                k = rows[i]["case"] + ".npz"
                idx = np.flatnonzero(f["ids"] == rows[i]["patient"]).item()
                with np.load(LOCAL / "pairs" / k) as raw:
                    keep = np.sort(np.unique(raw["features"], axis=0, return_index=True)[1])
                with np.load(COORDS / "scores" / k) as coords:
                    assert len(keep) == len(coords["coords"])
                    valid, hit = contour(
                        rows[i]["case"], coords["coords"], Path("/tmp/picai-labels-audit"), hashes
                    )
                    scores = [f["patch_" + n][idx, keep] for n in names[:-1]] + [coords["decoder"]]
                    assert valid.any()
                    r = dict(
                        center=c,
                        patient=rows[i]["patient"],
                        inside=int(hit.sum()),
                        top1=[int(hit[v.argmax()]) for v in scores],
                    )
                    if len(np.unique(hit[valid])) == 2:
                        r["auc"] = [roc_auc_score(hit[valid], v[valid]) for v in scores]
                    records.append(r)
    assert len(records) == 90
    report = dict(
        frozen=frozen,
        version=tree["sha"],
        hits=np.sum([r["top1"] for r in records], 0).tolist(),
        order=names,
    )
    for metric in ("auc", "top1"):
        group = [r for r in records if metric in r]
        site = np.array([r["center"] for r in group])
        counts = np.vstack(
            [np.ones(len(group)), bootstrap_counts(np.zeros(len(group)), site, 5000, 198430)]
        )
        values = counts @ np.stack([r[metric] for r in group]) / len(group)
        report[metric] = dict(
            n=len(group),
            scores={k: ci(v) for k, v in zip(names, values.T, strict=True)},
            delta={
                k: ci(values[:, 0] - v) for k, v in zip(names, values.T, strict=True) if k != "full"
            },
        )
    (OUT / "contour_patients.json").write_text(json.dumps(records))
    (OUT / "contours.json").write_text(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
