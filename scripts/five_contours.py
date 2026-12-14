"""Independent contour audit only after the classification outputs are saved."""

import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

from scripts.local_lesion_targets import PAIRS
from scripts.run_five_hypotheses import OUT, bootstrap_counts, ci, cohort, digest
from scripts.run_picai_task_aware_contours import OUT as COORDS
from scripts.run_picai_task_aware_contours import contour


def main():
    frozen = OUT / "core_old.npz"
    sha = digest(frozen)
    tree = json.loads(Path("/tmp/picai-labels-pinned.json").read_text())
    hashes = {e["path"]: e["sha"] for e in tree["tree"] if e["type"] == "blob"}
    _, cases, ids, _, _ = cohort()
    rows = []
    with np.load(frozen) as f:
        np.testing.assert_array_equal(ids[180:475], f["ids"])
        for idx in np.flatnonzero(f["y"]):
            k = cases[180 + idx] + ".npz"
            with np.load(PAIRS / "pairs" / k) as raw:
                keep = np.sort(np.unique(raw["features"], axis=0, return_index=True)[1])
            with np.load(COORDS / "scores" / k) as coords:
                assert len(keep) == len(coords["coords"])
                valid, hit = contour(
                    k[:-4], coords["coords"], Path("/tmp/picai-labels-audit"), hashes
                )
                maps = {key: f[key][idx, keep] for key in f.files if key.startswith("map_")}
                maps["decoder"] = coords["decoder"]
                r = dict(
                    site=f["site"][idx], top={key: int(hit[p.argmax()]) for key, p in maps.items()}
                )
                if len(np.unique(hit[valid])) == 2:
                    r["auc"] = {key: roc_auc_score(hit[valid], p[valid]) for key, p in maps.items()}
                rows.append(r)
    assert len(rows) == 90
    kept = [r for r in rows if "auc" in r]
    counts = np.vstack(
        [
            np.ones(len(kept)),
            bootstrap_counts(
                np.zeros(len(kept)), np.array([r["site"] for r in kept]), 5000, 198431
            ),
        ]
    )
    est = {k: counts @ np.array([r["auc"][k] for r in kept]) / len(kept) for k in maps}
    result = dict(
        n=len(kept),
        sha=sha,
        top={k: sum(r["top"][k] for r in rows) for k in maps},
        auc={k: ci(v) for k, v in est.items()},
        delta=ci(est["map_recon"] - est["map_unaligned_recon"]),
    )
    (OUT / "contours.json").write_text(json.dumps(result, indent=2))
    print(result)


if __name__ == "__main__":
    main()
