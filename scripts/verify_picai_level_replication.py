"""Recompute reported patient AUROCs and search rates from stored scores."""

import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

ROOT = Path("outputs/picai_level_replication")


def main():
    report = json.loads((ROOT / "report.json").read_text())
    dim = json.loads((ROOT / "dimensions.json").read_text())
    full = json.loads((ROOT / "full_head.json").read_text())
    for name, r in (("replication", report), ("dimensions", dim)):
        path = Path(f"docs/picai_level_{name}.md")
        assert hashlib.sha256(path.read_bytes()).hexdigest() == r["protocol_sha256"]
    assert (
        full["protocol"]
        == hashlib.sha256(Path("docs/picai_full_head_protocol.md").read_bytes()).hexdigest()
    )
    seen = set()
    for block, expected in (("base", 295), ("extra", 235)):
        with np.load(ROOT / f"{block}.npz") as f, np.load(ROOT / f"dim_{block}.npz") as d:
            n = 0
            for site, entry in report[block]["centers"].items():
                ids = f[site + "_ids"]
                y = f[site + "_y"]
                np.testing.assert_array_equal(ids, d[site + "_ids"])
                np.testing.assert_array_equal(y, d[site + "_y"])
                assert not seen.intersection(ids) and len(ids) == len(set(ids)) == entry["n"]
                seen.update(ids)
                n += len(ids)
                for k, v in entry["auc"].items():
                    assert np.isclose(roc_auc_score(y, f[site + "_" + k]), v)
                for k, v in dim[block]["centers"][site].items():
                    if "_hit" in k:
                        name, limit = k.split("_hit")
                        value = np.mean(d[site + "_" + name + "_rank"] <= int(limit))
                    else:
                        value = roc_auc_score(y, d[site + "_" + k])
                    assert np.isclose(value, v)
            assert n == expected == full[block]["n"]
    print("Verified 530 distinct test patients, protocol hashes, AUROCs and retrieval rates.")


if __name__ == "__main__":
    main()
