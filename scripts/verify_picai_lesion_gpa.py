"""Audit subject separation, frozen scores, pooling and macro-AUROC."""

import hashlib
import json

import numpy as np
from sklearn.metrics import roc_auc_score

from scripts.run_picai_lesion_gpa import OUT, PROTOCOL, panel


def main():
    report = json.loads((OUT / "report.json").read_text())
    assert report["protocol_sha256"] == hashlib.sha256(PROTOCOL.read_bytes()).hexdigest()
    seen = set()
    for block in ("base", "extra"):
        rows, _, y, site, _, _ = panel(block == "extra")
        ids = np.array([r["patient"] for r in rows])
        dev = np.arange(len(y)) < 180
        result = report[block]
        stats = {k: [] for k in result["auroc"]}
        with np.load(OUT / f"{block}.npz") as f:
            for center in np.unique(site):
                source = dev & (site != center)
                test = ~dev & (site == center)
                np.testing.assert_array_equal(f[center + "_source"], ids[source])
                np.testing.assert_array_equal(f[center + "_test"], ids[test])
                np.testing.assert_array_equal(f[center + "_label"], y[test])
                assert not seen.intersection(ids[test]) and not set(ids[dev]).intersection(
                    ids[test]
                )
                seen.update(ids[test])
                for name in stats:
                    score = f[center + "_" + name]
                    assert np.isfinite(score).all() and np.all((0 <= score) & (score <= 1))
                    if name.startswith("blend_"):
                        local = f[center + "_" + name.removeprefix("blend_")]
                        np.testing.assert_allclose(
                            score, 0.75 * f[center + "_decoder"] + 0.25 * local
                        )
                    stats[name].append(roc_auc_score(y[test], score))
        for name, est in stats.items():
            assert np.isclose(np.mean(est), result["auroc"][name][0])
        for name, interval in result["delta"].items():
            first, second = name.split("_minus_")
            assert np.isclose(np.mean(stats[first]) - np.mean(stats[second]), interval[0])
    assert len(seen) == 530
    print(
        "Verified 530 distinct test patients, source centers, blends and paired AUROC differences."
    )


if __name__ == "__main__":
    main()
