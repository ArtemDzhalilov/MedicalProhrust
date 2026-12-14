"""Audit scores and compare training sizes and a fixed two-head average."""

import json

import numpy as np

from scripts.run_local_lesion_probe import OUT, report

results = {}
for group in ("old", "augmented"):
    scores = {}
    with np.load(OUT / (group + ".npz")) as ref:
        ids, site, y = ref["ids"], ref["site"], ref["y"]
    for folder, prefix in [(OUT, "base"), (OUT / "long", "long"), (OUT / "extended", "more")]:
        with np.load(folder / (group + ".npz")) as f:
            for k, v in [("ids", ids), ("site", site), ("y", y)]:
                np.testing.assert_array_equal(f[k], v)
            for k in f.files:
                if k not in ("ids", "site", "y"):
                    scores[prefix + "_" + k] = f[k]
    for v in ("gpa", "raw"):
        scores[v + "_blend"] = (
            scores["more_" + v + "384_moments"] + scores["more_" + v + "384_lesion"]
        ) / 2
    table = report(scores, site, y)
    for k, p in scores.items():
        for j, c in enumerate(np.unique(site)):
            d = p[(site == c) & (y == 1), None] - p[(site == c) & (y == 0)][None, :]
            np.testing.assert_allclose(
                (d > 0).mean() + 0.5 * (d == 0).mean(), table["summary"][k]["centers"][j]
            )
    results[group] = table
    print(group)
    for k, ref in [
        ("more_expanded_mil", "base_concat_mil"),
        ("more_gpa384_moments", "long_gpa384_moments"),
        ("more_gpa16_patient", "base_gpa16_patient"),
        ("gpa_blend", "more_expanded_mil"),
        ("gpa_blend", "raw_blend"),
        ("gpa_blend", "more_gpa384_moments"),
    ]:
        print(k, ref, np.round([table["summary"][k]["auc"][0], *table["delta"][k][ref]], 4))
(OUT / "analysis.json").write_text(json.dumps(results, indent=2, allow_nan=False))
