"""Evaluate saved predictions. Tumor masks are opened only in this stage."""

import hashlib
import json

import numpy as np
import SimpleITK as sitk
from scipy.spatial import cKDTree
from threadpoolctl import threadpool_limits

from scripts.article_analysis import boot, ci, read
from scripts.article_volumes import BASE
from scripts.picai_combined_fetch import OUT
from scripts.picai_discordance import TE, VA, data, take, threshold
from scripts.picai_second_features import FEATURES, MM, digest
from scripts.picai_second_train import CUT, arguments


def lesion(key, points, labels, hashes):
    root = labels / "csPCa_lesion_delineations/human_expert"
    for name in ["Pooch25", "resampled"]:
        file = root / name / (key + ".nii.gz")
        if not file.exists():
            continue
        b = file.read_bytes()
        assert (
            hashlib.sha1(f"blob {len(b)}\0".encode() + b).hexdigest()
            == hashes[str(file.relative_to(labels))]
        )
        im = sitk.ReadImage(str(file))
        a = sitk.GetArrayFromImage(im) >= (1 if name == "Pooch25" else 2)
        if not a.any():
            continue
        direction = np.array(im.GetDirection()).reshape(3, 3)
        origin = np.array(im.GetOrigin())
        spacing = np.array(im.GetSpacing())
        ref = (np.argwhere(a)[:, ::-1] * spacing) @ direction.T + origin
        vox = np.floor((points - origin) @ direction / spacing + 0.5).astype(int)[:, ::-1]
        valid = np.all((vox >= 0) & (vox < np.array(a.shape)), axis=1)
        inside = np.zeros(len(points), bool)
        inside[valid] = a[tuple(vox[valid].T)]
        return inside | (cKDTree(ref).query(points)[0] <= 3.000001), inside
    return None


def assess(scores, neg, out, c, y, cutoff):
    w = boot(y, c).astype(float)
    eligible = np.flatnonzero(neg)
    w = w[:, eligible]
    scopes = {}
    auto = neg & (scores["primary"] >= cutoff)
    for budget in [5, 10, 20, 30, "automatic"]:
        cap = (
            np.ceil(w.sum(1) * budget / 100)
            if isinstance(budget, int)
            else np.full(len(w), auto.sum())
        )
        cap = np.minimum(cap, w.sum(1))
        cap = cap if budget in [10, "automatic"] else cap[:1]
        wq = w[: len(cap)]
        reference = take(scores["score"][eligible], wq, cap)
        report = {}
        for name, value in scores.items():
            selected = take(value[eligible], wq, cap)
            result = {}
            for key, arr in out.items():
                k = arr[eligible].astype(float)
                v = selected @ k
                result[key] = dict(count=int(v[0]))
                if len(cap) > 1:
                    result[key]["vs_score"] = ci(v - reference @ k)
            if name == "primary" and budget == "automatic":
                assert int(sum(auto)) == int(cap[0]) and np.array_equal(
                    eligible[selected[0] > 0], np.flatnonzero(auto)
                )
            report[name] = result
        scopes[budget] = dict(review=int(cap[0]), methods=report)
    return dict(
        n=len(y),
        positive=int(y.sum()),
        false_alarms=int(sum(~neg & (y == 0))),
        negative=int(neg.sum()),
        all_missed={k: int(sum(v & neg)) for k, v in out.items()},
        queues=scopes,
    )


def panel(name, cases, scores, points, y, c, grade, labels, hashes, cutoff, cuts):
    hits = np.zeros((len(y), 2), bool)
    inside = hits.copy()
    have = np.zeros(len(y), bool)
    for i in np.flatnonzero(y):
        pair = lesion(cases[i], points[i], labels, hashes)
        if pair is not None:
            hits[i], inside[i] = pair
            have[i] = True
    neg = scores["score"] < CUT
    membership = {
        "case": y == 1,
        "high": grade >= 3,
        "with_mask": have,
        "local": hits[:, 0],
        "gpa": hits[:, 1],
        "gpa_strict": inside[:, 1],
        "local_strict": inside[:, 0],
    }
    out = assess(scores, neg, membership, c, y, cutoff)
    out["by_center"] = {
        site: assess(
            {k: v[z] for k, v in scores.items()},
            neg[z],
            {k: v[z] for k, v in membership.items()},
            c[z],
            y[z],
            cutoff,
        )
        for site in np.unique(c)
        if (z := c == site).any()
    }
    bt = boot(y, c)
    both = have & neg
    out["paired_gpa_minus_local"] = ci(bt @ ((hits[:, 1].astype(int) - hits[:, 0]) * both))
    out["alternative_gates"] = {
        str(target): assess(scores, scores["score"] < gate, membership, c, y, cutoff)
        for target, gate in cuts.items()
    }
    out["mask_coverage"] = int(have.sum())
    if name == "base":
        with np.load(BASE / "medical_lesions_scores.npz") as prev:
            idx = np.array([list(cases).index(k) for k in prev["ids"]])
            old = [
                prev["assignments"][a + prev["gpa"][a:b].argmax()] > 0
                for a, b in zip(prev["offsets"][:-1], prev["offsets"][1:])
            ]
            out["archived_196"] = dict(
                n=len(idx),
                missed=int(sum(neg[idx] & y[idx])),
                previous_hit=int(sum(neg[idx] & old)),
                same_metric_hit=int(sum(neg[idx] & hits[idx, 1])),
            )
    return out


def main():
    labels, hashes = arguments()
    cutoff = json.loads((OUT.parent / "picai_second_read/report.json").read_text())["automatic"][
        "methods"
    ]["primary"]["threshold"]
    d = {}
    old_cases, _, _, _, all_y, _, _ = data()
    with np.load(OUT.parent / "picai_second_read/predictions.npz") as old:
        assert np.array_equal(old_cases, old["cases"])
        cuts = {k: threshold(all_y[VA], old["score"][VA], k / 100) for k in (70, 90)}
    if (OUT / "gpa_base.npz").exists():
        cases, _, _, _, y, c, grade = data()
        with (
            np.load(OUT.parent / "picai_second_read/predictions.npz") as former,
            np.load(OUT / "gpa_base.npz") as g,
        ):
            assert np.array_equal(cases, former["cases"])
            coords = []
            for j in TE:
                k = cases[j]
                with np.load(FEATURES / (k + ".npz")) as grid:
                    local = (
                        grid["center"] + MM[former["loc_joint"][j, 0], ::-1] @ grid["direction"].T
                    )
                    coords.append([local, g[k]])
            scores = {k: former[k][TE] for k in ["score", "adc", "primary", "global", "hbv"]}
        d["base"] = panel(
            "base",
            cases[TE],
            scores,
            np.array(coords),
            y[TE],
            c[TE],
            grade,
            labels,
            hashes,
            cutoff,
            cuts,
        )
    end = OUT / "predictions"
    if end.exists():
        manifest = json.loads((OUT / "cases.json").read_text())
        files = {case: end / (case + ".json") for case in manifest}
        predictions = {k: json.loads(p.read_text()) for k, p in files.items() if p.exists()}
        keys = [k for k in predictions if "error" not in predictions[k]]
        if keys:
            assert len({k.split("_")[0] for k in keys}) == len(keys)
            assert not {k.split("_")[0] for k in keys} & {k.split("_")[0] for k in old_cases}
            old_hashes = set()
            for case in old_cases:
                with np.load(FEATURES / (case + ".npz")) as f:
                    old_hashes.update(f["hashes"])
            new_hashes = [x for key in keys for x in predictions[key]["hashes"]]
            assert len(set(new_hashes)) == len(new_hashes) and not old_hashes.intersection(
                new_hashes
            )
            meta = {
                r["patient_id"] + "_" + r["study_id"]: r
                for r in read(labels / "clinical_information/marksheet.csv")
            }
            grade = np.array([int(meta[k]["case_ISUP"]) for k in keys])
            centers = np.array([meta[k]["center"] for k in keys])
            pos = np.array([[predictions[k][s] for s in ["local", "gpa"]] for k in keys])
            scores = {
                s: np.array([predictions[k][s] for k in keys])
                for s in ["score", "primary", "adc", "deepest"]
            }
            d["extra"] = panel(
                "extra",
                keys,
                scores,
                pos,
                (grade >= 2).astype(int),
                centers,
                grade,
                labels,
                hashes,
                cutoff,
                cuts,
            )
            d["extra"]["coverage"] = dict(
                eligible=len(manifest),
                processed=len(predictions),
                valid=len(keys),
                errors=sorted(
                    v["error"].split(":")[0] for v in predictions.values() if "error" in v
                ),
            )
            d["extra"]["predictions_digest"] = hashlib.sha256(
                "".join(digest(files[k]) for k in predictions).encode()
            ).hexdigest()
    (OUT / "report.json").write_text(
        json.dumps(d, indent=2, default=lambda v: v.item(), allow_nan=False)
    )


if __name__ == "__main__":
    with threadpool_limits(1):
        main()
