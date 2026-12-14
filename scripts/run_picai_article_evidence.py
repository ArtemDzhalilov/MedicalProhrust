"""Matched site, conservative adaptation and cross-site archive retrieval experiments."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.special import expit, logit
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from medicalprohrust.experiments.alignment import Alignment
from medicalprohrust.experiments.classical import logistic
from medicalprohrust.experiments.metrics import bootstrap_counts, weighted_rank_metrics
from scripts.prepare_picai import METADATA, ROOT, write_csv, write_json
from scripts.run_picai_center_adaptation import center_predictions, projected, read_features
from scripts.run_picai_t2_encoder_swap import orthogonal_predict
from scripts.run_picai_t2_pooling import read_csv
from scripts.run_picai_t2_selection import digest

SEED = 20261212


def load_data(args, plan):
    paths = argparse.Namespace(
        context=args.context,
        validation=args.validation,
        holdout=args.holdout,
        output=args.adaptation,
    )
    existing, arrays = read_features(paths, plan)
    added = []
    for row in read_csv(args.previous / "test_predictions.csv"):
        key = row["case"]
        added.append({k: row[k] for k in ("case", "patient", "center", "label", "split")})
        with np.load(args.context / "features" / f"{key}.npz", allow_pickle=False) as data:
            t2 = data["context"]
        adc = np.load(args.output / "expansion_adc" / f"{key}_adc.npy", allow_pickle=False)
        for k, x in (("t2w", t2), ("adc", adc), ("hbv", np.full(384, np.nan))):
            arrays[k] = np.concatenate((arrays[k], x[None]), axis=0)
    if len(added) != 99 or len({r["patient"] for r in existing + added}) != len(existing) + 99:
        raise ValueError("Unexpected or overlapping expansion cohorts")
    expanded = dict(plan, test=plan["test"] + added)
    return existing + added, arrays, expanded, {r["case"] for r in added}


def matched_site(x, y, site, split, left_out, test, rng):
    local = np.flatnonzero((site == left_out) & (split == "train"))
    external = np.flatnonzero((site != left_out) & (split == "train"))
    out = {f"{series}_{group}": [] for series in ("t2w", "adc") for group in ("home", "other")}
    membership = []
    for repeat in range(20):
        home = rng.choice(local, 36, replace=False)
        other = np.concatenate(
            [
                rng.choice(
                    external[y[external] == outcome], int((y[home] == outcome).sum()), replace=False
                )
                for outcome in (0, 1)
            ]
        )
        membership.append((home, other))
        for group, indices in (("home", home), ("other", other)):
            for modality in ("t2w", "adc"):
                features = projected(x[modality], indices)
                model = logistic(0.01).fit(features[indices], y[indices])
                out[f"{modality}_{group}"].append(model.predict_proba(features[test])[:, 1])
    return out, membership


def adaptation(records, features, plan, center):
    out, indices, base_thresholds = {}, None, None
    local = plan["local_draws"][center]
    rng = np.random.default_rng(SEED + 99)
    sizes = {
        10: [sorted(rng.choice(row, 10, replace=False)) for row in local],
        20: local,
        30: [plan["pools"][center]],
    }
    for size, draws in sizes.items():
        updated = dict(plan, local_draws={**plan["local_draws"], center: draws})
        indices, pred, _, _, settings = center_predictions(
            records, features, updated, center, np.random.default_rng(SEED + size)
        )
        out[f"local_{size}"] = np.asarray(pred["local_gpa"])
        out[f"conservative_{size}"] = expit(
            0.75 * logit(np.clip(pred["source_gpa"], 1e-10, 1 - 1e-10))
            + 0.25 * logit(np.clip(pred["local_gpa"], 1e-10, 1 - 1e-10))
        )
        if size == 20:
            out["source"] = np.asarray(pred["source_gpa"])
            out["simple_20"] = np.asarray(pred["selected_simple"])
            base_thresholds = settings
    return indices, out, base_thresholds, sizes


def votes(query, gallery, y, grade):
    query = query / np.maximum(np.linalg.norm(query, axis=1, keepdims=True), 1e-12)
    gallery = gallery / np.maximum(np.linalg.norm(gallery, axis=1, keepdims=True), 1e-12)
    top = np.argsort(-(query @ gallery.T), axis=1, kind="stable")[:, :10]
    return y[top].mean(axis=1), (grade[top] >= 3).mean(axis=1), top


def archive(records, features, plan, center, test, y, grade):
    ids = {r["case"]: i for i, r in enumerate(records)}
    source = np.array([r["center"] != center and r["split"] == "train" for r in records])
    gallery = np.flatnonzero(source)
    pool = np.array(
        [
            ids[key]
            for group in plan["sites"]
            if group != center
            for key in plan["pools"][group]
            if source[ids[key]]
        ]
    )
    t2, adc = (projected(features[key], gallery) for key in ("t2w", "adc"))
    available = np.isfinite(features["hbv"]).all(axis=1)
    hbv = np.full_like(t2, np.nan)
    hbv[available] = projected(
        features["hbv"][available], np.flatnonzero(np.isin(np.flatnonzero(available), pool))
    )
    old = np.stack((t2, hbv), axis=1)
    universe = Alignment("GPA", standardize=False).fit(old[pool])

    def gpa(anchors):
        target = universe.transform(old[anchors]).mean(axis=1)
        return orthogonal_predict(adc[anchors], target, adc[test]) @ universe.rotations_[0].T

    def score(query, space=t2):
        return votes(query, space[gallery], y[gallery], grade[gallery])

    output = dict(
        adc_archive=[score(adc[test], adc)],
        t2_ridge=[score(Ridge(alpha=1).fit(adc[pool], t2[pool]).predict(adc[test]))],
        t2_pairwise=[score(orthogonal_predict(adc[pool], t2[pool], adc[test]))],
        t2_gpa=[score(gpa(pool))],
        t2_local_gpa=[
            score(gpa(np.array([ids[k] for k in draw]))) for draw in plan["local_draws"][center]
        ],
    )
    return (
        {key: np.stack([r[0] for r in value]) for key, value in output.items()},
        {key: np.stack([r[1] for r in value]) for key, value in output.items()},
        {key: gallery[np.stack([r[2] for r in value])] for key, value in output.items()},
    )


def estimates(scores, indices, y, centers, panel):
    base = y[indices]
    if len(np.unique(base[panel])) != 2:
        raise ValueError("Each test center and panel needs both labels")
    keep = indices[panel]
    target = y[keep]
    counts = bootstrap_counts(target, centers[keep], 5000, SEED)
    values, draws = {}, {}
    for key, arrays in scores.items():
        rows = np.asarray(arrays)[:, panel]
        values[key] = float(np.mean([roc_auc_score(target, p) for p in rows]))
        draws[key] = np.mean([weighted_rank_metrics(target, p, counts)[0] for p in rows], axis=0)
    return values, draws


def macro(site_tables, comparisons):
    points = {
        k: float(np.mean([x[0][k] for x in site_tables.values()]))
        for k in next(iter(site_tables.values()))[0]
    }
    rng = np.random.default_rng(SEED)
    permutations = {site: rng.permutation(5000) for site in site_tables}
    differences = {}
    for first, second in comparisons:
        paired = np.mean(
            [
                (draws[first] - draws[second])[permutations[site]]
                for site, (_, draws) in site_tables.items()
            ],
            axis=0,
        )
        differences[f"{first}_minus_{second}"] = dict(
            difference=points[first] - points[second],
            paired_95_ci=np.quantile(paired, [0.025, 0.975]).tolist(),
        )
    return dict(
        macro_auroc=points,
        contrasts=differences,
        site_auroc={site: values for site, (values, _) in site_tables.items()},
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("output", "adaptation", "context", "validation", "holdout", "previous"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    args = parser.parse_args()
    protocol_path = args.adaptation / "protocol.json"
    plan = json.loads(protocol_path.read_text())
    records, features, expanded, extra = load_data(args, plan)
    write_json(
        args.output / "lock.json",
        dict(
            design_sha256=digest(ROOT / "docs" / "picai_article_evidence_protocol.md"),
            code_sha256=digest(Path(__file__)),
            parent_split_sha256=digest(protocol_path),
            expansion_sha256=digest(args.previous / "test_predictions.csv"),
            seed=SEED,
        ),
    )
    label = np.array([int(r["label"]) for r in records])
    center = np.array([r["center"] for r in records])
    split = np.array([r["split"] for r in records])
    marksheet = {
        f"{r['patient_id']}_{r['study_id']}": r for r in read_csv(METADATA / "marksheet.csv")
    }
    grade = np.array(
        [int(marksheet[r["case"]]["case_ISUP"]) if r["label"] == "1" else 0 for r in records]
    )
    suites = {
        name: {}
        for name in ("center", "adaptation", "archive", "severity", "old_panel", "added_panel")
    }
    rng = np.random.default_rng(SEED)
    all_scores, ids, membership, anchor_runs, archive_matches, operating, site_details = (
        {},
        [],
        [],
        [],
        [],
        {},
        {},
    )
    with threadpool_limits(limits=2):
        for site in plan["sites"]:
            test = np.flatnonzero((center == site) & (split == "test"))
            matched, matched_groups = matched_site(features, label, center, split, site, test, rng)
            test2, adapted, settings, anchor_sizes = adaptation(records, features, expanded, site)
            if not np.array_equal(test, test2):
                raise ValueError("Test order differs across experiments")
            local_rows = [records[i] for i in test]
            retrieved, severity, gallery_matches = archive(
                records, features, expanded, site, test, label, grade
            )
            for method, matches in gallery_matches.items():
                for j, index in enumerate(test):
                    archive_matches.append(
                        dict(
                            center=site,
                            case=records[index]["case"],
                            method=method,
                            cases_first_trial=" ".join(records[i]["case"] for i in matches[0, j]),
                        )
                    )
            for size, runs in anchor_sizes.items():
                for i, draw in enumerate(runs, 1):
                    anchor_runs.append(
                        dict(center=site, budget=size, repeat=i, cases=" ".join(draw))
                    )
            for repeat, (home, other) in enumerate(matched_groups, 1):
                membership.append(
                    dict(
                        center=site,
                        repeat=repeat,
                        home=" ".join(records[i]["case"] for i in home),
                        other=" ".join(records[i]["case"] for i in other),
                    )
                )
            all_true = np.ones(len(test), dtype=bool)
            addition = np.array([r["case"] in extra for r in local_rows])
            for name, scores, panel in (
                ("center", matched, all_true),
                ("adaptation", adapted, all_true),
                ("archive", retrieved, all_true),
                ("old_panel", adapted, ~addition),
                ("added_panel", adapted, addition),
            ):
                suites[name][site] = estimates(scores, test, label, center, panel)
                all_scores.update(
                    {
                        f"{site}__{name}__{key}": np.asarray(val)[:, panel]
                        for key, val in scores.items()
                    }
                )
            suites["severity"][site] = estimates(
                severity, test, grade >= 3, center, label[test] == 1
            )
            all_scores.update(
                {
                    f"{site}__severity__{key}": val[:, label[test] == 1]
                    for key, val in severity.items()
                }
            )
            threshold = settings["thresholds"]["source_gpa"]
            operating[site] = {}
            for key in ("source", "conservative_20", "local_20"):
                flagged = adapted[key] >= threshold
                operating[site][key] = dict(
                    mean_false_negatives=float((~flagged[:, label[test] == 1]).sum(1).mean()),
                    mean_false_positives=float(flagged[:, label[test] == 0].sum(1).mean()),
                )
            ids.extend(
                dict(**row, column=j, grade_group=int(grade[test[j]]), added_panel=int(addition[j]))
                for j, row in enumerate(local_rows)
            )
            site_details[site] = dict(
                patients=len(test),
                positive=int(label[test].sum()),
                added=int(addition.sum()),
                added_positive=int(label[test[addition]].sum()),
                source_selected=settings["selected_simple"],
                source_threshold=threshold,
                positive_query_precision_at_10={
                    k: float(v[:, label[test] == 1].mean()) for k, v in retrieved.items()
                },
                negative_query_positive_fraction_at_10={
                    k: float(v[:, label[test] == 0].mean()) for k, v in retrieved.items()
                },
            )
            print(f"Completed all comparisons for {site}: {len(test)} patients", flush=True)

    comparisons = dict(
        center=[("adc_home", "adc_other"), ("t2w_home", "t2w_other")],
        adaptation=[
            ("conservative_20", "source"),
            ("local_20", "source"),
            ("local_20", "simple_20"),
            ("conservative_20", "local_20"),
        ]
        + [(f"{kind}_{n}", "source") for n in (10, 30) for kind in ("conservative", "local")],
        archive=[
            ("t2_gpa", "t2_ridge"),
            ("t2_gpa", "adc_archive"),
            ("t2_local_gpa", "t2_gpa"),
            ("t2_gpa", "t2_pairwise"),
        ],
        severity=[("t2_gpa", "t2_ridge"), ("t2_gpa", "adc_archive")],
        old_panel=[("local_20", "simple_20"), ("conservative_20", "source")],
        added_panel=[("local_20", "simple_20"), ("conservative_20", "source")],
    )
    write_json(
        args.output / "summary.json",
        dict(
            patients=len(ids),
            positive=sum(int(r["label"]) for r in ids),
            site_details=site_details,
            operating_points=operating,
            **{name: macro(tables, comparisons[name]) for name, tables in suites.items()},
        ),
    )
    write_csv(args.output / "patient_index.csv", ids)
    write_csv(args.output / "matched_training.csv", membership)
    write_csv(args.output / "anchor_draws.csv", anchor_runs)
    write_csv(args.output / "archive_examples.csv", archive_matches)
    np.savez_compressed(args.output / "predictions.npz", **all_scores)


if __name__ == "__main__":
    main()
