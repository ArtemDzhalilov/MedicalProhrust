"""Freeze development/holdout cohorts and fetch only ADC and required HBV volumes."""

import argparse
import csv
import json
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from scripts.picai_remote import FOLDS, extract_members
from scripts.prepare_picai import METADATA, write_json

SEED = 20261212


def read_rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def cohort_plan(previous, holdout):
    prior = read_rows(previous / "cohort.csv")
    development = [r for r in prior if r["split"] in ("train", "val")]
    test = read_rows(holdout / "holdout_cohort.csv")
    combined = development + test
    if (
        len(development) != 240
        or len(test) != 196
        or len({r["patient"] for r in combined}) != len(combined)
    ):
        raise ValueError("Unexpected patient split or overlap")
    sites = sorted({r["center"] for r in test})
    rng = np.random.default_rng(SEED)
    pools, draws = {}, {}
    for site in sites:
        cases = sorted(r["case"] for r in development if r["center"] == site)
        pools[site] = sorted(rng.choice(cases, 30, replace=False).tolist())
        draws[site] = [
            sorted(rng.choice(pools[site], 20, replace=False).tolist()) for _ in range(20)
        ]
    return dict(
        development=development,
        test=test,
        sites=sites,
        pools=pools,
        local_draws=draws,
        seed=SEED,
        anchors_per_trial=20,
        primary="local GPA minus source-selected local pairwise or Ridge",
        threshold_rule="90% sensitivity on source validation, fixed before target scoring",
        diagnostic_protocol="only ADC at evaluation; head trained on source T2W; no masks",
        bootstrap="5000 paired draws stratified by center and outcome; conditional on fixed anchor sets",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("previous", "holdout", "output", "volumes"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=14)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    args.volumes.mkdir(parents=True, exist_ok=True)
    plan = cohort_plan(args.previous, args.holdout)
    path = args.output / "protocol.json"
    if path.exists() and json.loads(path.read_text()) != plan:
        raise ValueError("Existing plan differs from frozen cohorts")
    write_json(path, plan)
    pool_cases = set().union(*map(set, plan["pools"].values()))
    cases = {r["case"] for r in plan["development"] + plan["test"]}
    indexed = {}
    for fold, (size, md5) in FOLDS.items():
        index = json.loads((METADATA / f"fold{fold}_index.json").read_text())
        if (index["archive_size"], index["published_md5"]) != (size, md5):
            raise ValueError(f"Unverified fold {fold}")
        for entry in index["entries"]:
            match = re.fullmatch(r"(\d+_\d+)_(adc|hbv)\.mha", Path(entry["name"]).name)
            if match and match[1] in cases:
                indexed[match[1], match[2]] = (index, entry)

    def download(case):
        requested = ("adc", "hbv") if case in pool_cases else ("adc",)
        index = indexed[case, "adc"][0]
        if any(indexed[case, series][0] is not index for series in requested):
            raise ValueError("Series belong to different release folds")
        missing = {
            series: indexed[case, series][1]
            for series in requested
            if not (args.volumes / f"{case}_{series}.mha").exists()
        }
        if missing:
            import tempfile

            with tempfile.TemporaryDirectory(dir=args.volumes) as directory:
                temp = Path(directory)
                extract_members(index, missing, temp)
                for series in missing:
                    (temp / f"{series}.mha").replace(args.volumes / f"{case}_{series}.mha")

    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        jobs = {executor.submit(download, case): case for case in sorted(cases)}
        failures = []
        for i, job in enumerate(as_completed(jobs), 1):
            try:
                job.result()
            except Exception as error:
                failures.append(dict(case=jobs[job], error=str(error)))
            if i % 25 == 0 or i == len(jobs):
                print(
                    f"Processed {i}/{len(jobs)} source studies, errors={len(failures)}", flush=True
                )
    write_json(args.output / "download_failures.json", failures)
    if failures:
        raise SystemExit("Some MRI downloads failed; rerun to resume")


if __name__ == "__main__":
    main()
