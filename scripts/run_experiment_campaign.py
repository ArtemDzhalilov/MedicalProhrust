"""Supervise resumable training lanes; never open the test set automatically."""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lane", choices=["core", "neural", "extensions"], required=True)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    os.nice(10)
    directory = ROOT / "outputs/experiments/campaign"
    directory.mkdir(parents=True, exist_ok=True)
    env = dict(
        os.environ,
        OPENBLAS_NUM_THREADS=str(args.threads),
        OMP_NUM_THREADS=str(args.threads),
        VECLIB_MAXIMUM_THREADS=str(args.threads),
        PYTHONUNBUFFERED="1",
    )
    report = ROOT / "outputs/features/verification_report.json"
    while not report.exists():
        print(
            f"{args.lane}: waiting for full feature extraction; supervisor PID={os.getpid()}",
            flush=True,
        )
        time.sleep(10)
    info = json.loads(report.read_text())
    if not info.get("verified") or not info.get("full_cohort"):
        raise RuntimeError("Full feature extraction has not passed")
    threadargs = ["--threads", str(args.threads)]
    if args.lane == "core":
        commands = [
            ["-m", "scripts.run_experiments", "--stage", stage, *threadargs]
            for stage in ["core-select", "transfer-select", "core-calibrate"]
        ]
    elif args.lane == "neural":
        commands = [
            [
                "-m",
                "scripts.run_neural_experiments",
                "--kind",
                kind,
                "--stage",
                "select",
                *threadargs,
            ]
            for kind in ["concat_mlp", "hemis", "embracenet", "sfusion"]
        ]
        commands.append(
            ["-m", "scripts.run_experiments", "--stage", "neural-calibrate", *threadargs]
        )
    else:
        commands = [["-m", "scripts.run_experiment_extensions", "--stage", "select", *threadargs]]
    records = []
    for step, arguments in enumerate(commands):
        log = directory / f"{args.lane}_{step:02d}.log"
        print(f"{args.lane}: launch {arguments}, log={log}", flush=True)
        started = time.time()
        with log.open("a") as stream:
            process = subprocess.Popen(
                [sys.executable, *arguments],
                cwd=ROOT,
                env=env,
                stdout=stream,
                stderr=subprocess.STDOUT,
            )
            while process.poll() is None:
                status = {
                    "lane": args.lane,
                    "supervisor_pid": os.getpid(),
                    "child_pid": process.pid,
                    "step": step,
                    "command": arguments,
                    "state": "running",
                    "updated_at_epoch": time.time(),
                    "log": str(log.relative_to(ROOT)),
                }
                (directory / f"{args.lane}_status.json").write_text(
                    json.dumps(status, indent=2) + "\n"
                )
                time.sleep(10)
        records.append(
            {
                "command": arguments,
                "exit_code": process.returncode,
                "elapsed_seconds": time.time() - started,
                "log": str(log.relative_to(ROOT)),
            }
        )
        if process.returncode:
            (directory / f"{args.lane}_status.json").write_text(
                json.dumps({"state": "failed", "records": records}, indent=2) + "\n"
            )
            raise SystemExit(process.returncode)
    (directory / f"{args.lane}_status.json").write_text(
        json.dumps(
            {"state": "completed_selection_only", "records": records, "test_evaluated": False},
            indent=2,
        )
        + "\n"
    )
    print(f"{args.lane}: all train/validation/OOF steps finished; test remains locked", flush=True)


if __name__ == "__main__":
    main()
