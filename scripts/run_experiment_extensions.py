"""Select or explicitly evaluate the predeclared frozen-feature ablation suite."""

import argparse
import json
from pathlib import Path

import torch
from threadpoolctl import threadpool_limits

from medicalprohrust.experiments.data import load_cohort
from medicalprohrust.experiments.extensions import evaluate_extensions, presets, select_extensions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["list", "select", "evaluate"], default="select")
    parser.add_argument("--preset", action="append", help="Scenario ID or group; repeat to combine")
    parser.add_argument("--features-dir", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--lock", type=Path)
    parser.add_argument(
        "--learned-comparator", type=Path, help="JSON binding of validation-selected family/config"
    )
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    if args.stage == "list":
        for scenario in presets():
            print(scenario["id"], scenario["group"])
        return
    torch.set_num_threads(args.threads)
    cohort = load_cohort(args.features_dir)
    with threadpool_limits(args.threads):
        if args.stage == "select":
            binding = (
                json.loads(args.learned_comparator.read_text()) if args.learned_comparator else None
            )
            select_extensions(cohort, args.output_dir, args.preset, learned_comparator=binding)
        else:
            if args.lock is None:
                parser.error("--stage evaluate requires --lock")
            from medicalprohrust.experiments.runner import validate_lock

            validate_lock(cohort)
            evaluate_extensions(cohort, args.lock, args.output_dir)


if __name__ == "__main__":
    main()
