"""Run the separate reviewed practical onboarding campaign."""

import argparse
from pathlib import Path

import torch
from threadpoolctl import threadpool_limits

from medicalprohrust.practical.data import build_practical_data
from medicalprohrust.practical.runner import create_lock, evaluate, report, select_all


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["select", "lock", "evaluate", "report"], required=True)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--review", type=Path)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    with threadpool_limits(args.threads):
        data = build_practical_data(config_path=args.config)
        if args.stage == "select":
            select_all(data, args.output_dir, args.review)
        elif args.stage == "lock":
            create_lock(data, args.output_dir, args.review)
        elif args.stage == "evaluate":
            evaluate(data, args.output_dir)
        else:
            report(data, args.output_dir)


if __name__ == "__main__":
    main()
