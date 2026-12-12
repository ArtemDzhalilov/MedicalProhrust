"""Prespecify or run locked HBV image-noise evaluation of frozen selected models."""

import argparse
from pathlib import Path

import torch
from threadpoolctl import threadpool_limits

from medicalprohrust.experiments.data import load_cohort
from medicalprohrust.experiments.quality_stress import prespec_quality, run_quality_stress


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["prespec", "run"], required=True)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--features-dir", type=Path)
    parser.add_argument("--device", choices=["auto", "cpu", "mps"], default="auto")
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    cohort = load_cohort(args.features_dir)
    with threadpool_limits(args.threads):
        if args.stage == "prespec":
            prespec_quality(cohort, args.output_dir)
        else:
            run_quality_stress(cohort, args.output_dir, args.device)


if __name__ == "__main__":
    main()
