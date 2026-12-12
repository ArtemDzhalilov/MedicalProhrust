"""Report locked transfer, ablation, cost and center-holdout results."""

import argparse
import json
from pathlib import Path

import torch

from medicalprohrust.experiments.data import load_cohort
from medicalprohrust.experiments.secondary_reports import report_secondary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features-dir", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--bootstrap", type=int, default=5000)
    parser.add_argument("--skip-latency-benchmark", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    print(
        json.dumps(
            report_secondary(
                load_cohort(args.features_dir),
                repeats=args.bootstrap,
                output_dir=args.output_dir,
                benchmark=not args.skip_latency_benchmark,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
