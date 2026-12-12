"""Extract all frozen PI-CAI slice embeddings, with and without axial tokens."""

import argparse
import json
from pathlib import Path

import torch

from medicalprohrust.experiments.features import extract_cohort


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), default="mps")
    parser.add_argument("--batch-size", type=int, default=5)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if args.batch_size < 1 or args.threads < 1 or (args.limit is not None and args.limit < 1):
        parser.error("batch-size, threads, and limit must be positive")
    torch.set_num_threads(args.threads)
    print(
        json.dumps(
            extract_cohort(
                manifest=args.manifest,
                output_dir=args.output_dir,
                device=args.device,
                batch_size=args.batch_size,
                limit=args.limit,
            )
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
