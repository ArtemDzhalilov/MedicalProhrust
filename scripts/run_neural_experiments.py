"""Select frozen-feature neural fusion baselines; test requires an explicit lock."""

import argparse
from pathlib import Path

import torch

from medicalprohrust.experiments.neural_runner import (
    KINDS,
    compute_neural_oof,
    evaluate_neural_bundle,
    run_neural_selection,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kind", choices=KINDS, required=True)
    parser.add_argument("--stage", choices=("select", "oof", "evaluate"), default="select")
    parser.add_argument("--features-dir", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--lock", type=Path)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    directory = args.output_dir or Path("outputs/experiments/B/neural") / args.kind
    if args.stage == "select":
        run_neural_selection(args.kind, args.features_dir, directory, overwrite=args.overwrite)
    elif args.stage == "oof":
        compute_neural_oof(directory, features_dir=args.features_dir, overwrite=args.overwrite)
    else:
        if args.lock is None:
            parser.error("--stage evaluate requires --lock")
        evaluate_neural_bundle(directory, args.lock, features_dir=args.features_dir)


if __name__ == "__main__":
    main()
