"""Run the locked, patient-level frozen-encoder experiment lifecycle."""

import argparse

import torch
from threadpoolctl import threadpool_limits

from medicalprohrust.experiments.data import load_cohort
from medicalprohrust.experiments.runner import (
    bind_learned_comparator,
    create_lock,
    evaluate,
    prepare_calibration,
    report,
    run_core_selection,
    run_sanity_report,
    run_transfer_selection,
    select_all,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stage",
        required=True,
        choices=[
            "select",
            "core-select",
            "transfer-select",
            "calibrate",
            "core-calibrate",
            "neural-calibrate",
            "sanity",
            "bind-extensions",
            "lock",
            "evaluate",
            "report",
        ],
    )
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--bootstrap-repeats", type=int, default=5000)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    cohort = load_cohort()
    with threadpool_limits(args.threads):
        if args.stage == "select":
            select_all(cohort)
        elif args.stage == "core-select":
            run_core_selection(cohort)
        elif args.stage == "transfer-select":
            run_transfer_selection(cohort)
        elif args.stage == "calibrate":
            prepare_calibration(cohort)
        elif args.stage == "core-calibrate":
            prepare_calibration(cohort, neural=False)
        elif args.stage == "neural-calibrate":
            prepare_calibration(cohort, core=False)
        elif args.stage == "sanity":
            run_sanity_report(cohort)
        elif args.stage == "bind-extensions":
            bind_learned_comparator(cohort)
        elif args.stage == "lock":
            create_lock(cohort)
        elif args.stage == "evaluate":
            evaluate(cohort)
        elif args.stage == "report":
            report(cohort, args.bootstrap_repeats)


if __name__ == "__main__":
    main()
