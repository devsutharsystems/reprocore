"""Compare fixed-state projection gradients in a small CPU experiment."""

import argparse
from pathlib import Path

import yaml

from reprocore.analysis.reproducibility import (
    AnalysisSettings,
    run_analysis,
    write_report,
)
from reprocore.training.config import ExperimentConfig


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", required=True, type=Path, help="YAML experiment file"
    )
    parser.add_argument(
        "--output", required=True, type=Path, help="new JSON report file"
    )
    parser.add_argument(
        "--checkpoint", type=Path, help="optional trusted training checkpoint"
    )
    parser.add_argument(
        "--rank",
        type=int,
        action="append",
        help="candidate rank (repeatable, default: 2)",
    )
    parser.add_argument(
        "--batch-size", type=int, help="override the YAML batch size for analysis"
    )
    parser.add_argument(
        "--pairs", type=int, default=4, help="number of minibatch pairs"
    )
    parser.add_argument("--sampling-seed", type=int, default=0)
    parser.add_argument("--null-seed", type=int, default=1)
    parser.add_argument(
        "--null-draws", type=int, default=512, help="draws per null geometry"
    )
    args = parser.parse_args()
    try:
        config = ExperimentConfig.from_yaml(args.config)
        settings = AnalysisSettings(
            batch_size=config.data.batch_size
            if args.batch_size is None
            else args.batch_size,
            ranks=tuple(args.rank) if args.rank else (2,),
            pair_count=args.pairs,
            sampling_seed=args.sampling_seed,
            null_seed=args.null_seed,
            null_draws=args.null_draws,
        )
        report = run_analysis(config, settings, checkpoint_path=args.checkpoint)
        write_report(args.output, report)
    except (OSError, TypeError, ValueError, FloatingPointError, yaml.YAMLError) as exc:
        parser.exit(1, f"gradient analysis failed: {exc}\n")
    print(f"Synthetic sanity-check measurements saved to {args.output}")


if __name__ == "__main__":
    main()
