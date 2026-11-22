"""Run a configured ReproCore AdamW experiment."""

import argparse
from pathlib import Path

import yaml

from reprocore.training.config import ExperimentConfig
from reprocore.training.experiment import run_experiment
from reprocore.training.metrics import StepMetrics


def _report(metrics: StepMetrics) -> None:
    line = f"step {metrics.step:>4}  train_loss={metrics.train_loss:.4f}"
    if metrics.validation_loss is not None:
        line += (
            f"  val_loss={metrics.validation_loss:.4f}"
            f"  val_perplexity={metrics.validation_perplexity:.4f}"
        )
    print(f"{line}  elapsed={metrics.elapsed_seconds:.2f}s", flush=True)


def main() -> None:
    """Parse CLI arguments and report progress for a single run."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", required=True, type=Path, help="YAML experiment file"
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        type=Path,
        help="directory for metadata and metrics",
    )
    args = parser.parse_args()
    try:
        config = ExperimentConfig.from_yaml(args.config)
        run_experiment(config, args.output_dir, on_progress=_report)
    except (OSError, TypeError, ValueError, FloatingPointError, yaml.YAMLError) as exc:
        parser.exit(1, f"training failed: {exc}\n")
    print(f"Metrics and metadata saved to {args.output_dir}")


if __name__ == "__main__":
    main()
