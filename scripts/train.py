"""Run a configured ReproCore AdamW experiment."""

import argparse
from dataclasses import replace
from pathlib import Path

import yaml

from reprocore.data.wikitext import WikitextSource, load_wikitext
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
    parser.add_argument(
        "--resume", type=Path, help="trusted checkpoint for the same output directory"
    )
    parser.add_argument("--max-steps", type=int, help="override the global step budget")
    parser.add_argument(
        "--stop-after", type=int, help="pause and save at this global optimizer step"
    )
    parser.add_argument(
        "--corpus-dir", type=Path, help="local pinned WikiText-2 shards"
    )
    args = parser.parse_args()
    try:
        config = ExperimentConfig.from_yaml(args.config)
        overrides = {}
        if args.resume is not None:
            overrides["resume_checkpoint"] = args.resume
        if args.max_steps is not None:
            overrides["max_steps"] = args.max_steps
        config = replace(config, training=replace(config.training, **overrides))
        corpus = None
        if isinstance(config.dataset, WikitextSource):
            if args.corpus_dir is None:
                raise ValueError("WikiText-2 requires --corpus-dir")
            corpus = load_wikitext(
                args.corpus_dir, config.dataset, config.data.context_length
            )
        elif args.corpus_dir is not None:
            raise ValueError("--corpus-dir is only used with WikiText-2")
        run_experiment(
            config,
            args.output_dir,
            on_progress=_report,
            stop_after=args.stop_after,
            corpus=corpus,
        )
    except (OSError, TypeError, ValueError, FloatingPointError, yaml.YAMLError) as exc:
        parser.exit(1, f"training failed: {exc}\n")
    print(f"Metrics and metadata saved to {args.output_dir}")


if __name__ == "__main__":
    main()
