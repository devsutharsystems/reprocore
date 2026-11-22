"""Measure held-out gradient prediction on saved WikiText-2 checkpoints."""

import argparse
import os
import resource
import sys
from importlib.metadata import version
from pathlib import Path
from time import process_time

import torch
import yaml

from reprocore.analysis.predictive_pilot import run_predictive_pilot
from reprocore.analysis.reproducibility import write_report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--corpus-dir", required=True, type=Path)
    parser.add_argument("--checkpoint-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--sampling-plan", type=Path, help="reuse a saved triplet plan")
    parser.add_argument(
        "--profile", action="store_true", help="first two triplets, no plots"
    )
    parser.add_argument(
        "--threads", type=int, default=2, help="PyTorch intra-op CPU threads"
    )
    args = parser.parse_args()
    try:
        if args.threads < 1:
            raise ValueError("threads must be positive")
        torch.set_num_threads(args.threads)
        torch.set_num_interop_threads(1)
        os.environ.setdefault(
            "MPLCONFIGDIR", str(args.output_dir.resolve() / ".matplotlib")
        )
        started = process_time()
        timings = run_predictive_pilot(
            args.config,
            args.corpus_dir,
            args.checkpoint_dir,
            args.output_dir,
            profile=args.profile,
            sampling_plan_path=args.sampling_plan,
        )
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        write_report(
            args.output_dir / "runtime.json",
            {
                "schema_version": 1,
                **timings,
                "pilot_process_cpu_seconds": process_time() - started,
                "process_peak_rss_bytes": rss
                if sys.platform == "darwin"
                else rss * 1024,
                "pyarrow": version("pyarrow"),
                "matplotlib": None if args.profile else version("matplotlib"),
            },
        )
    except (
        OSError,
        TypeError,
        ValueError,
        KeyError,
        FloatingPointError,
        yaml.YAMLError,
    ) as exc:
        parser.exit(1, f"Held-out gradient pilot failed: {exc}\n")
    print(f"Held-out gradient pilot artifacts saved to {args.output_dir}")


if __name__ == "__main__":
    main()
