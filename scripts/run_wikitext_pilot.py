"""Run the small CPU WikiText-2 pilot or its reduced feasibility profile."""

import argparse
import os
import resource
import sys
from importlib.metadata import version
from pathlib import Path
from time import process_time

import torch
import yaml

from reprocore.analysis.pilot import PilotConfig, run_pilot
from reprocore.analysis.reproducibility import write_report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument(
        "--corpus-dir",
        required=True,
        type=Path,
        help="directory of pinned local shards",
    )
    parser.add_argument(
        "--output-dir", required=True, type=Path, help="new experiment directory"
    )
    parser.add_argument(
        "--profile", action="store_true", help="4 optimizer steps, 2 pairs, no plots"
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
        config = PilotConfig.from_yaml(args.config)
        started = process_time()
        timings = run_pilot(
            config, args.corpus_dir, args.output_dir, profile=args.profile
        )
        peak_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        write_report(
            args.output_dir / "runtime.json",
            {
                "schema_version": 1,
                **timings,
                "pilot_process_cpu_seconds": process_time() - started,
                "process_peak_rss_bytes": peak_rss
                if sys.platform == "darwin"
                else peak_rss * 1024,
                "pyarrow": version("pyarrow"),
                "matplotlib": None if args.profile else version("matplotlib"),
            },
        )
    except (OSError, TypeError, ValueError, FloatingPointError, yaml.YAMLError) as exc:
        parser.exit(1, f"WikiText-2 pilot failed: {exc}\n")
    print(f"WikiText-2 pilot artifacts saved to {args.output_dir}")


if __name__ == "__main__":
    main()
