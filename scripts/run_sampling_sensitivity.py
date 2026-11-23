"""Freeze, profile and run the Task 010 validation-only diagnostic."""

import argparse
import os
import resource
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path
from time import perf_counter, process_time

import torch

from reprocore.analysis.reproducibility import write_report
from reprocore.analysis.sensitivity import (
    PROTOCOL_FILE,
    load_protocol,
    prepare_study,
    run_study,
)

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare", "profile", "run"))
    parser.add_argument("--protocol", type=Path)
    parser.add_argument(
        "--corpus-dir", type=Path, default=ROOT / "data/wikitext-2-raw-v1"
    )
    parser.add_argument(
        "--task008-dir", type=Path, default=ROOT / "results/task008_multiseed"
    )
    parser.add_argument(
        "--task009-dir", type=Path, default=ROOT / "results/task009_heldout_test"
    )
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "results/task010_sampling_sensitivity"
    )
    args = parser.parse_args()
    if args.protocol is not None and args.phase != "prepare":
        parser.error(
            "--protocol is only used for prepare. Later phases use the frozen copy."
        )

    paths = (args.corpus_dir, args.task008_dir, args.task009_dir)
    try:
        if args.phase == "prepare":
            protocol = (
                args.protocol or ROOT / "configs/wikitext2_sampling_sensitivity_v1.json"
            )
            prepare_study(protocol, *paths, args.output_dir)
        else:
            profile = args.phase == "profile"
            directory = args.output_dir / ("profile" if profile else "experiment")
            runtime = load_protocol(args.output_dir / PROTOCOL_FILE)["runtime"]
            torch.set_num_threads(runtime["torch_threads"])
            torch.set_num_interop_threads(runtime["torch_interop_threads"])
            os.environ.setdefault(
                "MPLCONFIGDIR", str(directory.resolve() / ".matplotlib")
            )
            versions = {
                "pyarrow": version("pyarrow"),
                "matplotlib": None if profile else version("matplotlib"),
            }
            wall_started, cpu_started = perf_counter(), process_time()
            result = run_study(
                args.output_dir,
                *paths,
                profile=profile,
                progress=lambda message: print(message, flush=True),
            )
            rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            write_report(
                directory / "runtime.json",
                {
                    "schema_version": 1,
                    **result,
                    "process_cpu_seconds": process_time() - cpu_started,
                    "process_peak_rss_bytes": rss
                    if sys.platform == "darwin"
                    else rss * 1024,
                    "cli_wall_seconds": perf_counter() - wall_started,
                    **versions,
                },
            )
    except (
        OSError,
        ValueError,
        TypeError,
        KeyError,
        RuntimeError,
        ImportError,
        subprocess.CalledProcessError,
    ) as exc:
        parser.exit(1, f"Task 010 {args.phase} failed: {exc}\n")
    print(f"Task 010 {args.phase} artifacts saved to {args.output_dir}")


if __name__ == "__main__":
    main()
