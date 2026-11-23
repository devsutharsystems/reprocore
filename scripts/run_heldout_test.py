"""Freeze, profile and run the ReproCore Task 009 official test evaluation."""

import argparse
import os
import resource
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path
from time import process_time

import torch

from reprocore.analysis.heldout_test import (
    PROTOCOL_FILE,
    load_protocol,
    prepare_study,
    run_study,
)
from reprocore.analysis.reproducibility import write_report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare", "profile", "run"))
    parser.add_argument("--protocol", type=Path)
    parser.add_argument("--corpus-dir", required=True, type=Path)
    parser.add_argument("--task008-dir", required=True, type=Path)
    parser.add_argument("--reference-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    if (args.protocol is not None) != (args.phase == "prepare"):
        parser.error(
            "--protocol is required only for prepare. Later phases use the frozen copy."
        )

    paths = (args.corpus_dir, args.task008_dir, args.reference_dir)
    try:
        if args.phase == "prepare":
            prepare_study(args.protocol, *paths, args.output_dir)
        else:
            profile = args.phase == "profile"
            directory = args.output_dir / ("profile" if profile else "experiment")
            protocol, _ = load_protocol(args.output_dir / PROTOCOL_FILE)
            torch.set_num_threads(protocol["runtime"]["torch_threads"])
            torch.set_num_interop_threads(protocol["runtime"]["torch_interop_threads"])
            os.environ.setdefault(
                "MPLCONFIGDIR", str(directory.resolve() / ".matplotlib")
            )
            started = process_time()
            record = run_study(args.output_dir, *paths, profile=profile)
            rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            write_report(
                directory / "runtime.json",
                {
                    "schema_version": 1,
                    **record,
                    "process_cpu_seconds": process_time() - started,
                    "process_peak_rss_bytes": rss
                    if sys.platform == "darwin"
                    else rss * 1024,
                    "artifact_bytes_before_runtime_report": sum(
                        path.stat().st_size
                        for path in directory.rglob("*")
                        if path.is_file()
                    ),
                    "pyarrow": version("pyarrow"),
                    "matplotlib": None if profile else version("matplotlib"),
                },
            )
    except (
        OSError,
        ValueError,
        TypeError,
        KeyError,
        RuntimeError,
        FloatingPointError,
        subprocess.CalledProcessError,
    ) as exc:
        parser.exit(1, f"Task 009 {args.phase} failed: {exc}\n")
    print(f"Task 009 {args.phase} artifacts saved to {args.output_dir}")


if __name__ == "__main__":
    main()
