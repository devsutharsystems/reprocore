"""Prepare, profile or run the frozen ReproCore Task 008 validation study."""

import argparse
import os
import resource
import sys
from importlib.metadata import version
from pathlib import Path
from time import process_time

import torch

from reprocore.analysis.multiseed import (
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
    parser.add_argument("--historical-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    if (args.protocol is not None) != (args.phase == "prepare"):
        parser.error(
            "--protocol is required for prepare and loaded from the frozen copy thereafter"
        )
    try:
        if args.phase == "prepare":
            prepare_study(
                args.protocol, args.corpus_dir, args.historical_dir, args.output_dir
            )
        else:
            protocol, _, _ = load_protocol(args.output_dir / PROTOCOL_FILE)
            torch.set_num_threads(protocol["runtime"]["torch_threads"])
            torch.set_num_interop_threads(protocol["runtime"]["torch_interop_threads"])
            profile = args.phase == "profile"
            phase_dir = args.output_dir / ("profile" if profile else "experiment")
            os.environ.setdefault(
                "MPLCONFIGDIR", str(phase_dir.resolve() / ".matplotlib")
            )
            started = process_time()
            result = run_study(
                args.output_dir, args.corpus_dir, args.historical_dir, profile=profile
            )
            rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            write_report(
                phase_dir / "runtime.json",
                {
                    "schema_version": 1,
                    **result,
                    "process_cpu_seconds": process_time() - started,
                    "process_peak_rss_bytes": rss
                    if sys.platform == "darwin"
                    else rss * 1024,
                    "artifact_bytes_before_runtime_report": sum(
                        path.stat().st_size
                        for path in phase_dir.rglob("*")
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
    ) as exc:
        parser.exit(1, f"Task 008 {args.phase} failed: {exc}\n")
    print(f"Task 008 {args.phase} artifacts saved to {args.output_dir}")


if __name__ == "__main__":
    main()
