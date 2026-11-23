"""Freeze, profile and run the Task 011 crossed validation study."""

import argparse
import os
import resource
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path
from time import perf_counter, process_time

import torch

from reprocore.analysis.multiplan import (
    PROTOCOL_FILE,
    load_protocol,
    prepare_study,
    run_study,
)
from reprocore.analysis.reproducibility import write_report

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare", "profile", "primary", "secondary"))
    parser.add_argument(
        "--corpus-dir", type=Path, default=ROOT / "data/wikitext-2-raw-v1"
    )
    parser.add_argument(
        "--task008-dir", type=Path, default=ROOT / "results/task008_multiseed"
    )
    parser.add_argument(
        "--reference-dir", type=Path, default=ROOT / "results/task009_heldout_test"
    )
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "results/task011_multiplan_predictive"
    )
    args = parser.parse_args()
    output = args.output_dir
    paths = (args.corpus_dir, args.task008_dir, args.reference_dir)
    try:
        if args.phase == "prepare":
            prepare_study(ROOT / "configs/wikitext2_multiplan_v1.json", *paths, output)
        else:
            protocol = load_protocol(output / PROTOCOL_FILE)
            runtime = protocol["runtime"]
            torch.set_num_threads(runtime["torch_threads"])
            torch.set_num_interop_threads(runtime["torch_interop_threads"])
            torch.set_float32_matmul_precision("highest")
            directory = output / args.phase
            os.environ.setdefault("MPLCONFIGDIR", str(output.resolve() / ".matplotlib"))
            wall_started, cpu_started = perf_counter(), process_time()
            result = run_study(
                output,
                *paths,
                phase=args.phase,
                progress=lambda text: print(text, flush=True),
            )
            rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            if sys.platform != "darwin":
                rss *= 1024
            if args.phase == "profile":
                projected = result["measurement_seconds"] * (
                    len(protocol["training_seeds"])
                    * protocol["sampling"]["triplet_count"]
                    / runtime["profile_triplets"]
                )
                result.update(
                    projected_primary_measurement_seconds=projected,
                    within_resource_limits=(
                        rss <= runtime["max_profile_peak_rss_bytes"]
                        and projected <= runtime["max_projected_measurement_seconds"]
                    ),
                )
            sizes = {
                path.relative_to(directory).as_posix(): path.stat().st_size
                for path in sorted(directory.rglob("*"))
                if path.is_file()
            }
            write_report(
                directory / "runtime.json",
                {
                    "schema_version": 1,
                    **result,
                    "process_cpu_seconds": process_time() - cpu_started,
                    "process_peak_rss_bytes": rss,
                    "cli_wall_seconds": perf_counter() - wall_started,
                    "artifact_bytes_before_runtime_record": sum(sizes.values()),
                    "artifact_bytes_by_file": sizes,
                    "frozen_artifact_bytes": sum(
                        path.stat().st_size
                        for path in output.glob("*.json")
                        if path.is_file()
                    ),
                    "pyarrow": version("pyarrow"),
                    "matplotlib": version("matplotlib")
                    if args.phase == "primary"
                    else None,
                },
            )
            if args.phase == "profile" and not result["within_resource_limits"]:
                raise ValueError(
                    f"profile measured {rss} bytes peak RSS and projected {projected:.1f} s "
                    "for primary measurement, above at least one frozen resource limit"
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
        parser.exit(1, f"Task 011 {args.phase} failed: {exc}\n")
    print(f"Task 011 {args.phase} artifacts saved to {output}")


if __name__ == "__main__":
    main()
