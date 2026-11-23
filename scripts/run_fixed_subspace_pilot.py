"""Profile and run the Task 012 fixed-subspace optimizer comparison."""

import argparse
import json
import os
import resource
import sys
from importlib.metadata import version
from pathlib import Path
from time import perf_counter, process_time

import torch

from reprocore.analysis.heldout_test import _source_revision
from reprocore.analysis.reproducibility import write_report
from reprocore.data.wikitext import sha256_file
from reprocore.optim.checkpoint import model_hashes
from reprocore.optim.pilot import (
    fit_bases,
    freeze_plans,
    load_config,
    load_inputs,
    run_arms,
)
from reprocore.optim.pilot_report import write_results
from reprocore.training.experiment import _runtime

ROOT = Path(__file__).resolve().parents[1]


def _peak_rss() -> int:
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss if sys.platform == "darwin" else rss * 1024


def execute(args) -> dict:
    planned = load_config(args.config)
    runtime = planned["runtime"]
    profile = args.phase == "profile"
    torch.set_num_threads(runtime["threads"])
    torch.set_num_interop_threads(runtime["interop_threads"])
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("highest")
    os.environ.setdefault(
        "MPLCONFIGDIR", str(args.output_dir.resolve() / ".matplotlib")
    )

    output = args.output_dir / args.phase
    output.mkdir(parents=True, exist_ok=False)
    wall_started, cpu_started = perf_counter(), process_time()
    try:
        revision = _source_revision()
        environment = {
            **_runtime(),
            "pyarrow": version("pyarrow"),
            "matplotlib": version("matplotlib"),
        }
        write_report(output / "frozen_config.json", planned)
        write_report(output / "source_revision.json", revision)
        initial, corpus, source = load_inputs(
            planned, args.task008_dir, args.corpus_dir, args.full_manifest
        )
        calibration, schedule, batches = freeze_plans(corpus, planned)
        inputs = {
            "calibration_plan": calibration,
            "continuation_schedule": schedule,
            "dataset_manifest": corpus.manifest,
            "initial_model_provenance": {
                **source,
                "model_tensor_sha256": model_hashes(initial),
            },
        }
        for name, manifest in inputs.items():
            write_report(output / f"{name}.json", manifest)
        hashes = {
            name: sha256_file(output / f"{name}.json")
            for name in (*inputs, "frozen_config", "source_revision")
        }
        identity = {"input_sha256": hashes, "runtime": environment}
        write_report(output / "frozen_inputs.json", identity)
        if not profile:
            profile_dir = args.output_dir / "profile"
            prior = json.loads((profile_dir / "runtime.json").read_bytes())
            if prior["identity"] != identity or not prior["within_profile_limits"]:
                raise ValueError(
                    "pilot requires a successful profile with the same frozen inputs and runtime"
                )

        bases, calibration_cost, provenance = fit_bases(
            initial, corpus, calibration, planned["selection"], output
        )
        basis_hashes = {
            name: {
                method: details["basis_sha256"]
                for method, details in matrix["methods"].items()
            }
            for name, matrix in provenance["measurements"].items()
        }
        if not profile and prior["basis_sha256"] != basis_hashes:
            raise ValueError("pilot calibration differs from the frozen profile bases")
        print(f"Fitted both fixed bases for {len(basis_hashes)} matrices", flush=True)
        arms = run_arms(
            initial,
            corpus,
            batches,
            planned,
            bases,
            output,
            {**identity, "basis_sha256": basis_hashes},
            profile=profile,
            progress=lambda message: print(message, flush=True),
        )
        summary = write_results(output, arms)
        elapsed = perf_counter() - wall_started
        rss = _peak_rss()
        projection = None
        if profile:
            settings = planned["continuation"]["training"]
            extra_steps = settings["max_steps"] - runtime["profile_steps"]
            additional_evals = (settings["max_steps"] - 1) // settings["eval_interval"]
            projection = elapsed + sum(
                extra_steps * summary["arms"][method]["mean_step_seconds"]
                + additional_evals * result["validation"][-1]["seconds"]
                for method, result in arms.items()
            )
        result = {
            "schema_version": 1,
            "phase": args.phase,
            "command": sys.argv,
            "identity": identity,
            "basis_sha256": basis_hashes,
            "shared_calibration": calibration_cost,
            "process_cpu_seconds": process_time() - cpu_started,
            "wall_seconds": elapsed,
            "process_peak_rss_bytes": rss,
            "projected_full_pilot_seconds": projection,
            "within_profile_limits": (
                rss <= runtime["max_profile_peak_rss_bytes"]
                and projection <= runtime["max_projected_pilot_seconds"]
            )
            if profile
            else None,
            "artifact_bytes_before_runtime_record": sum(
                path.stat().st_size for path in output.rglob("*") if path.is_file()
            ),
            "definitions": {
                "timings": "Sequential arms in one CPU process. Step time includes batch construction, zeroing, forward, backward, clipping, and optimizer work. It excludes update norm instrumentation and validation. The optimizer timer includes gradient checks performed by the projected optimizer.",
                "calibration": "The two gradient extractions and the legacy joint selection call path are shared. The latter also computes the unused average-gradient baseline.",
                "rss": "Process-wide high-water mark across the run, including calibration, model and data, transient tensors, and plotting.",
            },
        }
        write_report(output / "runtime.json", result)
        if profile and not result["within_profile_limits"]:
            raise ValueError("profile exceeded a frozen runtime or peak RSS limit")
    except (
        OSError,
        ValueError,
        TypeError,
        KeyError,
        RuntimeError,
        ImportError,
        FloatingPointError,
    ) as exc:
        write_report(
            output / "failure.json",
            {
                "phase": args.phase,
                "error_type": type(exc).__name__,
                "error": str(exc),
                "command": sys.argv,
                "process_peak_rss_bytes": _peak_rss(),
                "wall_seconds": perf_counter() - wall_started,
            },
        )
        raise
    return result


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("profile", "run"))
    parser.add_argument(
        "--config", type=Path, default=ROOT / "configs/wikitext2_fixed_subspace_v1.json"
    )
    parser.add_argument(
        "--corpus-dir", type=Path, default=ROOT / "data/wikitext-2-raw-v1"
    )
    parser.add_argument(
        "--task008-dir", type=Path, default=ROOT / "results/task008_multiseed"
    )
    parser.add_argument(
        "--full-manifest",
        type=Path,
        default=ROOT / "results/task007_predictive/dataset_manifest.json",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "results/task012_fixed_subspace"
    )
    args = parser.parse_args(argv)
    try:
        execute(args)
    except (
        OSError,
        ValueError,
        TypeError,
        KeyError,
        RuntimeError,
        ImportError,
        FloatingPointError,
    ) as exc:
        parser.exit(1, f"Task 012 {args.phase} failed: {exc}\n")
    print(f"Saved Task 012 {args.phase} artifacts to {args.output_dir / args.phase}")


if __name__ == "__main__":
    main()
