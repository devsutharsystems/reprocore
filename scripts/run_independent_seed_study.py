"""Freeze, train, profile or run the Task 016 independent-seed study."""

import argparse
import json
import os
import sys
from importlib.metadata import version
from pathlib import Path
from time import perf_counter, process_time

import torch

from reprocore.analysis.heldout_test import _source_revision
from reprocore.analysis.reproducibility import write_report
from reprocore.optim import independent_seed_inputs as inputs
from reprocore.optim import independent_seed_study as study
from reprocore.optim import optimizer_study as legacy
from reprocore.optim.independent_seed_report import export
from reprocore.training.experiment import _runtime

ROOT = Path(__file__).resolve().parents[1]
PHASES = ("freeze", "warm", "profile", "run")
PHASE_ERRORS = (*legacy.RUN_ERRORS, IndexError, KeyboardInterrupt)


def execute(args, command):
    started, cpu_started = perf_counter(), process_time()
    output = args.output_dir.resolve()
    paths = {
        name: getattr(args, name).resolve()
        for name in ("corpus", "task008", "full_manifest", "task015_summary")
    }
    protected = (
        paths["corpus"],
        paths["task008"],
        paths["full_manifest"].parent,
        paths["task015_summary"].parents[1],
    )
    if any(output == source or source in output.parents for source in protected):
        raise ValueError("output must be outside historical directories")
    phase = args.phase
    directory = output if phase == "freeze" else output / phase
    directory.mkdir(parents=phase == "freeze", exist_ok=False)
    runtime_record = {}
    try:
        config = args.config if phase == "freeze" else output / inputs.PROTOCOL
        runtime = json.loads(config.read_bytes())["runtime"]
        torch.set_num_threads(runtime["threads"])
        if torch.get_num_interop_threads() != runtime["interop_threads"]:
            torch.set_num_interop_threads(runtime["interop_threads"])
        torch.use_deterministic_algorithms(True)
        torch.set_float32_matmul_precision("highest")
        if (
            list(sys.version_info[:2]) != runtime["python_major_minor"]
            or str(torch.__version__) != runtime["torch_version"]
            or torch.get_default_dtype() != torch.float32
        ):
            raise ValueError(
                "Python, PyTorch or default dtype differs from the protocol"
            )
        environment = {
            **_runtime(),
            "pyarrow": version("pyarrow"),
            "matplotlib": version("matplotlib"),
        }
        revision = _source_revision()
        os.environ.setdefault("MPLCONFIGDIR", str(output / ".matplotlib"))

        def progress(message):
            print(message, flush=True)

        if phase == "freeze":
            runtime_record["protocol_sha256"] = inputs.freeze(
                output, config, paths, revision, environment
            )
            return True
        protocol, digest, artifacts, experiment, corpus = inputs.load_frozen(
            output, paths, revision, environment
        )
        runtime_record["protocol_sha256"] = digest
        if phase == "warm":
            torch.use_deterministic_algorithms(
                protocol["warm_start"]["deterministic_algorithms"]
            )
            runtime_record["warm_execution_environment"] = _runtime()
            runtime_record["input_lock_sha256"] = inputs.train_warm_starts(
                directory, protocol, digest, experiment, corpus, progress
            )
            return True
        lock, lock_digest, models = inputs.load_locked_models(
            output, protocol, digest, experiment
        )
        runtime_record["input_lock_sha256"] = lock_digest
        raw = study.run_grid(
            directory,
            protocol,
            digest,
            lock,
            lock_digest,
            {**artifacts, "corpus": corpus},
            models,
            profile=phase == "profile",
            progress=progress,
        )
        measurements = {
            "measurement_phase_wall_seconds": perf_counter() - started,
            "process_peak_rss_bytes": legacy.peak_rss_bytes(),
        }
        runtime_record.update(
            **measurements,
            unique_runs=len(raw["runs"]),
            valid_runs=sum(r["status"] == "valid" for r in raw["runs"].values()),
            valid_blocks=sum(b["status"] == "valid" for b in raw["blocks"]),
        )
        if phase == "run":
            export(
                directory,
                protocol,
                raw,
                lock,
                artifacts["historical_task015.json"],
                measurements,
            )
        return runtime_record["valid_runs"] == runtime_record[
            "unique_runs"
        ] and runtime_record["valid_blocks"] == len(raw["blocks"])
    except PHASE_ERRORS as exc:
        write_report(
            directory / "failure.json",
            {"failure": legacy.failure(exc, f"{phase}_failure")},
        )
        raise
    finally:
        write_report(
            directory / "runtime.json",
            {
                **runtime_record,
                "phase": phase,
                "command": command,
                "cwd": str(Path.cwd()),
                "wall_seconds": perf_counter() - started,
                "process_cpu_seconds": process_time() - cpu_started,
                "process_peak_rss_bytes": legacy.peak_rss_bytes(),
            },
        )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=PHASES)
    for name, default in (
        ("--config", "configs/wikitext2_independent_seed_study_v1.json"),
        ("--corpus", "data/wikitext-2-raw-v1"),
        ("--task008", "results/task008_multiseed"),
        ("--full-manifest", "results/task007_predictive/dataset_manifest.json"),
        (
            "--task015-summary",
            "results/task015_column_isotropic_study/run/summary.json",
        ),
        ("--output-dir", "results/task016_independent_seed_study"),
    ):
        parser.add_argument(name, type=Path, default=ROOT / default)
    args = parser.parse_args(argv)
    command = sys.orig_argv if argv is None else [sys.argv[0], *argv]
    try:
        complete = execute(args, command)
    except PHASE_ERRORS as exc:
        parser.exit(1, f"Task 016 {args.phase} failed: {exc}\n")
    print(f"Saved Task 016 {args.phase} in {args.output_dir}")
    if not complete:
        parser.exit(1, "Task 016 recorded incomplete or invalid runs; see the audit.\n")


if __name__ == "__main__":
    main()
