"""Freeze, profile, or run the Task 015 column-isotropic orientation control."""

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
from reprocore.optim import column_isotropic_study as study
from reprocore.optim import optimizer_study as legacy
from reprocore.optim import orientation_study as orientation
from reprocore.optim.column_isotropic_profile import profile
from reprocore.training.experiment import _runtime

ROOT = Path(__file__).resolve().parents[1]
PHASES = ("freeze", "profile", "run")


def execute(args, command):
    started, cpu_started = perf_counter(), process_time()
    output = args.output_dir.resolve()
    paths = tuple(
        path.resolve()
        for path in (args.task008_dir, args.corpus_dir, args.full_manifest)
    )
    historical = (args.task013_dir.resolve(), args.task014_dir.resolve())
    if any(
        source == output or source in output.parents
        for source in (*paths[:2], paths[2].parent, *historical)
    ):
        raise ValueError("output must be outside historical input directories")
    phase = args.phase
    directory = output if phase == "freeze" else output / phase
    directory.mkdir(parents=phase == "freeze", exist_ok=False)
    status = {}
    try:
        config = args.config if phase == "freeze" else output / "protocol.json"
        runtime = json.loads(config.read_bytes())["runtime"]
        torch.set_num_threads(runtime["threads"])
        torch.set_num_interop_threads(runtime["interop_threads"])
        torch.use_deterministic_algorithms(True)
        torch.set_float32_matmul_precision("highest")
        torch.random.default_generator.manual_seed(runtime["cpu_rng_seed"])
        if (
            tuple(sys.version_info[:2]) != tuple(runtime["python_major_minor"])
            or str(torch.__version__) != runtime["torch_version"]
            or torch.get_default_dtype() != torch.float32
        ):
            raise ValueError(
                "Python, PyTorch, or default dtype differs from the protocol"
            )
        environment = {
            **_runtime(),
            "pyarrow": version("pyarrow"),
            "matplotlib": version("matplotlib"),
        }
        revision = _source_revision()
        os.environ.setdefault("MPLCONFIGDIR", str(output / ".matplotlib"))

        if phase == "freeze":
            status["protocol_sha256"] = study.freeze(
                output, config, *historical, paths, revision, environment
            )
        else:
            protocol, digest, artifacts = orientation.load_frozen(
                output, revision, environment
            )
            status["protocol_sha256"] = digest
            if phase == "profile":
                measurements = profile(protocol)
                rss = legacy.peak_rss_bytes()
                passed = (
                    measurements["passed"]
                    and rss <= runtime["max_process_peak_rss_bytes"]
                )
                write_report(
                    directory / "profile.json",
                    {
                        **measurements,
                        "passed": passed,
                        "protocol_sha256": digest,
                        "process_peak_rss_bytes": rss,
                        "memory_limit_passed": rss
                        <= runtime["max_process_peak_rss_bytes"],
                    },
                )
                status["profile_sha256"] = orientation._seal(directory / "profile.json")
                if not passed:
                    raise ValueError(
                        "synthetic invariance or memory profile failed; see profile.json"
                    )
            else:
                valid = study.execute(
                    directory,
                    protocol,
                    digest,
                    artifacts,
                    paths,
                    *historical,
                    lambda message: print(message, flush=True),
                )
                status["valid_runs"] = valid
                status["planned_runs"] = sum(
                    len(block["runs"]) for block in artifacts["design.json"]["blocks"]
                )
    except (*legacy.RUN_ERRORS, IndexError, KeyboardInterrupt) as exc:
        write_report(
            directory / "failure.json",
            {"failure": legacy.failure(exc, f"{phase}_failure")},
        )
        raise
    finally:
        write_report(
            directory / "runtime.json",
            {
                **status,
                "phase": phase,
                "command": command,
                "wall_seconds": perf_counter() - started,
                "process_cpu_seconds": process_time() - cpu_started,
                "process_peak_rss_bytes": legacy.peak_rss_bytes(),
            },
        )
    return phase != "run" or status["valid_runs"] == status["planned_runs"]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=PHASES)
    for option, default in (
        ("--config", "configs/wikitext2_column_isotropic_study_v1.json"),
        ("--task008-dir", "results/task008_multiseed"),
        ("--task013-dir", "results/task013_optimizer_study"),
        ("--task014-dir", "results/task014_orientation_study"),
        ("--corpus-dir", "data/wikitext-2-raw-v1"),
        ("--full-manifest", "results/task007_predictive/dataset_manifest.json"),
        ("--output-dir", "results/task015_column_isotropic_study"),
    ):
        parser.add_argument(option, type=Path, default=ROOT / default)
    args = parser.parse_args(argv)
    command = [sys.argv[0], *(sys.argv[1:] if argv is None else argv)]
    try:
        complete = execute(args, command)
    except (*legacy.RUN_ERRORS, IndexError, KeyboardInterrupt) as exc:
        parser.exit(1, f"Task 015 {args.phase} failed: {exc}\n")
    print(f"Saved Task 015 {args.phase} in {args.output_dir}")
    if not complete:
        parser.exit(1, "Task 015 study has incomplete or invalid arms.\n")


if __name__ == "__main__":
    main()
