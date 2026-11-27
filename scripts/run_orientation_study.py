"""Freeze, prepare, profile, or run the Task 014 basis-orientation control."""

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
from reprocore.optim import optimizer_study as study
from reprocore.optim import orientation_study as orientation
from reprocore.training.experiment import _runtime

ROOT = Path(__file__).resolve().parents[1]


def execute(args, command):
    started, cpu_started = perf_counter(), process_time()
    output = args.output_dir.resolve()
    phase = args.phase
    directory = output if phase == "freeze" else output / phase
    paths = (
        args.task008_dir.resolve(),
        args.corpus_dir.resolve(),
        args.full_manifest.resolve(),
    )
    history = args.task013_dir.resolve()
    if any(
        source == output or source in output.parents
        for source in (*paths[:2], paths[2].parent, history)
    ):
        raise ValueError("output must be outside all historical input directories")
    directory.mkdir(parents=True, exist_ok=False)
    try:
        config = args.config if phase == "freeze" else output / "protocol.json"
        settings = json.loads(config.read_bytes())["runtime"]
        torch.set_num_threads(settings["threads"])
        torch.set_num_interop_threads(settings["interop_threads"])
        torch.use_deterministic_algorithms(True)
        torch.set_float32_matmul_precision("highest")
        torch.random.default_generator.manual_seed(settings["cpu_rng_seed"])
        if (
            tuple(sys.version_info[:2]) != tuple(settings["python_major_minor"])
            or str(torch.__version__) != settings["torch_version"]
            or torch.get_default_dtype() != torch.float32
        ):
            raise ValueError(
                "Python, PyTorch or default dtype differs from the frozen runtime"
            )
        os.environ.setdefault("MPLCONFIGDIR", str(output / ".matplotlib"))
        environment = {
            **_runtime(),
            "pyarrow": version("pyarrow"),
            "matplotlib": version("matplotlib"),
        }
        revision = _source_revision()

        def progress(message):
            print(message, flush=True)

        if phase == "freeze":
            digest = orientation.freeze(
                output, config, history, paths, revision, environment
            )
            prerequisites = {"protocol_sha256": digest}
        else:
            protocol, digest, artifacts = orientation.load_frozen(
                output, revision, environment
            )
            if phase == "prepare":
                prepared = orientation.prepare(
                    directory, protocol, digest, artifacts, paths, progress
                )
                prerequisites = {"protocol_sha256": digest, "prepared_sha256": prepared}
            else:
                return orientation.execute_phase(
                    directory,
                    phase,
                    protocol,
                    digest,
                    artifacts,
                    paths,
                    started=started,
                    cpu_started=cpu_started,
                    command=command,
                    progress=progress,
                )
        write_report(
            directory / "runtime.json",
            {
                **prerequisites,
                "phase": phase,
                "command": command,
                "wall_seconds": perf_counter() - started,
                "process_cpu_seconds": process_time() - cpu_started,
                "process_peak_rss_bytes": study.peak_rss_bytes(),
            },
        )
    except (*study.RUN_ERRORS, IndexError, KeyboardInterrupt) as exc:
        write_report(
            directory / "failure.json",
            {
                "phase": phase,
                "command": command,
                "failure": study.failure(
                    exc,
                    "interrupted"
                    if isinstance(exc, KeyboardInterrupt)
                    else f"{phase}_failure",
                ),
                "wall_seconds": perf_counter() - started,
                "process_peak_rss_bytes": study.peak_rss_bytes(),
            },
        )
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=orientation.PHASES)
    parser.add_argument(
        "--config",
        type=Path,
        default=ROOT / "configs/wikitext2_orientation_study_v1.json",
    )
    parser.add_argument(
        "--task008-dir", type=Path, default=ROOT / "results/task008_multiseed"
    )
    parser.add_argument(
        "--task013-dir", type=Path, default=ROOT / "results/task013_optimizer_study"
    )
    parser.add_argument(
        "--corpus-dir", type=Path, default=ROOT / "data/wikitext-2-raw-v1"
    )
    parser.add_argument(
        "--full-manifest",
        type=Path,
        default=ROOT / "results/task007_predictive/dataset_manifest.json",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "results/task014_orientation_study"
    )
    args = parser.parse_args(argv)
    command = [sys.argv[0], *(sys.argv[1:] if argv is None else argv)]
    try:
        execute(args, command)
    except (*study.RUN_ERRORS, IndexError, KeyboardInterrupt) as exc:
        parser.exit(1, f"Task 014 {args.phase} failed: {exc}\n")
    print(f"Saved Task 014 {args.phase} in {args.output_dir}")


if __name__ == "__main__":
    main()
