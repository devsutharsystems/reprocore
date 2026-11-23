"""Freeze, profile, or execute Task 013's crossed fixed-subspace study."""

import argparse
import os
import sys
from importlib.metadata import version
from pathlib import Path
from time import perf_counter, process_time

import torch

from reprocore.analysis.heldout_test import _source_revision
from reprocore.analysis.reproducibility import write_report
from reprocore.optim import optimizer_study as study
from reprocore.training.experiment import _runtime

ROOT = Path(__file__).resolve().parents[1]


def execute(args):
    import json

    started, cpu_started = perf_counter(), process_time()
    output = args.output_dir.resolve()
    frozen = args.config if args.phase == "freeze" else output / "protocol.json"
    settings = json.loads(frozen.read_bytes())["runtime"]
    torch.set_num_threads(settings["threads"])
    torch.set_num_interop_threads(settings["interop_threads"])
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("highest")
    torch.random.default_generator.manual_seed(settings["cpu_rng_seed"])
    os.environ.setdefault("MPLCONFIGDIR", str(output / ".matplotlib"))
    environment = {
        **_runtime(),
        "pyarrow": version("pyarrow"),
        "matplotlib": version("matplotlib"),
    }
    if (
        tuple(sys.version_info[:2]) != tuple(settings["python_major_minor"])
        or str(torch.__version__) != settings["torch_version"]
        or torch.get_default_dtype() != torch.float32
    ):
        raise ValueError(
            "Python, PyTorch or default dtype differs from the frozen runtime"
        )
    revision = _source_revision()
    paths = (
        args.task008_dir.resolve(),
        args.corpus_dir.resolve(),
        args.full_manifest.resolve(),
    )
    if args.phase == "freeze":
        return study.freeze(output, args.config, paths, revision, environment)
    if (output / args.phase).exists():
        raise FileExistsError(f"phase already exists: {output / args.phase}")
    try:
        protocol, digest, artifacts = study.load_frozen(
            output, paths, revision, environment
        )
        return study.execute_phase(
            output / args.phase,
            args.phase,
            protocol,
            digest,
            artifacts,
            paths,
            started=started,
            cpu_started=cpu_started,
            progress=lambda message: print(message, flush=True),
        )
    except study.RUN_ERRORS as exc:
        write_report(
            output / args.phase / "failure.json",
            {
                "phase": args.phase,
                "command": sys.argv,
                "failure": study.failure(exc, "phase_failure"),
                "wall_seconds": perf_counter() - started,
                "process_peak_rss_bytes": study.peak_rss_bytes(),
            },
        )
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("freeze", "profile", "run"))
    parser.add_argument(
        "--config",
        type=Path,
        default=ROOT / "configs/wikitext2_optimizer_study_v1.json",
    )
    parser.add_argument(
        "--task008-dir", type=Path, default=ROOT / "results/task008_multiseed"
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
        "--output-dir", type=Path, default=ROOT / "results/task013_optimizer_study"
    )
    args = parser.parse_args(argv)
    try:
        execute(args)
    except study.RUN_ERRORS as exc:
        parser.exit(1, f"Task 013 {args.phase} failed: {exc}\n")
    print(f"Saved Task 013 {args.phase} artifacts in {args.output_dir}")


if __name__ == "__main__":
    main()
