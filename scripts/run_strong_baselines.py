"""Freeze, profile and run the Task 018 strong-baseline experiment."""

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
from reprocore.optim import optimizer_study as legacy
from reprocore.optim import strong_baselines_inputs as inputs
from reprocore.optim import strong_baselines_study as study
from reprocore.optim.independent_seed_inputs import seal_json
from reprocore.optim.orientation_study import _read_sealed
from reprocore.optim.strong_baselines_report import export
from reprocore.training.experiment import _runtime

ROOT = Path(__file__).resolve().parents[1]
PHASE_ERRORS = (*legacy.RUN_ERRORS, IndexError, KeyboardInterrupt, ImportError)


def execute(args, command):
    started, cpu_started = perf_counter(), process_time()
    paths = {
        key: getattr(args, key).resolve()
        for key in ("task016", "task008", "corpus", "full_manifest")
    }
    output = args.output_dir.resolve()
    protected = (
        paths["task016"],
        paths["task008"],
        paths["corpus"],
        paths["full_manifest"].parent,
    )
    if output == ROOT or any(
        path == output or path in output.parents or output in path.parents
        for path in protected
    ):
        raise ValueError("Task 018 output must be separate from the inputs")
    output.mkdir(parents=True)
    os.environ.setdefault("MPLCONFIGDIR", str(output / ".matplotlib"))
    config = json.loads(args.config.read_bytes())
    runtime = config["runtime"]
    design = inputs.design(config)
    profile = {}
    if config["study"] != "ReproCore Task 018":
        raise ValueError("wrong Task 018 study identity")
    assets, issues, runs = {}, [], {}
    revision = None
    digest = None
    stage = "runtime_preflight"
    try:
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
                "Python, Torch or default dtype differs from the frozen design"
            )
        env = {
            **_runtime(),
            "pyarrow": version("pyarrow"),
            "matplotlib": version("matplotlib"),
        }
        revision = _source_revision()
        stage = "protocol_freeze"
        digest = inputs.freeze(
            output, args.config, config, paths, revision, env, started
        )

        stage = "synthetic_profile"
        profile = study.synthetic_profile(config)
        profile_digest = seal_json(
            output / "profile.json", {**profile, "protocol_sha256": digest}
        )
        print(
            f"Frozen protocol {digest}; guarded estimate {profile['estimated_total_seconds_with_safety_allowance']:.1f} s",
            flush=True,
        )
        if not profile["within_limits"]:
            raise legacy.InvalidRun(
                "resource_profile_failure",
                "profile exceeds the 1 GiB or 20 minute ceiling",
            )

        def budget():
            study.resource_budget(output, config, started, 0.0)

        budget()
        stage = "frozen_input_verification"
        config, verified, assets, experiment, corpus = inputs.load_frozen(
            output, args.config, paths, _source_revision(), env
        )
        recorded_profile, verified_profile_digest = _read_sealed(
            output / "profile.json"
        )
        if (
            digest != verified
            or profile_digest != verified_profile_digest
            or recorded_profile["protocol_sha256"] != digest
        ):
            raise ValueError("frozen protocol or profile changed")
        stage = "experiment_grid"
        runs = study.execute_grid(
            output, config, digest, assets, experiment, corpus, budget
        )
    except PHASE_ERRORS as exc:
        issues.append({"stage": stage, **legacy.failure(exc, stage)})
    finally:
        run_dir = output / "run"
        run_dir.mkdir()
        for spec in design["runs"]:
            if spec["id"] not in runs:
                runs[spec["id"]] = {
                    **study.run_result(spec),
                    "status": "blocked",
                    "failure": issues[-1] if issues else {"code": "incomplete_run"},
                }
        runtime_record = {
            "protocol_sha256": digest,
            "command": command,
            "cwd": str(Path.cwd()),
            "wall_seconds_through_measurement": perf_counter() - started,
            "process_peak_rss_bytes_through_measurement": legacy.peak_rss_bytes(),
            "source_changed_since_freeze": revision is not None
            and revision != _source_revision(),
        }
        try:
            measures = export(
                run_dir,
                config,
                design,
                runs,
                assets.get("basis_manifest.json", {}),
                runtime_record,
                profile,
                issues,
            )
        except PHASE_ERRORS as exc:
            issues.append({"stage": "export", **legacy.failure(exc, "export_failure")})
            raise
        finally:
            write_report(
                output / "execution.json",
                {
                    **runtime_record,
                    "total_wall_seconds": perf_counter() - started,
                    "process_cpu_seconds": process_time() - cpu_started,
                    "process_peak_rss_bytes": legacy.peak_rss_bytes(),
                    "phase_issues": issues,
                },
            )
    return measures["valid_runs"] == measures["planned_runs"] and not issues


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name, default in (
        ("--config", "configs/wikitext2_strong_baselines_v1.json"),
        ("--task016", "results/task016_independent_seed_study"),
        ("--task008", "results/task008_multiseed"),
        ("--corpus", "data/wikitext-2-raw-v1"),
        ("--full-manifest", "results/task007_predictive/dataset_manifest.json"),
        ("--output-dir", "results/task018_strong_baselines"),
    ):
        parser.add_argument(name, type=Path, default=ROOT / default)
    args = parser.parse_args(argv)
    command = sys.orig_argv if argv is None else [sys.argv[0], *argv]
    try:
        valid = execute(args, command)
    except PHASE_ERRORS as exc:
        parser.exit(1, f"Task 018 execution failed: {exc}\n")
    print(f"Saved Task 018 in {args.output_dir}", flush=True)
    if not valid:
        parser.exit(
            1, "Task 018 preserved invalid or blocked runs. See the failure audit.\n"
        )


if __name__ == "__main__":
    main()
