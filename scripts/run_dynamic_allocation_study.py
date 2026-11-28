"""Inspect, freeze, preflight, execute and audit the Task 025 evaluation."""

from time import perf_counter

# Charge scientific supervisor imports to its own phase.
PROCESS_STARTED = perf_counter()

import argparse
import json
import math
import shutil
import subprocess
import sys
from contextlib import contextmanager
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from reprocore.data.wikitext import sha256_file
from reprocore.optim.checkpoint import tensor_sha256
from reprocore.optim.dynamic_checkpoint import (
    _atomic_publish,
    _json_bytes,
    _publish_manifest,
    record_sha256,
)
from reprocore.optim.dynamic_runner import FrozenBatches
from reprocore.optim.dynamic_study import (
    RUN_SCHEMA,
    WARM_SCHEMA,
    ResourceBudget,
    ResourceStop,
    _archived,
    _bases_record,
    checkpoint_exact,
    dynamic_spec,
    replay_dynamic,
    restore_warm,
    run_arm,
    run_warm_start,
    selector_for,
    shared_initial,
    tree_bytes,
    validation_evaluator,
    warm_identity,
    worker_failure,
)
from reprocore.optim.dynamic_study_inputs import (
    FREEZE_SCHEMA,
    REFERENCE_V2,
    REFERENCE_V4,
    REFRESH_MODES,
    ROOT,
    V4_SCHEMA,
    StudyInputs,
    build_freeze,
    build_scientific_inputs,
    checkout_head,
    compare_v2,
    configure_runtime,
    environment,
    load_config,
    load_corpus,
    model_factory,
    model_layout,
    read_freeze,
    run_matrix,
    seal_freeze,
    validate_freeze,
    verify_frozen_runtime,
)
from reprocore.optim.dynamic_study_policy import (
    execution_binding,
    execution_deadline,
    load_execution_fields,
)
from reprocore.optim.dynamic_study_preflight import (
    DIAGNOSTIC_SECONDS,
    DIAGNOSTIC_WORKER_SECONDS,
    ESTIMATOR,
    PREFLIGHT_SCHEMA,
    SAMPLES,
    TIMING_BOUND,
    estimate_cohort,
    historical_measurements,
    operation_counts,
    workload,
)
from reprocore.optim.dynamic_study_report import (
    audit_execution_resources,
    audit_results,
    read_json,
    report_results,
)

DEFAULT = ROOT / "results/task025_dynamic_study/v6"
DIAGNOSTICS = DEFAULT.with_name("v6-diagnostics")
BENCHMARK_RECEIPT = "reprocore.task025.complete_role_measurement.v1"
APPROVAL_SCHEMA = "reprocore.task025.stage_b_approval.v1"
STOP_RECEIPT_BYTES = 1024


def emit(record):
    print(json.dumps(record, sort_keys=True, indent=2))


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, default=DEFAULT / "inputs")
    parser.add_argument("--reference-v2", type=Path, default=REFERENCE_V2)
    parser.add_argument("--corpus", type=Path, default=ROOT / "data/wikitext-2-raw-v1")
    parser.add_argument(
        "--historical-full",
        type=Path,
        default=ROOT / "results/task007_predictive/dataset_manifest.json",
    )
    parser.add_argument(
        "--historical-subset",
        type=Path,
        default=ROOT / "results/task008_multiseed/dataset_manifest.json",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("inspect", help="verify corpus access and print the planned grid")
    sub.add_parser(
        "compare-v2",
        help="reconstruct the science fields and compare them with the archived v2 seal",
    )
    sub.add_parser("freeze-inputs", help="seal a new Task 025 input bundle")
    sub.add_parser(
        "validate-freeze",
        help="check the seal against data, protocol, code and runtime",
    )
    preflight = sub.add_parser(
        "preflight",
        help="measure complete synthetic workload blocks against the v6 seal",
    )
    preflight.add_argument("--output", type=Path, default=DEFAULT / "preflight")
    diagnostic = sub.add_parser(
        "diagnose-preflight",
        help="measure synthetic blocks only on the pinned archived v4 metadata",
    )
    diagnostic.add_argument("--output", type=Path, required=True)
    benchmark = sub.add_parser("_benchmark-worker", help=argparse.SUPPRESS)
    benchmark.add_argument("--root", type=Path, required=True)
    benchmark.add_argument("--deadline", type=float, required=True)
    benchmark.add_argument("--role", required=True)
    benchmark.add_argument("--sample", choices=SAMPLES, required=True)
    benchmark.add_argument("--diagnostic-only", action="store_true")
    for cmd in ("prepare-warm-starts", "run-cohort"):
        entry = sub.add_parser(
            cmd,
            help="Stage B only, requires a separate approval and a passing preflight",
        )
        entry.add_argument("--output", type=Path, default=DEFAULT / "cohort")
        entry.add_argument("--approval", type=Path, required=True)
        entry.add_argument(
            "--preflight-record",
            type=Path,
            default=DEFAULT / "preflight/preflight.json",
        )
    for cmd in ("audit-results", "report"):
        entry = sub.add_parser(
            cmd, help="read the frozen grid and scientific result records"
        )
        entry.add_argument("--cohort", type=Path, default=DEFAULT / "cohort")
        entry.add_argument("--output", type=Path)
    worker = sub.add_parser("_worker", help=argparse.SUPPRESS)
    worker.add_argument(
        "operation", choices=("warm", "warm-replay", "share", "arm", "replay")
    )
    worker.add_argument("--root", type=Path, required=True)
    worker.add_argument("--deadline", type=float, required=True)
    worker.add_argument("--seed", type=int, required=True)
    worker.add_argument("--arm")
    worker.add_argument("--approval", type=Path)
    worker.add_argument("--preflight-record", type=Path)
    return parser.parse_args()


def verified(args, config, *, hardware_receipt=None):
    corpus = load_corpus(
        config, args.corpus, args.historical_full, args.historical_subset
    )
    return validate_freeze(
        args.bundle,
        config,
        corpus,
        args.reference_v2,
        hardware_receipt=hardware_receipt,
    )


@contextmanager
def _record_hardware(path):
    receipt = {"status": "INCOMPLETE"}
    try:
        yield receipt
    finally:
        _publish_manifest(path, receipt)


def _read_worker_hardware(path, timed_out):
    try:
        receipt = read_json(path)
    except FileNotFoundError:
        return {"status": "SUPERVISOR_TIMEOUT" if timed_out else "INCOMPLETE"}
    except (OSError, ValueError):
        return {"status": "FAILED", "reason": "unreadable hardware receipt"}
    if not isinstance(receipt, dict) or receipt.get("status") not in (
        "COMPLETE",
        "INCOMPLETE",
        "CONTRADICTORY",
        "FAILED",
    ):
        return {"status": "FAILED", "reason": "invalid hardware receipt"}
    return receipt


def gate(args, digest, bundle):
    binding = execution_binding(bundle)
    limits = binding["limits"]
    preflight_raw = args.preflight_record.read_bytes()
    approval_raw = args.approval.read_bytes()
    preflight = json.loads(preflight_raw)
    approval = json.loads(approval_raw)
    if not isinstance(preflight, dict) or not isinstance(approval, dict):
        raise TypeError("Stage B requires JSON objects for preflight and approval")
    projections = (
        preflight.get("estimated_wall_seconds"),
        preflight.get("holdout_projection_seconds"),
    )
    roles = workload(bundle, REFRESH_MODES)
    observations = preflight.get("observations", {})
    peak = preflight.get("peak_rss_bytes")
    artifacts = preflight.get("estimated_artifact_bytes")
    disk = preflight.get("available_disk_bytes")
    if (
        preflight.get("schema") != PREFLIGHT_SCHEMA
        or preflight.get("status") != "READY"
        or preflight.get("estimator") != ESTIMATOR
        or preflight.get("timing_bound") != TIMING_BOUND
        or preflight.get("sampling_plan") != list(SAMPLES)
        or preflight.get("synthetic_only") is not True
        or any(
            preflight.get(key) != bundle["execution_policy"][key]
            for key in ("safety_multiplier", "fixed_overhead_seconds")
        )
        or preflight.get("execution_policy_sha256")
        != binding["execution_policy_sha256"]
        or _json_bytes(preflight.get("limits")) != _json_bytes(limits)
        or preflight.get("source") != bundle["source"]
        or preflight.get("blockers") != []
        or preflight.get("resource_stop") is not None
        or (args.preflight_record.parent / "resource-stop.json").exists()
        or preflight.get("role_plan") != roles
        or preflight.get("counts")
        != operation_counts(roles, bundle["validation_batches"])
        or not isinstance(observations, dict)
        or observations.keys() != roles.keys()
        or any(
            not isinstance(panel, dict) or panel.keys() != set(SAMPLES)
            for panel in observations.values()
        )
        or type(peak) is not int
        or not 0 < peak < limits["rss_bytes"]
        or type(artifacts) is not int
        or type(disk) is not int
        or not 0 <= artifacts <= min(limits["artifact_bytes"], disk)
        or any(
            type(seconds) not in {int, float}
            or not 0 < seconds <= limits["wall_seconds"]
            for seconds in projections
        )
        or preflight.get("diagnostic_only") is not False
        or preflight.get("holdout_verified") is not True
        or preflight.get("freeze_sha256") != digest
    ):
        raise ValueError(
            "Stage B requires a successful preflight bound to the input freeze"
        )
    if (
        approval.get("schema") != APPROVAL_SCHEMA
        or approval.get("freeze_sha256") != digest
        or approval.get("preflight_sha256") != sha256(preflight_raw).hexdigest()
        or approval.get("execution_policy_sha256") != binding["execution_policy_sha256"]
        or _json_bytes(approval.get("limits")) != _json_bytes(limits)
        or approval.get("stage_b_authorized") is not True
        or not isinstance(approval.get("independent_reviewer"), str)
        or not approval["independent_reviewer"].strip()
    ):
        raise ValueError(
            "Stage B requires recorded independent review and authorization for this freeze and preflight"
        )
    return sha256(approval_raw).hexdigest()


def _invoke(args, operation, root, deadline, seed, arm=None, *, budget=None):
    name = "-".join((operation, str(seed), *([arm] if arm else [])))
    command = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--bundle",
        str(args.bundle.resolve()),
        "--reference-v2",
        str(args.reference_v2.resolve()),
        "--corpus",
        str(args.corpus.resolve()),
        "--historical-full",
        str(args.historical_full.resolve()),
        "--historical-subset",
        str(args.historical_subset.resolve()),
        "_worker",
        operation,
        "--root",
        str(root.resolve()),
        "--deadline",
        str(deadline),
        "--seed",
        str(seed),
    ]
    if arm:
        command.extend(("--arm", arm))
    if getattr(args, "approval", None):
        command.extend(
            (
                "--approval",
                str(args.approval.resolve()),
                "--preflight-record",
                str(args.preflight_record.resolve()),
            )
        )
    started = perf_counter()
    reason = None
    timed_out = False
    try:
        remaining = deadline - started
        if remaining <= 0:
            raise subprocess.TimeoutExpired(command, 0)
        result = subprocess.run(
            command,
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=remaining,
            check=False,
        )
        if result.returncode:
            reason = (
                result.stderr or result.stdout or f"worker exit {result.returncode}"
            ).strip()
        code = result.returncode
    except subprocess.TimeoutExpired:
        code, reason = 3, "aggregate wall clock ceiling reached in a worker"
        timed_out = True
    hardware = _read_worker_hardware(root / f"hardware-{name}.json", timed_out)
    if code == 0 and hardware["status"] != "COMPLETE":
        code, reason = 2, "worker returned without complete hardware verification"
    record = {
        "schema": RUN_SCHEMA,
        "operation": operation,
        "seed": seed,
        "arm": arm,
        "exit_code": code,
        "elapsed_seconds": perf_counter() - started,
        "reason": reason,
        "hardware_verification": hardware,
        "status": "RESOURCE_STOPPED" if code == 3 else "FAILED" if code else "COMPLETE",
    }
    if budget is None or code == 3:
        _publish_if_space(root, root / f"worker-{name}.json", record, budget)
    else:
        _publish_budgeted(root / f"worker-{name}.json", record, budget)
    return record


def _seed_dir(root, phase, seed):
    return root / phase / f"seed-{seed}"


def _warm_lock(root, bundle, digest, approval):
    if (root / "resource-stop.json").exists():
        raise ResourceStop("scientific execution already recorded a resource stop")
    path = root / "warm/lock.json"
    lock = read_json(path)
    if (
        lock["schema"] != WARM_SCHEMA
        or lock["freeze_sha256"] != digest
        or lock["approval_sha256"] != approval
        or set(lock["seeds"]) != set(map(str, bundle["config"]["initialization_seeds"]))
        or len({row["endpoint"]["model_sha256"] for row in lock["seeds"].values()})
        != len(lock["seeds"])
    ):
        raise ValueError(
            "Stage B requires the distinct and verified scientific warm-start seal"
        )
    for seed, row in lock["seeds"].items():
        seen = read_json(_seed_dir(root, "warm-replay", seed) / "warm.json")
        if (
            not seen.get("exact_replay")
            or not seen["endpoint"]["model_sha256"] == row["endpoint"]["model_sha256"]
        ):
            raise ValueError(
                f"missing exact independent warm-start replay for seed {seed}"
            )
    completion = read_json(root / "warm/completion.json")
    binding = execution_binding(bundle)
    if not all(
        completion.get(key) == value
        for key, value in {
            **binding,
            "freeze_sha256": digest,
            "approval_sha256": approval,
            "warm_lock_sha256": sha256_file(path),
        }.items()
    ):
        raise ValueError(
            "warm-start completion differs from the authorized execution policy"
        )
    elapsed = completion["elapsed_seconds"]
    execution_deadline(0, binding["limits"], elapsed)
    return {**lock, "elapsed_seconds": elapsed}


def _phase_deadline(record, identity, warm_elapsed=0):
    if any(record.get(key) != val for key, val in identity.items()):
        raise ValueError("worker phase differs from the authorized execution policy")
    started = record["started"]
    deadline = execution_deadline(started, identity["limits"], warm_elapsed)
    if started > perf_counter() or deadline != record.get("deadline"):
        raise ValueError(
            "worker phase deadline differs from the aggregate execution clock"
        )
    return deadline


def _warm_model(root, bundle, digest, inputs, seed, lock):
    record = lock["seeds"][str(seed)]["endpoint"]
    arm, step = restore_warm(
        _seed_dir(root, "warm", seed),
        record,
        warm_identity(bundle, digest, seed),
        bundle["config"],
        inputs.warm_start,
        restore_optimizer=False,
    )
    if step != bundle["config"]["training"]["max_steps"] or arm.optimizer.state:
        raise ValueError(
            "continuation requires the verified warm endpoint and fresh optimizer state"
        )
    return arm.model, record["model_sha256"]


def _shared_path(root, seed):
    return _seed_dir(root, "shared", seed)


def _save_shared(folder, bundle, inputs, model, warm_sha, budget, *, timing_rows=None):
    folder.mkdir()
    budget.check(publication_bytes=2 * 1024 * 1024)
    start = perf_counter()
    bases, record = shared_initial(bundle, inputs.continuation, model)
    calibrated = perf_counter()
    digest = _atomic_publish(
        folder / "bases.pt", lambda stream: torch.save(bases, stream)
    )
    _publish_manifest(
        folder / "shared.json",
        {
            **record,
            "warm_model_sha256": warm_sha,
            "sha256": digest,
            "peak_rss_bytes": budget_peak(),
        },
    )
    budget.check()
    budget.check_artifacts()
    if timing_rows is not None:
        finished = perf_counter()
        timing_rows.append(
            {
                "step": 0,
                "wall": finished - start,
                "calibration": calibrated - start,
                "checkpoint": finished - calibrated,
            }
        )


def budget_peak():
    from reprocore.optim.optimizer_study import peak_rss_bytes

    return peak_rss_bytes()


def _load_shared(folder, warm_sha):
    record = read_json(folder / "shared.json")
    bases = _archived(folder / "bases.pt", record["sha256"])
    if (
        record["warm_model_sha256"] != warm_sha
        or _bases_record(bases) != record["bases"]
    ):
        raise ValueError("shared step-zero bases do not match their sealed warm model")
    return bases, record["timing"]["elapsed_seconds"]


def _worker(args, config):
    operation, root, seed = args.operation, args.root, args.seed
    if _historical_output(root.resolve()):
        raise ValueError("archived result directories are read-only")
    name = "-".join((operation, str(seed), *([args.arm] if args.arm else [])))
    with _record_hardware(root / f"hardware-{name}.json") as hardware:
        bundle, digest, inputs = verified(args, config, hardware_receipt=hardware)
    if seed not in config["initialization_seeds"]:
        raise ValueError("worker seed outside the scientific cohort")
    approval = gate(args, digest, bundle)
    binding = execution_binding(bundle)
    warm = operation in {"warm", "warm-replay"}
    lock = None if warm else _warm_lock(root, bundle, digest, approval)
    deadline = _phase_deadline(
        read_json(root / ("warm/started.json" if warm else "started.json")),
        {**binding, "freeze_sha256": digest, "approval_sha256": approval},
        0 if warm else lock["elapsed_seconds"],
    )
    if args.deadline != deadline:
        raise ValueError(
            "worker deadline differs from the authorized supervisor deadline"
        )
    budget = ResourceBudget(root, binding["limits"], deadline)
    budget.check()
    budget.check_artifacts()
    code = _execute_role(
        bundle, digest, inputs, root, budget, operation, seed, args.arm, lock
    )
    if code == 0:
        budget.check()
        budget.check_artifacts()
    return code


def _execute_role(
    bundle,
    digest,
    inputs,
    root,
    budget,
    operation,
    seed,
    arm,
    lock,
    *,
    timing_rows=None,
):
    config = bundle["config"]
    if operation in {"warm", "warm-replay"}:
        folder = _seed_dir(root, operation, seed)
        with worker_failure(folder, "worker-failure.json"):
            run_warm_start(
                bundle,
                digest,
                inputs,
                seed,
                folder,
                budget,
                replay_from=_seed_dir(root, "warm", seed)
                if operation == "warm-replay"
                else None,
                timing_rows=timing_rows,
            )
        return 0
    if operation == "share":
        folder = _shared_path(root, seed)
        with worker_failure(folder, "worker-failure.json"):
            model, warm_sha = _warm_model(root, bundle, digest, inputs, seed, lock)
            _save_shared(
                folder, bundle, inputs, model, warm_sha, budget, timing_rows=timing_rows
            )
        return 0
    plan = next(
        row
        for row in bundle["run_matrix"]
        if row["seed"] == seed and row["arm"]["id"] == arm
    )
    folder = root / "runs" / plan["id"]
    if operation == "arm":

        def source():
            model, warm_sha = _warm_model(root, bundle, digest, inputs, seed, lock)
            bases, shared = (
                _load_shared(_shared_path(root, seed), warm_sha)
                if plan["arm"]["shared_basis"]
                else ({}, 0.0)
            )
            return model, bases, warm_sha, shared

        result = run_arm(bundle, digest, plan, inputs, folder, budget, source)
        if timing_rows is not None:
            timing_rows.extend(result["timing_rows"])
        return _exit_status(result["status"])
    if seed != config["replay"]["seed"] or plan["arm"]["mode"] not in REFRESH_MODES:
        raise ValueError(
            "replay only accepts the designated seed and refreshing policies"
        )
    outcome = read_json(folder / "result.json")
    if outcome["status"] != "COMPLETE":
        raise ValueError("designated replay requires a complete original arm")
    warm_sha = lock["seeds"][str(seed)]["endpoint"]["model_sha256"]
    spec = dynamic_spec(bundle, plan, inputs.continuation, warm_sha, digest)
    replay_dir = root / "replay" / plan["id"]
    with worker_failure(replay_dir, "worker-failure.json"):
        replay_dir.mkdir()
        cut = folder / f"step-{config['replay']['step']:08d}.json"
        endpoint = folder / f"step-{spec.settings.max_steps:08d}.json"
        for path in (cut, endpoint):
            archived = outcome["checkpoints"][str(read_json(path)["step"])]
            if sha256_file(path) != archived["sha256"]:
                raise ValueError(
                    "original continuation checkpoint manifest hash differs"
                )
        budget.check(publication_bytes=2 * 1024 * 1024)
        started = perf_counter()

        def factory():
            return model_factory(config)

        actual = replay_dynamic(
            cut,
            spec,
            inputs.continuation,
            factory,
            selector_for(config, plan),
            validation_evaluator(inputs, budget.check),
            replay_dir,
            budget.check,
            timing_rows=timing_rows,
        )
        exact = checkpoint_exact(actual, endpoint, spec, factory)
        _publish_manifest(
            replay_dir / "replay.json",
            {
                "schema": RUN_SCHEMA,
                "exact": exact,
                "run_id": plan["id"],
                "freeze_sha256": digest,
                "cut_step": config["replay"]["step"],
                "cut_sha256": sha256_file(cut),
                "original_endpoint_sha256": sha256_file(endpoint),
                "replay_endpoint_sha256": sha256_file(actual),
                "elapsed_seconds": perf_counter() - started,
                "peak_rss_bytes": budget_peak(),
            },
        )
        budget.check()
        budget.check_artifacts()
        return 0 if exact else 2


def _exit_status(status):
    return {"COMPLETE": 0, "RESOURCE_STOPPED": 3}.get(status, 2)


def _benchmark_source(archive):
    files = set(archive["source"]["files"])
    files.update(
        path.relative_to(ROOT).as_posix() for path in (ROOT / "reprocore").rglob("*.py")
    )
    hashes = {name: sha256_file(ROOT / name) for name in sorted(files)}
    return {
        "git_head": checkout_head(),
        "sha256": record_sha256(hashes),
        "files": hashes,
    }


def _synthetic_inputs(bundle, sample):
    config = bundle["config"]
    seed = config["pilot_seed"]
    if seed in config["initialization_seeds"]:
        raise ValueError("synthetic seed overlaps the scientific cohort")
    generator = torch.Generator(device="cpu").manual_seed(seed + SAMPLES.index(sample))
    width = config["model"]["context_length"]
    size = config["batch_size"]
    horizon = config["training"]["max_steps"]

    def batch(count):
        tokens = torch.randint(
            config["model"]["vocab_size"], (count, width + 1), generator=generator
        )
        return tokens[:, :-1].contiguous(), tokens[:, 1:].contiguous()

    sequences, remainder = divmod(config["validation_tokens"], width)
    full, tail = divmod(sequences, size)
    validation = [batch(size) for _ in range(full)]
    if tail:
        validation.append(batch(tail))
    if remainder or len(validation) != bundle["validation_batches"]:
        raise ValueError("synthetic validation dimensions differ from the freeze")
    warm = tuple(batch(size) for _ in range(horizon))
    inputs = StudyInputs(
        FrozenBatches(
            [batch(size) for _ in range(horizon)],
            {
                step: tuple(batch(size) for _ in range(3))
                for step in config["calibration_steps"]
            },
            validation,
        ),
        warm,
        record_sha256([tensor_sha256(y) for _, y in validation]),
        config["validation_tokens"],
    )
    # Full workload in a disposable namespace, with the original scientific config left intact.
    disposable = {
        **config,
        "initialization_seeds": [seed],
        "expected_runs": len(config["arms"]),
        "pilot_seed": -1,
        "replay": {**config["replay"], "seed": seed},
        "run_id_scheme": "synthetic-resource-seed-{seed}-{arm}",
    }
    hashes = inputs.hashes
    return {
        **bundle,
        "config": disposable,
        "batch_sha256": hashes,
        "run_matrix": run_matrix(disposable, bundle["layout"], hashes),
    }, inputs


def _benchmark_rows(rows, batches):
    for source in rows:
        if "step" not in source:
            continue
        row = {
            "step": source["step"],
            "wall": source["wall"],
            "update": "optimizer" in source,
        }
        for phase in ("calibration", "checkpoint"):
            if phase in source:
                row[phase] = source[phase]
        if "refresh_transaction" in source:
            row["calibration"] = sum(
                source.get(key, 0.0)
                for key in (
                    "extraction",
                    "fit",
                    "score",
                    "allocate",
                    "candidate_other",
                    "refresh_transaction",
                )
            )
        if "evaluation" in source:
            row.update(validation=source["evaluation"], validation_batches=batches)
        yield row


def _benchmark_audit(bundle, digest, root, budget, seed_count):
    """Time one full audit and its output against a cohort-shaped synthetic fixture."""
    config = bundle["config"]
    seed = config["initialization_seeds"][0]
    source_lock = read_json(root / "warm/lock.json")
    fixture_started = perf_counter()
    with TemporaryDirectory(dir=root) as directory:
        fixture = Path(directory)
        (fixture / "runs").mkdir()
        (fixture / "warm").mkdir()
        (fixture / "replay").symlink_to(root / "replay", target_is_directory=True)
        ids = range(seed, seed + seed_count)
        plans = []
        for alias in ids:
            for plan in bundle["run_matrix"]:
                folder = root / "runs" / plan["id"]
                run_id = config["run_id_scheme"].format(
                    seed=alias, arm=plan["arm"]["id"]
                )
                target = fixture / "runs" / run_id
                target.mkdir()
                for path in folder.iterdir():
                    if path.name != "result.json":
                        (target / path.name).symlink_to(path)
                result = read_json(folder / "result.json")
                _publish_manifest(
                    target / "result.json", {**result, "run_id": run_id, "seed": alias}
                )
                plans.append({**plan, "id": run_id, "seed": alias})
        _publish_manifest(
            fixture / "warm/lock.json",
            {
                "freeze_sha256": digest,
                "seeds": {str(alias): source_lock["seeds"][str(seed)] for alias in ids},
            },
        )
        fixture_bundle = {
            **bundle,
            "run_matrix": plans,
            "config": {
                **config,
                "initialization_seeds": list(ids),
                "expected_runs": len(plans),
            },
        }
        started = perf_counter()
        budget.check()
        audit = audit_results(fixture_bundle, digest, fixture)
        if audit["status_counts"]["COMPLETE"] != len(plans):
            raise ValueError(
                "synthetic audit did not complete the entire reporting fixture"
            )
        _publish_manifest(root / "audit.json", {**audit, "synthetic_benchmark": True})
        _publish_manifest(
            root / "report.json",
            {
                **report_results(fixture_bundle, audit),
                "synthetic_benchmark": True,
            },
        )
        _publish_manifest(
            root / "session.json",
            {
                "synthetic_benchmark": True,
                "workers": [
                    {"run_id": plan["id"], "status": "COMPLETE"} for plan in plans
                ],
            },
        )
        finished = perf_counter()
    return finished - started, started - fixture_started + perf_counter() - finished


def _benchmark_worker(args, config):
    root = args.root
    role, sample = args.role, args.sample
    folder = root / sample
    plan = read_json(root / "plan.json")
    rows = []
    work = fixture_seconds = 0.0
    code, failure = 2, None
    started = None
    try:
        if (
            role not in plan["roles"]
            or plan["diagnostic_only"] is not args.diagnostic_only
        ):
            raise ValueError("benchmark worker differs from predeclared plan")
        with _record_hardware(
            root / "receipts" / f"{sample}-{role}.hardware.json"
        ) as hardware:
            if args.diagnostic_only:
                bundle, digest = read_freeze(REFERENCE_V4, historical=True)
                verify_frozen_runtime(
                    config, bundle["runtime"], hardware_receipt=hardware
                )
                source = _benchmark_source(bundle)
                bundle = {**bundle, **load_execution_fields(ROOT, bundle["config"])}
            else:
                bundle, digest, _ = verified(args, config, hardware_receipt=hardware)
                source = bundle["source"]
        if digest != plan["freeze_sha256"] or source != plan["source"]:
            raise ValueError("benchmark source or freeze changed while measuring")
        binding = execution_binding(bundle)
        if args.diagnostic_only:
            expected_deadline = plan["started"] + DIAGNOSTIC_SECONDS
            deadline_matches = (
                math.isfinite(args.deadline)
                and args.deadline <= expected_deadline
                and args.deadline <= perf_counter() + DIAGNOSTIC_WORKER_SECONDS
            )
        else:
            expected_deadline = _phase_deadline(plan, binding)
            deadline_matches = args.deadline == expected_deadline
        if (
            not deadline_matches
            or expected_deadline != plan["deadline"]
            or any(plan.get(key) != value for key, value in binding.items())
        ):
            raise ValueError(
                "benchmark worker and preflight supervisor limits disagree"
            )
        budget = ResourceBudget(root, binding["limits"], args.deadline)
        budget.check()
        if role == "supervisor":
            code = 0
        else:
            seed_count = len(config["initialization_seeds"])
            bundle, inputs = _synthetic_inputs({**bundle, "source": source}, sample)
            digest = record_sha256(
                {
                    "kind": "synthetic-resource-only",
                    "sample": sample,
                    "inputs": inputs.hashes,
                    "source": source["sha256"],
                }
            )
            seed = config["pilot_seed"]
            started = perf_counter()
            if role == "audit":
                work, fixture_seconds = _benchmark_audit(
                    bundle, digest, folder, budget, seed_count
                )
                code = 0
            else:
                mode, _, arm = (
                    role.partition("-")
                    if role.startswith(("arm-", "replay-"))
                    else (role, "", None)
                )
                lock = (
                    read_json(folder / "warm/lock.json")
                    if mode in {"share", "arm", "replay"}
                    else None
                )
                code = _execute_role(
                    bundle,
                    digest,
                    inputs,
                    folder,
                    budget,
                    mode,
                    seed,
                    arm,
                    lock,
                    timing_rows=rows,
                )
                if role == "warm-replay" and code == 0:
                    _publish_manifest(
                        folder / "warm/lock.json",
                        {
                            "freeze_sha256": digest,
                            "synthetic_benchmark": True,
                            "seeds": {
                                str(seed): read_json(
                                    _seed_dir(folder, "warm", seed) / "warm.json"
                                )
                            },
                        },
                    )
            budget.check()
            budget.check_artifacts()
    except (
        OSError,
        RuntimeError,
        ValueError,
        TypeError,
        KeyError,
        StopIteration,
    ) as exc:
        failure = f"{type(exc).__name__}: {exc}"
        code = 3 if isinstance(exc, ResourceStop) else 2
    finally:
        if started is not None and role != "audit":
            work = perf_counter() - started
        _publish_manifest(
            root / "receipts" / f"{sample}-{role}.json",
            {
                "schema": BENCHMARK_RECEIPT,
                "role": role,
                "sample": sample,
                "status": "COMPLETE"
                if code == 0
                else "RESOURCE_STOPPED"
                if code == 3
                else "FAILED",
                "failure": failure,
                "work_seconds": work,
                "diagnostic_fixture_seconds": fixture_seconds,
                "peak_rss_bytes": budget_peak(),
                "timing_rows": list(_benchmark_rows(rows, plan["validation_batches"])),
                "raw_timing_rows": rows,
            },
        )
    return code


def _measure_role(args, root, sample, role, deadline, diagnostic_only):
    prefix = f"{sample}-{role}"
    folder = root / sample
    before = tree_bytes(folder)
    command = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--bundle",
        str(args.bundle.resolve()),
        "--reference-v2",
        str(args.reference_v2.resolve()),
        "--corpus",
        str(args.corpus.resolve()),
        "--historical-full",
        str(args.historical_full.resolve()),
        "--historical-subset",
        str(args.historical_subset.resolve()),
        "_benchmark-worker",
        "--root",
        str(root),
        "--sample",
        sample,
        "--role",
        role,
        "--deadline",
        str(deadline),
    ]
    if diagnostic_only:
        command.append("--diagnostic-only")
    timed_out = False
    with (root / "receipts" / f"{prefix}.terminal.log").open("xb") as log:
        started = perf_counter()
        try:
            result = subprocess.run(
                command,
                cwd=ROOT,
                stdout=log,
                stderr=subprocess.STDOUT,
                timeout=max(0.001, deadline - started),
                check=False,
            )
            code, reason = result.returncode, None
        except subprocess.TimeoutExpired:
            code, reason = 3, "benchmark wall-clock deadline"
            timed_out = True
        except OSError as exc:
            code, reason = 2, str(exc)
        elapsed = perf_counter() - started
    path = root / "receipts" / f"{prefix}.json"
    try:
        receipt = read_json(path) if path.is_file() else {}
        if not isinstance(receipt, dict):
            raise TypeError("expected a JSON object")
        _json_bytes(
            receipt
        )  # Reject invalid numbers before writing the derived process receipt.
    except (OSError, ValueError, TypeError) as exc:
        receipt, reason = {}, f"invalid benchmark receipt: {exc}"
    hardware = _read_worker_hardware(
        root / "receipts" / f"{prefix}.hardware.json", timed_out
    )
    if code == 0 and hardware["status"] != "COMPLETE":
        code = 2
        if reason is None:
            reason = "worker returned without complete hardware verification"
    if code != 0 or any(
        receipt.get(key) != value
        for key, value in {
            "schema": BENCHMARK_RECEIPT,
            "sample": sample,
            "role": role,
            "status": "COMPLETE",
        }.items()
    ):
        receipt = {**receipt, "status": "RESOURCE_STOPPED" if code == 3 else "FAILED"}
    record = {
        **receipt,
        "elapsed_seconds": elapsed,
        "exit_code": code,
        "artifact_bytes": tree_bytes(folder) - before,
        "process_failure": reason,
        "hardware_verification": hardware,
    }
    _publish_manifest(root / "receipts" / f"{prefix}.process.json", record)
    return record


def _historical_output(path):
    return any(
        path.is_relative_to(DEFAULT.with_name(name))
        for name in ("v1", "v2", "v3", "v4", "v5", "v5-diagnostics")
    )


def _preflight(args, bundle, digest, *, diagnostic_only, started=None):
    started = perf_counter() if started is None else started
    root = args.output.resolve()
    if diagnostic_only and not root.is_relative_to(DIAGNOSTICS):
        raise ValueError(f"diagnose-preflight output must be below {DIAGNOSTICS}")
    if _historical_output(root):
        raise ValueError("archived result directories are read-only")
    config = bundle["config"]
    binding = execution_binding(bundle)
    limits = binding["limits"]
    roles = workload(bundle, REFRESH_MODES)
    archive, archive_digest = read_freeze(REFERENCE_V4, historical=True)
    if archive["schema"] != V4_SCHEMA:
        raise ValueError("v4 timing archive is missing")
    history = historical_measurements(REFERENCE_V4.parent, archive_digest, roles)
    source = _benchmark_source(archive) if diagnostic_only else bundle["source"]
    root.parent.mkdir(parents=True, exist_ok=True)
    root.mkdir()
    (root / "receipts").mkdir()
    deadline = (
        started + DIAGNOSTIC_SECONDS
        if diagnostic_only
        else execution_deadline(started, limits)
    )
    budget = ResourceBudget(root, limits, deadline)
    _publish_manifest(
        root / "plan.json",
        {
            "estimator": ESTIMATOR,
            "diagnostic_only": diagnostic_only,
            "samples": SAMPLES,
            "roles": roles,
            "role_order": list(roles),
            "freeze_sha256": digest,
            "source": source,
            "validation_batches": bundle["validation_batches"],
            "synthetic_only": True,
            "diagnostic_worker_seconds": DIAGNOSTIC_WORKER_SECONDS
            if diagnostic_only
            else None,
            "timing_bound": TIMING_BOUND,
            **binding,
            "started": started,
            "deadline": deadline,
            "safety_multiplier": config["preflight"]["safety_multiplier"],
            "fixed_overhead_seconds": config["preflight"]["fixed_overhead_seconds"],
            "declared_at_utc": datetime.now(UTC).isoformat(),
        },
    )
    samples = {}
    stopped = None
    try:
        for sample in SAMPLES:
            folder = root / sample
            for phase in ("warm", "warm-replay", "shared", "runs", "replay"):
                (folder / phase).mkdir(parents=True, exist_ok=True)
            records = samples[sample] = {}
            for role in roles:
                budget.check()
                if role == "audit":
                    incomplete = [
                        name
                        for name in roles
                        if (
                            name in {"warm", "warm-replay"}
                            or name.startswith(("arm-", "replay-"))
                        )
                        and records.get(name, {}).get("status") != "COMPLETE"
                    ]
                    if incomplete:
                        record = {
                            "schema": BENCHMARK_RECEIPT,
                            "sample": sample,
                            "role": role,
                            "status": "FAILED",
                            "exit_code": None,
                            "failure": "audit not launched because benchmark dependencies were incomplete",
                            "failed_dependencies": incomplete,
                        }
                        _publish_manifest(
                            root / "receipts" / f"{sample}-{role}.process.json", record
                        )
                        records[role] = record
                        budget.check_artifacts()
                        continue
                role_deadline = (
                    min(deadline, perf_counter() + DIAGNOSTIC_WORKER_SECONDS)
                    if diagnostic_only
                    else deadline
                )
                records[role] = _measure_role(
                    args,
                    root,
                    sample,
                    role,
                    role_deadline,
                    diagnostic_only,
                )
                if records[role]["status"] == "RESOURCE_STOPPED":
                    raise ResourceStop(
                        f"{sample}/{role} reached benchmark resource limit"
                    )
                budget.check_artifacts()
        budget.check()
    except ResourceStop as exc:
        stopped = str(exc)
    result = estimate_cohort(
        bundle,
        roles,
        samples,
        history,
        disk_free=shutil.disk_usage(root).free,
        diagnostic_only=diagnostic_only,
        supervisor_rss=budget_peak(),
    )
    result.update(
        freeze_sha256=digest,
        source=source,
        elapsed_seconds=perf_counter() - started,
        resource_stop=stopped,
        synthetic_only=True,
    )
    receipt = root / "preflight.json"
    if stopped is None:
        try:
            _publish_budgeted(receipt, result, budget, terminal=True)
        except ResourceStop as exc:
            if receipt.exists():
                return _resource_stopped(root, binding, digest, exc, budget)
            stopped = str(exc)
    if stopped is not None:
        result["status"] = "BLOCKED"
        result["blockers"].append(stopped)
        result["resource_stop"] = stopped
        _publish_if_space(root, receipt, result, budget)
    emit(
        {
            key: value
            for key, value in result.items()
            if key
            not in {"role_plan", "role_bounds", "observations", "source", "historical"}
        }
    )
    return 0 if result["status"] == "READY" else 3


def _publish_budgeted(path, record, budget, *, terminal=False):
    raw = _json_bytes(record)
    # Keep space for a stop receipt if terminal publication overruns its deadline.
    budget.check(publication_bytes=len(raw) + (STOP_RECEIPT_BYTES if terminal else 0))
    digest = _atomic_publish(path, lambda stream: stream.write(raw))
    budget.check()
    budget.check_artifacts()
    return digest


def _publish_if_space(root, path, record, budget):
    if budget is None or (
        (size := len(_json_bytes(record))) <= shutil.disk_usage(root).free
        and tree_bytes(root) + size <= budget.limits["artifact_bytes"]
    ):
        _publish_manifest(path, record)


def _resource_stopped(root, binding, digest, exc, budget):
    record = {
        "schema": RUN_SCHEMA,
        **binding,
        "freeze_sha256": digest,
        "status": "RESOURCE_STOPPED",
        "reason": str(exc).encode("ascii", "backslashreplace").decode()[:160],
    }
    _publish_if_space(root, root / "resource-stop.json", record, budget)
    emit(record)
    return 3


def _execution_identity(bundle, digest, approval):
    return {
        **execution_binding(bundle),
        "freeze_sha256": digest,
        "approval_sha256": approval,
    }


def _prepare_warm(args, bundle, digest, started):
    config = bundle["config"]
    approval = gate(args, digest, bundle)
    identity = _execution_identity(bundle, digest, approval)
    root = args.output.resolve()
    if _historical_output(root):
        raise ValueError("archived result directories are read-only")
    root.parent.mkdir(parents=True, exist_ok=True)
    root.mkdir()
    for phase in ("warm", "warm-replay"):
        (root / phase).mkdir()
    deadline = execution_deadline(started, identity["limits"])
    budget = ResourceBudget(root, identity["limits"], deadline)
    seeds = {}
    try:
        _publish_budgeted(
            root / "warm/started.json",
            {**identity, "started": started, "deadline": deadline},
            budget,
        )
        for seed in config["initialization_seeds"]:
            for operation in ("warm", "warm-replay"):
                budget.check()
                job = _invoke(args, operation, root, deadline, seed, budget=budget)
                if job["exit_code"] == 3:
                    raise ResourceStop(
                        job["reason"] or "warm worker reached a resource ceiling"
                    )
                if job["exit_code"]:
                    emit(job)
                    return job["exit_code"]
            seeds[str(seed)] = read_json(_seed_dir(root, "warm", seed) / "warm.json")
        if len({row["initial_model_sha256"] for row in seeds.values()}) != len(seeds):
            raise ValueError("warm starts are not independently initialized")
        lock_sha = _publish_budgeted(
            root / "warm/lock.json",
            {
                "schema": WARM_SCHEMA,
                **identity,
                "sealed_at_utc": datetime.now(UTC).isoformat(),
                "seeds": seeds,
            },
            budget,
        )
        _publish_budgeted(
            root / "warm/completion.json",
            {
                **identity,
                "warm_lock_sha256": lock_sha,
                "elapsed_seconds": perf_counter() - started,
                "peak_supervisor_rss_bytes": budget_peak(),
            },
            budget,
            terminal=True,
        )
    except ResourceStop as exc:
        return _resource_stopped(root, identity, digest, exc, budget)
    return 0


def _record_run_worker_failure(root, plan, job, digest, budget):
    folder = root / "runs" / plan["id"]
    if job["exit_code"] and not (folder / "result.json").is_file():
        folder.mkdir(exist_ok=True)
        _publish_if_space(
            root,
            folder / "worker-failure.json",
            {
                "schema": RUN_SCHEMA,
                "run_id": plan["id"],
                "seed": plan["seed"],
                "arm": plan["arm"],
                "freeze_sha256": digest,
                "status": job["status"],
                "phase": "isolated worker",
                "reason": job["reason"],
            },
            budget,
        )


def _cohort(args, bundle, digest, started):
    config = bundle["config"]
    approval = gate(args, digest, bundle)
    identity = _execution_identity(bundle, digest, approval)
    root = args.output.resolve()
    if _historical_output(root):
        raise ValueError("archived result directories are read-only")
    lock = _warm_lock(root, bundle, digest, approval)
    deadline = execution_deadline(started, identity["limits"], lock["elapsed_seconds"])
    (root / "runs").mkdir()
    (root / "shared").mkdir()
    (root / "replay").mkdir()
    budget = ResourceBudget(root, identity["limits"], deadline)
    jobs = []
    try:
        _publish_budgeted(
            root / "started.json",
            {**identity, "started": started, "deadline": deadline, "status": "RUNNING"},
            budget,
        )
        for seed in config["initialization_seeds"]:
            budget.check()
            ready = _invoke(args, "share", root, deadline, seed, budget=budget)
            jobs.append(ready)
            if ready["exit_code"] == 3:
                raise ResourceStop(ready["reason"])
            for base in bundle["run_matrix"]:
                if base["seed"] != seed:
                    continue
                budget.check()
                arm = base["arm"]
                if ready["exit_code"] and arm["shared_basis"]:
                    job = {
                        **ready,
                        "reason": f"shared step-0 calibration failed: {ready['reason']}",
                    }
                else:
                    job = _invoke(
                        args, "arm", root, deadline, seed, arm["id"], budget=budget
                    )
                jobs.append(job)
                _record_run_worker_failure(root, base, job, digest, budget)
                if job["exit_code"] == 3:
                    raise ResourceStop(
                        job["reason"]
                        or "isolated arm reached a frozen resource ceiling"
                    )
        for arm in config["arms"]:
            if arm["mode"] in REFRESH_MODES:
                budget.check()
                job = _invoke(
                    args,
                    "replay",
                    root,
                    deadline,
                    config["replay"]["seed"],
                    arm["id"],
                    budget=budget,
                )
                jobs.append(job)
                if job["exit_code"] == 3:
                    raise ResourceStop(
                        job["reason"] or "replay reached a frozen resource ceiling"
                    )
        evidence = audit_results(bundle, digest, root, check=budget.check)
        _publish_budgeted(root / "audit.json", evidence, budget)
        _publish_budgeted(
            root / "report.json", report_results(bundle, evidence), budget
        )
        _publish_budgeted(
            root / "session.json",
            {
                "schema": RUN_SCHEMA,
                **identity,
                "workers": jobs,
                "warm_elapsed_seconds": lock["elapsed_seconds"],
                "continuation_session_seconds": perf_counter() - started,
                "peak_supervisor_rss_bytes": budget_peak(),
                "artifact_bytes_before_session_record": tree_bytes(root),
            },
            budget,
            terminal=True,
        )
        if not audit_execution_resources(bundle, digest, root)["compliant"]:
            raise ResourceStop(
                "final resource evidence is incomplete or exceeds the execution policy"
            )
        budget.check()
        budget.check_artifacts()
    except ResourceStop as exc:
        return _resource_stopped(root, identity, digest, exc, budget)
    emit(evidence["status_counts"])
    return 0 if evidence["status_counts"]["COMPLETE"] == config["expected_runs"] else 2


def main(started=None):
    started = perf_counter() if started is None else started
    args = arguments()
    try:
        config = load_config()
        if args.command in {"audit-results", "report"}:
            bundle, digest = read_freeze(args.bundle, historical=True)
            result = audit_results(bundle, digest, args.cohort)
            if bundle["schema"] == FREEZE_SCHEMA:
                result["resource_compliance"] = audit_execution_resources(
                    bundle, digest, args.cohort
                )
            if args.command == "report":
                result = report_results(bundle, result)
            if args.output:
                if _historical_output(args.output.resolve()):
                    raise ValueError("archived result directories are read-only")
                if args.output.exists():
                    raise FileExistsError(
                        f"report output already exists: {args.output}"
                    )
                _publish_manifest(args.output, result)
            else:
                emit(result)
            return 0
        configure_runtime(config)
        if args.command == "_benchmark-worker":
            return _benchmark_worker(args, config)
        if args.command == "diagnose-preflight":
            bundle, digest = read_freeze(REFERENCE_V4, historical=True)
            bundle = {**bundle, **load_execution_fields(ROOT, bundle["config"])}
            return _preflight(
                args, bundle, digest, diagnostic_only=True, started=started
            )
        if args.command == "_worker":
            return _worker(args, config)
        if args.command == "inspect":
            layout = model_layout(config)
            record = {
                "config": config,
                "source": {
                    "kind": "working_tree_inspection",
                    "base_git_head": checkout_head(),
                },
                "runtime": environment(config),
                "layout": layout,
                "runs": run_matrix(config, layout),
            }
            try:
                corpus = load_corpus(
                    config, args.corpus, args.historical_full, args.historical_subset
                )
                record["corpus"] = corpus.manifest
            except (OSError, ValueError) as exc:
                emit({**record, "status": "BLOCKED", "reason": str(exc)})
                return 2
            emit({**record, "status": "VERIFIED"})
            return 0
        if args.command == "compare-v2":
            corpus = load_corpus(
                config, args.corpus, args.historical_full, args.historical_subset
            )
            scientific, _ = build_scientific_inputs(config, corpus)
            comparison = compare_v2(scientific, args.reference_v2)
            emit({"status": "MATCH", "authority": "comparison_only", **comparison})
            return 0
        if args.command == "freeze-inputs":
            if _historical_output(args.bundle.resolve()):
                raise ValueError("archived result directories are read-only")
            if args.bundle.exists():
                raise FileExistsError(
                    f"frozen input directory already exists: {args.bundle}"
                )
            corpus = load_corpus(
                config, args.corpus, args.historical_full, args.historical_subset
            )
            bundle, _ = build_freeze(config, corpus, args.reference_v2)
            args.bundle.parent.mkdir(parents=True, exist_ok=True)
            digest = seal_freeze(args.bundle, bundle, args.reference_v2)
            emit(
                {
                    "status": "SEALED",
                    "path": str(args.bundle.resolve()),
                    "freeze_sha256": digest,
                }
            )
            return 0
        bundle, digest, _ = verified(args, config)
        if args.command == "validate-freeze":
            emit(
                {
                    "status": "VERIFIED",
                    "freeze_sha256": digest,
                    "planned_runs": len(bundle["run_matrix"]),
                }
            )
            return 0
        if args.command == "preflight":
            return _preflight(
                args, bundle, digest, diagnostic_only=False, started=started
            )
        if args.command == "prepare-warm-starts":
            return _prepare_warm(args, bundle, digest, started)
        return _cohort(args, bundle, digest, started)
    except (
        OSError,
        ValueError,
        RuntimeError,
        TypeError,
        KeyError,
        StopIteration,
    ) as exc:
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        return 3 if isinstance(exc, ResourceStop) else 2


if __name__ == "__main__":
    sys.exit(main(PROCESS_STARTED))
