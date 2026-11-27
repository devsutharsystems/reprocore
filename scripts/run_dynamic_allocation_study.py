"""Inspect, freeze, preflight, execute and audit the Task 025 evaluation."""

import argparse
import json
import shutil
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from statistics import median, quantiles
from time import perf_counter

import torch

from reprocore.data.wikitext import sha256_file
from reprocore.optim.dynamic_checkpoint import (
    _atomic_publish,
    _publish_manifest,
)
from reprocore.optim.dynamic_study import (
    PREFLIGHT_SCHEMA,
    RUN_SCHEMA,
    WARM_SCHEMA,
    ResourceBudget,
    ResourceStop,
    _archived,
    _bases_record,
    checkpoint_exact,
    dynamic_spec,
    estimate_cohort,
    model_digest,
    replay_dynamic,
    restore_warm,
    run_arm,
    run_warm_start,
    selector_for,
    shared_initial,
    synthetic_validation_timing,
    tree_bytes,
    validation_evaluator,
    warm_arm,
    warm_identity,
    worker_failure,
)
from reprocore.optim.dynamic_study_inputs import (
    REFERENCE_V2,
    REFRESH_MODES,
    ROOT,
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
    random_streams,
    read_freeze,
    run_matrix,
    seal_freeze,
    validate_freeze,
)
from reprocore.optim.dynamic_study_report import (
    audit_results,
    read_json,
    report_results,
)

DEFAULT = ROOT / "results/task025_dynamic_study/v3"
APPROVAL_SCHEMA = "reprocore.task025.stage_b_approval.v1"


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
        "preflight", help="run the bounded throwaway pilot in new output"
    )
    preflight.add_argument("--output", type=Path, default=DEFAULT / "preflight")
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
        "operation", choices=("pilot", "warm", "warm-replay", "share", "arm", "replay")
    )
    worker.add_argument("--root", type=Path, required=True)
    worker.add_argument("--deadline", type=float, required=True)
    worker.add_argument("--seed", type=int, required=True)
    worker.add_argument("--arm")
    worker.add_argument("--approval", type=Path)
    worker.add_argument("--preflight-record", type=Path)
    return parser.parse_args()


def verified(args, config):
    corpus = load_corpus(
        config, args.corpus, args.historical_full, args.historical_subset
    )
    return validate_freeze(args.bundle, config, corpus, args.reference_v2)


def gate(args, digest):
    preflight = read_json(args.preflight_record)
    approval = read_json(args.approval)
    if (
        preflight.get("schema") != PREFLIGHT_SCHEMA
        or preflight.get("status") != "READY"
        or preflight.get("freeze_sha256") != digest
    ):
        raise ValueError(
            "Stage B requires a successful preflight bound to the input freeze"
        )
    if (
        approval.get("schema") != APPROVAL_SCHEMA
        or approval.get("freeze_sha256") != digest
        or approval.get("preflight_sha256") != sha256_file(args.preflight_record)
        or approval.get("stage_b_authorized") is not True
        or not isinstance(approval.get("independent_reviewer"), str)
        or not approval["independent_reviewer"].strip()
    ):
        raise ValueError(
            "Stage B requires recorded independent review and authorization for this freeze and preflight"
        )
    return sha256_file(args.approval)


def _invoke(args, operation, root, deadline, seed, arm=None):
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
    name = "-".join((operation, str(seed), *([arm] if arm else [])))
    record = {
        "schema": RUN_SCHEMA,
        "operation": operation,
        "seed": seed,
        "arm": arm,
        "exit_code": code,
        "elapsed_seconds": perf_counter() - started,
        "reason": reason,
        "status": "RESOURCE_STOPPED" if code == 3 else "FAILED" if code else "COMPLETE",
    }
    _publish_manifest(root / f"worker-{name}.json", record)
    return record


def _seed_dir(root, phase, seed):
    return root / phase / f"seed-{seed}"


def _warm_lock(root, bundle, digest, approval):
    lock = read_json(root / "warm/lock.json")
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
    return lock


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


def _save_shared(folder, bundle, inputs, model, warm_sha, budget):
    folder.mkdir()
    budget.check(publication_bytes=2 * 1024 * 1024)
    bases, record = shared_initial(bundle, inputs.continuation, model)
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
    budget = ResourceBudget(root, config["limits"], args.deadline)
    budget.check()
    bundle, digest, inputs = verified(args, config)
    budget.check()
    if operation == "pilot":
        if seed != config["pilot_seed"]:
            raise ValueError("pilot only accepts the throwaway seed")
        with worker_failure(root, f"pilot-{args.arm}-failure.json"):
            model = warm_arm(config, seed).model
            warm_sha = model_digest(_model_payload_for(model))
            if args.arm == "shared":
                _save_shared(
                    _shared_path(root, seed), bundle, inputs, model, warm_sha, budget
                )
                return 0
            if args.arm == "validation":
                result = synthetic_validation_timing(
                    config, config["preflight"]["synthetic_validation_batches"], budget
                )
                _publish_manifest(root / "synthetic-validation-timing.json", result)
                return 0
            arm = next(a for a in config["arms"] if a["id"] == args.arm)
            plan = {
                "id": f"pilot-seed-{seed}-{args.arm}",
                "seed": seed,
                "arm": arm,
                "random_streams": random_streams(config, arm, seed, bundle["layout"]),
            }
            result = run_arm(
                bundle,
                digest,
                plan,
                inputs,
                root / "pilot" / args.arm,
                budget,
                lambda: (model, *_pilot_source(root, seed, warm_sha, arm)),
                pilot=True,
            )
            return _exit_status(result["status"])

    if seed not in config["initialization_seeds"]:
        raise ValueError("worker seed outside the scientific cohort")
    approval = gate(args, digest)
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
            )
        return 0
    lock = _warm_lock(root, bundle, digest, approval)
    if operation == "share":
        folder = _shared_path(root, seed)
        with worker_failure(folder, "worker-failure.json"):
            model, warm_sha = _warm_model(root, bundle, digest, inputs, seed, lock)
            _save_shared(folder, bundle, inputs, model, warm_sha, budget)
        return 0
    plan = next(
        row
        for row in bundle["run_matrix"]
        if row["seed"] == seed and row["arm"]["id"] == args.arm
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


def _model_payload_for(model):
    from reprocore.optim.dynamic_checkpoint import _model_payload

    return _model_payload(model)


def _pilot_source(root, seed, warm_sha, arm):
    bases, elapsed = (
        _load_shared(_shared_path(root, seed), warm_sha)
        if arm["shared_basis"]
        else ({}, 0.0)
    )
    return bases, warm_sha, elapsed


def _exit_status(status):
    return {"COMPLETE": 0, "RESOURCE_STOPPED": 3}.get(status, 2)


def _preflight(args, bundle, digest, parent_verification_seconds):
    root = args.output
    root.parent.mkdir(parents=True, exist_ok=True)
    root.mkdir()
    (root / "pilot").mkdir()
    (root / "shared").mkdir()
    config = bundle["config"]
    seed = config["pilot_seed"]
    started = perf_counter()
    deadline = started + config["limits"]["wall_seconds"]
    names = ["shared", "validation", *(arm["id"] for arm in config["arms"])]
    jobs = []
    for name in names:
        job = _invoke(args, "pilot", root, deadline, seed, name)
        jobs.append(job)
        if job["exit_code"]:
            break
    record = {
        "schema": PREFLIGHT_SCHEMA,
        "freeze_sha256": digest,
        "label": "NON-SCIENTIFIC PREFLIGHT",
        "pilot_seed": seed,
        "workers": jobs,
        "elapsed_seconds": perf_counter() - started,
    }
    if jobs[-1]["exit_code"]:
        failed = root / "pilot" / jobs[-1]["arm"] / "result.json"
        recorded_reason = read_json(failed).get("reason") if failed.is_file() else None
        result = {
            **record,
            "status": "BLOCKED",
            "reason": recorded_reason
            or jobs[-1]["reason"]
            or f"failed pilot path {jobs[-1]['arm']}",
        }
    else:
        runs = {
            arm["id"]: read_json(root / "pilot" / arm["id"] / "result.json")
            for arm in config["arms"]
        }
        validation = read_json(root / "synthetic-validation-timing.json")
        shared = read_json(_shared_path(root, seed) / "shared.json")
        n = len(config["initialization_seeds"])
        refreshing = {a["id"] for a in config["arms"] if a["mode"] in REFRESH_MODES}
        checkpoint_paths = {
            name: root
            / "pilot"
            / name
            / next(iter(row["checkpoints"].values()))["file"]
            for name, row in runs.items()
        }
        checkpoint_sizes = {
            name: path.stat().st_size for name, path in checkpoint_paths.items()
        }
        counts = {name: n + (n + 1 if name in refreshing else 0) for name in runs}
        counts["restarted_adamw"] += (
            3 * n
        )  # warm midpoint, warm endpoint, replay endpoint
        checkpoints = sum(counts.values())
        snapshot_bytes = sum(
            counts[name] * size for name, size in checkpoint_sizes.items()
        )
        # The longest scientific history has 16 times as many updates and 3 times
        # as many refreshes as a pilot. Reserve a second copy of the expanded logs
        # for the audit, plus headroom for checkpoint history and write metadata.
        horizon_multiple = (
            config["training"]["max_steps"] // config["preflight"]["updates"]
        )
        expanded_logs = (
            2
            * n
            * horizon_multiple
            * sum(
                (root / "pilot" / name / "result.json").stat().st_size for name in runs
            )
        )
        projected_artifacts = snapshot_bytes + snapshot_bytes // 4 + expanded_logs
        audit_started = perf_counter()
        for path in checkpoint_paths.values():
            sha256_file(path)
        json.dumps(runs, allow_nan=False)
        evidence = audit_results(bundle, digest, root / "unused-scientific-results")
        report_results(bundle, evidence)
        report_seconds = (perf_counter() - audit_started) * max(
            horizon_multiple, checkpoints / len(runs)
        )
        refresh_count = len(refreshing)
        setup_by_arm = {
            job["arm"]: max(
                0.0,
                job["elapsed_seconds"] - runs[job["arm"]]["timing"]["elapsed_seconds"],
            )
            for job in jobs
            if job["arm"] in runs
        }
        setup_values = list(setup_by_arm.values())
        process_setup = max(setup_values)
        first_quartile, _, third_quartile = quantiles(
            setup_values, n=4, method="inclusive"
        )
        scientific_workers = 3 * n + n * len(runs) + refresh_count
        result = {
            **record,
            **estimate_cohort(
                bundle,
                runs,
                validation,
                shared,
                disk_free=shutil.disk_usage(root).free,
                artifact_bytes=projected_artifacts,
                reporting_seconds=report_seconds,
            ),
            "checkpoint_sizes_bytes": checkpoint_sizes,
            "checkpoint_count": checkpoints,
            "checkpoint_count_by_arm": counts,
            "checkpoint_core_bytes": snapshot_bytes,
            "expanded_artifact_log_allowance_bytes": expanded_logs,
            "worker_process_setup_high_seconds": process_setup,
            "worker_process_setup_seconds_by_arm": setup_by_arm,
            "worker_process_setup_distribution_seconds": {
                "min": min(setup_values),
                "p25": first_quartile,
                "median": median(setup_values),
                "p75": third_quartile,
                "max": process_setup,
            },
            "estimated_artifact_headroom_bytes": config["limits"]["artifact_bytes"]
            - projected_artifacts,
            "scientific_worker_count": scientific_workers,
            "shared_startup_peak_rss_bytes": shared["peak_rss_bytes"],
            "preflight_artifact_bytes": tree_bytes(root),
        }
        result["phase_seconds"]["worker_setup"] = process_setup * scientific_workers
        # Warm-start and continuation supervisors each perform input verification.
        result["phase_seconds"]["supervisor_verification"] = (
            2 * parent_verification_seconds
        )
        result["estimated_wall_seconds"] += (
            result["phase_seconds"]["worker_setup"]
            + result["phase_seconds"]["supervisor_verification"]
        ) * result["safety_multiplier"]
        limit_reasons = []
        if result["estimated_wall_seconds"] > config["limits"]["wall_seconds"]:
            limit_reasons.append("projected aggregate runtime exceeds frozen ceiling")
        if (
            max(result["peak_isolated_rss_bytes"], shared["peak_rss_bytes"])
            >= config["limits"]["rss_bytes"]
        ):
            limit_reasons.append(
                "a pilot worker reached the frozen per-process RSS ceiling"
            )
        if projected_artifacts > min(
            result["available_disk_bytes"], config["limits"]["artifact_bytes"]
        ):
            limit_reasons.append(
                "projected artifact bytes exceed frozen allowance or available disk"
            )
        if limit_reasons:
            result.update(status="BLOCKED", blockers=limit_reasons)
    _publish_manifest(root / "preflight.json", result)
    emit(result)
    return 0 if result["status"] == "READY" else 3


def _prepare_warm(args, bundle, digest, started):
    approval = gate(args, digest)
    config = bundle["config"]
    root = args.output
    root.parent.mkdir(parents=True, exist_ok=True)
    root.mkdir()
    for phase in ("warm", "warm-replay"):
        (root / phase).mkdir()
    deadline = started + config["limits"]["wall_seconds"]
    seeds = {}
    for seed in config["initialization_seeds"]:
        for operation in ("warm", "warm-replay"):
            job = _invoke(args, operation, root, deadline, seed)
            if job["exit_code"]:
                emit(job)
                return job["exit_code"]
        seeds[str(seed)] = read_json(_seed_dir(root, "warm", seed) / "warm.json")
    for field in ("initial_model_sha256",):
        if len({row[field] for row in seeds.values()}) != len(seeds):
            raise ValueError("warm starts are not independently initialized")
    _publish_manifest(
        root / "warm/lock.json",
        {
            "schema": WARM_SCHEMA,
            "freeze_sha256": digest,
            "approval_sha256": approval,
            "sealed_at_utc": datetime.now(UTC).isoformat(),
            "seeds": seeds,
            "elapsed_seconds": perf_counter() - started,
        },
    )
    return 0


def _record_run_worker_failure(root, plan, job, digest):
    folder = root / "runs" / plan["id"]
    if job["exit_code"] and not (folder / "result.json").is_file():
        folder.mkdir(exist_ok=True)
        _publish_manifest(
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
        )


def _cohort(args, bundle, digest, started):
    approval = gate(args, digest)
    config = bundle["config"]
    root = args.output
    lock = _warm_lock(root, bundle, digest, approval)
    deadline = started + config["limits"]["wall_seconds"] - lock["elapsed_seconds"]
    (root / "runs").mkdir()
    (root / "shared").mkdir()
    (root / "replay").mkdir()
    budget = ResourceBudget(root, config["limits"], deadline)
    _publish_manifest(
        root / "started.json",
        {"schema": RUN_SCHEMA, "freeze_sha256": digest, "status": "RUNNING"},
    )
    jobs = []
    try:
        for seed in config["initialization_seeds"]:
            budget.check()
            ready = _invoke(args, "share", root, deadline, seed)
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
                    job = _invoke(args, "arm", root, deadline, seed, arm["id"])
                jobs.append(job)
                _record_run_worker_failure(root, base, job, digest)
                if job["exit_code"] == 3:
                    raise ResourceStop(
                        job["reason"]
                        or "isolated arm reached a frozen resource ceiling"
                    )
        for arm in config["arms"]:
            if arm["mode"] in REFRESH_MODES:
                budget.check()
                job = _invoke(
                    args, "replay", root, deadline, config["replay"]["seed"], arm["id"]
                )
                jobs.append(job)
                if job["exit_code"] == 3:
                    raise ResourceStop(
                        job["reason"] or "replay reached a frozen resource ceiling"
                    )
    except ResourceStop as exc:
        _publish_manifest(
            root / "resource-stop.json",
            {"schema": RUN_SCHEMA, "status": "RESOURCE_STOPPED", "reason": str(exc)},
        )
    evidence = audit_results(bundle, digest, root)
    _publish_manifest(root / "audit.json", evidence)
    _publish_manifest(root / "report.json", report_results(bundle, evidence))
    _publish_manifest(
        root / "session.json",
        {
            "schema": RUN_SCHEMA,
            "freeze_sha256": digest,
            "workers": jobs,
            "warm_elapsed_seconds": lock["elapsed_seconds"],
            "continuation_session_seconds": perf_counter() - started,
            "artifact_bytes_before_session_record": tree_bytes(root),
        },
    )
    emit(evidence["status_counts"])
    if (
        (root / "resource-stop.json").is_file()
        or perf_counter() >= deadline
        or tree_bytes(root) > config["limits"]["artifact_bytes"]
    ):
        return 3
    return 0 if evidence["status_counts"]["COMPLETE"] == config["expected_runs"] else 2


def main():
    started = perf_counter()
    args = arguments()
    try:
        config = load_config()
        if args.command in {"audit-results", "report"}:
            bundle, digest = read_freeze(args.bundle, historical=True)
            result = audit_results(bundle, digest, args.cohort)
            if args.command == "report":
                result = report_results(bundle, result)
            if args.output:
                if args.output.exists():
                    raise FileExistsError(
                        f"report output already exists: {args.output}"
                    )
                _publish_manifest(args.output, result)
            else:
                emit(result)
            return 0
        configure_runtime(config)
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
            return _preflight(args, bundle, digest, perf_counter() - started)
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
    sys.exit(main())
