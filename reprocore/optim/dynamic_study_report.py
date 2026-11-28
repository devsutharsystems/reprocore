"""Read-only audit and preregistered descriptive analysis for Task 025."""

import json
import math
from statistics import mean, stdev

from reprocore.data.wikitext import sha256_file

from .dynamic_study import RUN_SCHEMA, reconcile_timing, tree_bytes
from .dynamic_study_inputs import REFRESH_MODES
from .dynamic_study_policy import execution_binding, execution_deadline

RANDOM_ARMS = ("dynamic_random_r1", "dynamic_random_r2")
STATUSES = {
    "PLANNED",
    "RUNNING",
    "COMPLETE",
    "FAILED",
    "RESOURCE_STOPPED",
    "INVALIDATED",
}


def read_json(path):
    return json.loads(path.read_bytes())


def _complete_row(plan, result, bundle, digest, directory, warm_lock):
    config, arm = bundle["config"], plan["arm"]
    warm = warm_lock.get(str(plan["seed"]), {})
    expected = {
        "schema": RUN_SCHEMA,
        "run_id": plan["id"],
        "seed": plan["seed"],
        "arm": arm,
        "freeze_sha256": digest,
        "batch_sha256": bundle["batch_sha256"],
        "completed_updates": config["training"]["max_steps"],
        "pilot": False,
        "warm_model_sha256": warm.get("endpoint", {}).get("model_sha256"),
    }
    if expected["warm_model_sha256"] is None or any(
        result.get(k) != v for k, v in expected.items()
    ):
        raise ValueError("run provenance, warm-start seal, batch or cursor mismatch")
    quality = result["quality"]
    if [row["step"] for row in quality] != plan["evaluation_steps"] or any(
        row["target_tokens"] != plan["validation_tokens"]
        or row["targets_sha256"] != bundle["batch_sha256"]["validation_targets"]
        or not math.isfinite(row["loss_nats_per_token"])
        or row["loss_nats_per_token"] < 0
        for row in quality
    ):
        raise ValueError("validation schedule, loss or token population differs")
    if (
        reconcile_timing(result["timing_rows"], result["timing"]["elapsed_seconds"])
        != result["timing"]
    ):
        # JSON sorts object keys, so compare floating subtotals within summation tolerance.
        recomputed = reconcile_timing(
            result["timing_rows"], result["timing"]["elapsed_seconds"]
        )
        if (
            recomputed["phase_seconds"] != result["timing"]["phase_seconds"]
            or not math.isclose(
                recomputed["phase_unattributed_seconds"],
                result["timing"]["phase_unattributed_seconds"],
                abs_tol=1e-9,
            )
            or recomputed["outside_timed_rows_seconds"]
            != result["timing"]["outside_timed_rows_seconds"]
        ):
            raise ValueError("timing phase reconciliation failed")
    memory = result["memory"]
    if {(row["step"], row["boundary"]) for row in memory} != {
        (0, "start"),
        (1, "update"),
        (config["training"]["max_steps"], "update"),
        *(
            (step, side)
            for step in plan["calibration_steps"][1:]
            for side in ("before_refresh", "after_refresh")
        ),
    } or any(
        row["reserved_bytes"] != arm["state_bytes"]
        or (row["step"] and row["live_bytes"] != arm["state_bytes"])
        for row in memory
    ):
        raise ValueError("state reserve, initialized storage or audit point differs")
    events = result["refresh"]
    if [e["step"] for e in events] != plan["calibration_steps"][1:]:
        raise ValueError("refresh count or schedule differs")
    for event, stream in zip(events, plan["random_streams"], strict=False):
        info = event["diagnostics"]
        if info["rank_key"] != stream["rank_key"] or any(
            info["matrices"][name]["options"][str(row["new_rank"])]["key"]
            != stream["basis_keys"][name]
            for name, row in event["matrices"].items()
        ):
            raise ValueError("random refresh stream differs")
    for checkpoint in result["checkpoints"].values():
        if sha256_file(directory / checkpoint["file"]) != checkpoint["sha256"]:
            raise ValueError("run checkpoint digest mismatch")
        if checkpoint["file"].endswith(".json"):
            boundary = read_json(directory / checkpoint["file"])
            if sha256_file(directory / boundary["checkpoint"]) != boundary["sha256"]:
                raise ValueError("dynamic boundary payload digest mismatch")
    endpoint = str(config["training"]["max_steps"])
    if endpoint not in result["checkpoints"]:
        raise ValueError("complete run has no endpoint checkpoint")
    if plan["seed"] == config["replay"]["seed"] and arm["mode"] in REFRESH_MODES:
        replay = read_json(
            directory.parent.parent / "replay" / plan["id"] / "replay.json"
        )
        if (
            not replay.get("exact")
            or replay.get("freeze_sha256") != digest
            or replay.get("run_id") != plan["id"]
        ):
            raise ValueError("designated independent replay missing or unequal")


def audit_execution_resources(bundle, digest, root):
    """Verify terminal v6 resource evidence without resuming any work."""
    binding = execution_binding(bundle)
    limits = binding["limits"]
    artifacts = tree_bytes(root)
    evidence = {**binding, "artifact_bytes": artifacts, "compliant": False}
    try:
        stop = root / "resource-stop.json"
        if stop.exists():
            raise ValueError(f"recorded resource stop: {read_json(stop)['reason']}")
        warm = read_json(root / "warm/completion.json")
        session = read_json(root / "session.json")
        for record in (warm, session):
            if any(
                record.get(key) != value
                for key, value in {**binding, "freeze_sha256": digest}.items()
            ):
                raise ValueError("terminal receipts differ from the execution policy")
        if (
            warm["warm_lock_sha256"] != sha256_file(root / "warm/lock.json")
            or warm["approval_sha256"] != session["approval_sha256"]
            or warm["elapsed_seconds"] != session["warm_elapsed_seconds"]
        ):
            raise ValueError("terminal receipts disagree on the warm-start charge")
        elapsed = warm["elapsed_seconds"]
        execution_deadline(0, limits, elapsed)
        continuation = session["continuation_session_seconds"]
        if type(continuation) not in {int, float} or not 0 <= continuation:
            raise ValueError("invalid continuation runtime")
        # Validate the observed total against the same strict supervisor deadline.
        execution_deadline(0, limits, elapsed + continuation)
        peaks = [record["peak_supervisor_rss_bytes"] for record in (warm, session)]
        if any(
            type(peak) is not int or not 0 < peak < limits["rss_bytes"]
            for peak in peaks
        ):
            raise ValueError("missing or exceeded supervisor RSS measurement")
        if artifacts > limits["artifact_bytes"]:
            raise ValueError("artifact ceiling exceeded")
        if any(job["exit_code"] == 3 for job in session["workers"]):
            raise ValueError("worker reported a resource stop")
    except (OSError, ValueError, TypeError, KeyError) as exc:
        return {**evidence, "reason": str(exc)}
    return {
        **evidence,
        "compliant": True,
        "aggregate_seconds": elapsed + continuation,
        "warm_elapsed_seconds": elapsed,
        "continuation_session_seconds": continuation,
        "peak_supervisor_rss_bytes": max(peaks),
    }


def audit_results(bundle, digest, root, *, check=None):
    """Preserve all planned rows and mark fairness or replay failures explicitly."""
    lock_path = root / "warm" / "lock.json"
    lock = read_json(lock_path) if lock_path.is_file() else {}
    warm = lock.get("seeds", {}) if lock.get("freeze_sha256") == digest else {}
    rows = []
    for plan in bundle["run_matrix"]:
        if check is not None:
            check()
        folder = root / "runs" / plan["id"]
        row = {**plan}
        result_path, failure_path, running_path = (
            folder / name
            for name in ("result.json", "worker-failure.json", "running.json")
        )
        try:
            if failure_path.is_file() or result_path.is_file():
                result = read_json(
                    failure_path if failure_path.is_file() else result_path
                )
                if result["status"] not in STATUSES - {"RUNNING", "PLANNED"}:
                    raise ValueError("invalid terminal run status")
                row.update(
                    status=result["status"], outcome=result, reason=result.get("reason")
                )
                if result["status"] == "COMPLETE":
                    _complete_row(plan, result, bundle, digest, folder, warm)
            elif running_path.is_file():
                row.update(status="RUNNING", reason="no terminal record")
            else:
                row["reason"] = "planned arm has no execution record"
        except (OSError, ValueError, TypeError, KeyError) as exc:
            row.update(status="INVALIDATED", reason=str(exc))
        rows.append(row)

    for seed in bundle["config"]["initialization_seeds"]:
        if check is not None:
            check()
        same_seed = [
            row for row in rows if row["seed"] == seed and row["status"] == "COMPLETE"
        ]
        bases = [
            row["outcome"]["initial_bases"]
            for row in same_seed
            if row["arm"]["shared_basis"]
        ]
        mismatch = (
            any(value != bases[0] for value in bases[1:])
            or len(
                {
                    row["outcome"]["quality"][0]["loss_nats_per_token"]
                    for row in same_seed
                }
            )
            > 1
        )
        if mismatch:
            for row in same_seed:
                row.update(
                    status="INVALIDATED",
                    reason="paired step-zero model or basis parity failed",
                )
    return {
        "schema": "reprocore.task025.audit.v1",
        "freeze_sha256": digest,
        "runs": rows,
        "status_counts": {
            status: sum(row["status"] == status for row in rows)
            for status in sorted(STATUSES)
        },
    }


def paired_metrics(index, seeds, references, endpoint):
    available, missing = [], []
    for seed in seeds:
        names = ("dynamic_repro", *references)
        block = [index[seed, name] for name in names]
        incomplete = [
            {"arm": name, "status": row["status"], "reason": row.get("reason")}
            for name, row in zip(names, block, strict=True)
            if row["status"] != "COMPLETE"
        ]
        if incomplete:
            missing.append({"seed": seed, "arms": incomplete})
        else:
            losses = [
                next(
                    value["loss_nats_per_token"]
                    for value in row["outcome"]["quality"]
                    if value["step"] == endpoint
                )
                for row in block
            ]
            available.append(
                {
                    "seed": seed,
                    "delta": losses[0] - mean(losses[1:]),
                    "reference_loss": mean(losses[1:]),
                }
            )
    values = [row["delta"] for row in available]
    complete = len(values) == len(seeds)
    return {
        "pairs": available,
        "missing": missing,
        "complete_cohort": complete,
        "mean": mean(values) if complete else None,
        "sample_sd": stdev(values) if complete and len(values) > 1 else None,
        "range": [min(values), max(values)] if complete else None,
        "signs": {
            "favorable": sum(v < 0 for v in values),
            "neutral": sum(v == 0 for v in values),
            "adverse": sum(v > 0 for v in values),
        },
    }


def report_results(bundle, audit):
    config = bundle["config"]
    index = {(row["seed"], row["arm"]["id"]): row for row in audit["runs"]}
    seeds = config["initialization_seeds"]
    comparators = {
        a["id"]: (a["id"],)
        for a in config["arms"]
        if a["id"] not in ("dynamic_repro", *RANDOM_ARMS)
    }
    comparators["random_within_seed_mean"] = RANDOM_ARMS
    endpoints = {
        str(step): {
            name: paired_metrics(index, seeds, arms, step)
            for name, arms in comparators.items()
        }
        for step in (config["endpoints"]["secondary"], config["endpoints"]["primary"])
    }
    summaries = []
    for row in audit["runs"]:
        if row["status"] != "COMPLETE":
            continue
        result = row["outcome"]
        fixed = index[row["seed"], "fixed_repro"]
        matched = None
        if fixed["status"] == "COMPLETE":
            target = fixed["outcome"]["quality"][-1]["loss_nats_per_token"]
            matched = next(
                (m for m in result["quality"] if m["loss_nats_per_token"] <= target),
                None,
            )
        phases = result["timing"]["phase_seconds"]
        updates = sum(phases[k] for k in ("forward_backward", "clipping", "optimizer"))
        refresh = sum(
            phases[k]
            for k in (
                "extraction",
                "fit",
                "score",
                "allocate",
                "candidate_other",
                "refresh_transaction",
            )
        )
        summaries.append(
            {
                "id": row["id"],
                "seed": row["seed"],
                "arm": row["arm"]["id"],
                "quality": result["quality"],
                "rank_changes": [
                    sum(m["old_rank"] != m["new_rank"] for m in e["matrices"].values())
                    for e in result["refresh"]
                ],
                "resets": [
                    sum(m["action"] == "reset" for m in e["matrices"].values())
                    for e in result["refresh"]
                ],
                "evaluated_time_to_fixed_step_80": matched,
                "fixed_quality_target_available": fixed["status"] == "COMPLETE",
                "optimizer_reserved_bytes": row["arm"]["state_bytes"],
                "peak_rss_bytes": result["peak_rss_bytes"],
                "isolated_elapsed_seconds": result["timing"]["elapsed_seconds"],
                "attributed_shared_startup_seconds": result["shared_startup_seconds"],
                "refresh_compute_fraction": refresh / (updates + refresh)
                if updates + refresh
                else None,
                "random_parity_extraction_seconds": phases["extraction"]
                if row["arm"]["mode"] == "random"
                else None,
            }
        )
    primary = endpoints[str(config["endpoints"]["primary"])]
    evidence = [primary[name] for name in config["advancement"]["comparators"]]
    passed_engineering = audit["status_counts"]["COMPLETE"] == config["expected_runs"]
    resources = audit.get("resource_compliance")
    if resources is not None:
        passed_engineering = passed_engineering and resources["compliant"]
    has_movement = any(
        any(r["rank_changes"]) for r in summaries if r["arm"] == "dynamic_repro"
    )
    return {
        "schema": "reprocore.task025.report.v1",
        "freeze_sha256": audit["freeze_sha256"],
        "status_counts": audit["status_counts"],
        **({"resource_compliance": resources} if resources is not None else {}),
        "endpoints": endpoints,
        "runs": summaries,
        "engineering_complete": passed_engineering,
        "genuine_rank_movement": has_movement,
        "descriptive_advancement_gate": passed_engineering
        and has_movement
        and all(
            row["complete_cohort"]
            and row["mean"] < 0
            and row["signs"]["favorable"]
            >= config["advancement"]["minimum_favorable_seeds_per_comparator"]
            for row in evidence
        ),
    }
