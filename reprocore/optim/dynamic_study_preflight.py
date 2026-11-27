"""Operation counts and fail-closed resource bounds for Task 025 v5."""

import json
import math
from hashlib import sha256

PREFLIGHT_SCHEMA = "reprocore.task025.preflight.v5"
ESTIMATOR = "reprocore.task025.complete_role_blocks.v1"
SAMPLES = ("development-1", "development-2", "holdout-1")
DIAGNOSTIC_SECONDS = 300
DIAGNOSTIC_WORKER_SECONDS = 30
ARCHIVES = {
    "preflight/preflight.json": "fd00f6570a37e04146af4d7116b26824d45a52db41d661effba653ce39b86f4e",
    "diagnostics/timing-trial-1/preflight.json": "d48bdaa6206c58c4d6c475b49511a43bb5099805bf34d556ee9df217dedd2117",
    "diagnostics/timing-trial-2/preflight.json": "9fe5933b0d39200e67e8a413517317cf23fc47b3d8758ade04ea50129dfeaf9e",
    "diagnostics/timing-trial-3/preflight.json": "d1b8c65804f5c645000a149bb6ee23e3344e03269dfd8de21f7c91a9c46e08be",
    "diagnostics/full-validation-timing-investigation/analysis.json": "c1f976a66305cb79a1418c150f8a854437a7c88a034ecade9ffb1a0da639e42d",
}
PHASES = (
    "setup",
    "first_update",
    "steady_updates",
    "validation",
    "calibration",
    "checkpoint",
    "other",
)


def workload(bundle, refreshing_modes):
    config = bundle["config"]
    seeds = len(config["initialization_seeds"])
    horizon, cut = config["training"]["max_steps"], config["replay"]["step"]
    evaluations = config["evaluation_steps"]
    refreshes = config["calibration_steps"][1:]

    def role(count, *, updates=(), validation=(), calibration=(), checkpoint=()):
        return {
            "count": count,
            "updates": list(updates),
            "validation": list(validation),
            "calibration": list(calibration),
            "checkpoint": list(checkpoint),
        }

    roles = {
        "supervisor": role(2),
        "warm": role(
            seeds, updates=range(1, horizon + 1), checkpoint=(horizon // 2, horizon)
        ),
        "warm-replay": role(
            seeds, updates=range(horizon // 2 + 1, horizon + 1), checkpoint=(horizon,)
        ),
        "share": role(seeds, calibration=(0,), checkpoint=(0,)),
    }
    for arm in config["arms"]:
        refreshing = arm["mode"] in refreshing_modes
        roles[f"arm-{arm['id']}"] = role(
            seeds,
            updates=range(1, horizon + 1),
            validation=evaluations,
            calibration=refreshes if refreshing else (),
            checkpoint=(cut, horizon) if refreshing else (horizon,),
        )
    for arm in config["arms"]:
        if arm["mode"] in refreshing_modes:
            roles[f"replay-{arm['id']}"] = role(
                1,
                updates=range(cut + 1, horizon + 1),
                validation=(step for step in evaluations if step > cut),
                calibration=(step for step in refreshes if step > cut),
                checkpoint=(horizon,),
            )
    roles["audit"] = role(1)
    return roles


def operation_counts(roles, validation_batches):
    return {
        "worker_launches": sum(
            spec["count"]
            for name, spec in roles.items()
            if name not in {"supervisor", "audit"}
        ),
        "supervisors": roles["supervisor"]["count"],
        "full_audits": roles["audit"]["count"],
        "validation_batches_per_pass": validation_batches,
        "first_updates": sum(
            spec["count"] for spec in roles.values() if spec["updates"]
        ),
        **{
            phase: sum(len(spec[phase]) * spec["count"] for spec in roles.values())
            for phase in ("updates", "validation", "calibration", "checkpoint")
        },
    }


def historical_measurements(root, freeze_sha256, roles):
    records = []
    for name, expected in ARCHIVES.items():
        raw = (root / name).read_bytes()
        if sha256(raw).hexdigest() != expected:
            raise ValueError(f"archived timing digest differs: {name}")
        record = json.loads(raw)
        if record["freeze_sha256"] != freeze_sha256:
            raise ValueError(f"archived timing freeze differs: {name}")
        records.append(record)
    *preflights, diagnostic = records
    validation_max = diagnostic["diagnostic"]["all_pass_wall_seconds"]["max"]
    floors = {}
    for name, spec in roles.items():
        floor = {"validation": len(spec["validation"]) * validation_max}
        if name == "supervisor":
            floor["setup"] = max(
                p["phase_seconds"]["supervisor_verification"] / 2 for p in preflights
            )
        elif name == "share":
            floor["setup"] = max(
                a["shared_worker_minus_calibration_seconds"]
                for a in diagnostic["archives"]
            )
        elif name == "audit":
            floor["other"] = max(
                p["phase_seconds"]["report_and_audit"] for p in preflights
            )
        else:
            arm = (
                name.partition("-")[2]
                if name.startswith(("arm-", "replay-"))
                else "restarted_adamw"
            )
            floor["setup"] = max(
                p["worker_process_setup_seconds_by_arm"][arm] for p in preflights
            )
            floor["first_update"] = max(
                next(
                    row["wall"]
                    for row in a["all_pilots"][arm]["all_update_rows"]
                    if row["step"] == 1
                )
                for a in diagnostic["archives"]
            )
        floors[name] = floor
    return {
        "artifacts": max(p["estimated_artifact_bytes"] for p in preflights),
        "rss": max(
            max(p["peak_isolated_rss_bytes"], p["shared_startup_peak_rss_bytes"])
            for p in preflights
        ),
        "floors": floors,
        "archives_sha256": ARCHIVES,
        "legacy_projections_seconds": [p["estimated_wall_seconds"] for p in preflights],
        "historical_complete_validation_max_seconds": validation_max,
    }


def _duration(value):
    if type(value) not in {int, float} or not math.isfinite(value) or value < 0:
        raise ValueError("invalid timing duration")
    return value


def _positive_duration(value):
    if _duration(value) <= 0:
        raise ValueError("missing positive operation duration")
    return value


def ledger(spec, rows, elapsed, setup, validation_batches):
    """Partition the enclosing receipt. Only measured full rows contribute."""
    expected = {
        phase: [] for phase in ("updates", "validation", "calibration", "checkpoint")
    }
    update_times, pass_times, calibration_times, checkpoint_times = [], [], [], []
    for row in rows:
        step = row["step"]
        if type(step) is not int:
            raise ValueError("invalid timing step")
        wall = _positive_duration(row["wall"])
        update = row.get("update", False)
        if type(update) is not bool:
            raise ValueError("invalid update marker")
        recorded = {}
        for phase, target in (
            ("validation", pass_times),
            ("calibration", calibration_times),
            ("checkpoint", checkpoint_times),
        ):
            if phase in row:
                recorded[phase] = _positive_duration(row[phase])
                target.append(recorded[phase])
                expected[phase].append(step)
        if "validation" in recorded and (
            type(row.get("validation_batches")) is not int
            or row["validation_batches"] != validation_batches
        ):
            raise ValueError("incomplete validation pass")
        remainder = wall - math.fsum(recorded.values())
        if remainder < -1e-9:
            raise ValueError("overlapping timing phases")
        if update:
            expected["updates"].append(step)
            update_times.append(_positive_duration(remainder))
    if any(expected[phase] != spec[phase] for phase in expected):
        raise ValueError("missing, extra or unordered timing operations")
    if [row["step"] for row in rows] != sorted(
        {step for steps in expected.values() for step in steps}
    ):
        raise ValueError("unexpected timing rows outside the operation schedule")
    if math.fsum(row["wall"] for row in rows) > _duration(elapsed) + 1e-9:
        raise ValueError("timing rows exceed enclosing work wall")
    result = {
        "setup": _duration(setup),
        "first_update": update_times[0] if update_times else 0.0,
        "steady_updates": math.fsum(update_times[1:]),
        "validation": math.fsum(pass_times),
        "calibration": math.fsum(calibration_times),
        "checkpoint": math.fsum(checkpoint_times),
    }
    residual = elapsed - math.fsum(
        value for key, value in result.items() if key != "setup"
    )
    if residual < -1e-9:
        raise ValueError("timing phases exceed enclosing work wall")
    result["other"] = max(0.0, residual)
    return result


def estimate_cohort(
    bundle, roles, samples, history, *, disk_free, diagnostic_only, supervisor_rss=0
):
    config = bundle["config"]
    settings, limits = config["preflight"], config["limits"]
    multiplier, reserve = (
        settings["safety_multiplier"],
        settings["fixed_overhead_seconds"],
    )
    blockers = []
    bounds, observations, normal, stress, holdout, size = {}, {}, {}, {}, {}, {}
    rss = max(history["rss"], supervisor_rss)
    for sample_records in samples.values():
        for receipt in sample_records.values():
            peak = receipt.get("peak_rss_bytes")
            if type(peak) is int and peak > 0:
                rss = max(rss, peak)
    if set(samples) != set(SAMPLES) or any(
        set(group) - set(roles) for group in samples.values()
    ):
        blockers.append("unexpected timing sample or role")
    for name, spec in roles.items():
        measured = observations[name] = {}
        for sample in SAMPLES:
            try:
                receipt = samples.get(sample, {}).get(name)
                if not isinstance(receipt, dict) or receipt.get("status") != "COMPLETE":
                    raise ValueError(
                        f"missing or failed benchmark: {receipt.get('status') if isinstance(receipt, dict) else None}"
                    )
                peak, artifact = receipt["peak_rss_bytes"], receipt["artifact_bytes"]
                if (
                    type(peak) is not int
                    or peak <= 0
                    or type(artifact) is not int
                    or artifact < 0
                ):
                    raise ValueError("invalid resource observations")
                work = _duration(receipt["work_seconds"])
                elapsed = _positive_duration(receipt["elapsed_seconds"])
                setup = (
                    elapsed
                    - work
                    - _duration(receipt.get("diagnostic_fixture_seconds", 0))
                )
                _duration(setup)
                rows = receipt["timing_rows"]
                phases = ledger(
                    spec,
                    rows,
                    work,
                    0.0 if name == "audit" else setup,
                    bundle["validation_batches"],
                )
                measured[sample] = {
                    "phases": phases,
                    "wall": math.fsum(phases.values()),
                    "artifact": artifact,
                    "max_validation_pass_seconds": max(
                        (row["validation"] for row in rows if "validation" in row),
                        default=0.0,
                    ),
                }
            except (KeyError, TypeError, ValueError, OverflowError) as exc:
                blockers.append(f"{sample}/{name}: {exc}")
        if any(sample not in measured for sample in SAMPLES[:-1]):
            continue
        development = [measured[s] for s in SAMPLES[:-1]]
        floors = history["floors"][name]
        upper = {
            key: max(
                _duration(floors.get(key, 0)),
                *(block["phases"][key] for block in development),
            )
            for key in PHASES
        }
        cap = math.fsum(upper.values())
        count = spec["count"]
        pass_count = len(spec["validation"])
        pass_upper = max(
            floors.get("validation", 0.0) / pass_count if pass_count else 0.0,
            *(block["max_validation_pass_seconds"] for block in development),
        )
        independent = measured.get(SAMPLES[-1])
        exceeds = []
        if independent is not None:
            if (
                independent["phases"]["validation"] > upper["validation"]
                or independent["max_validation_pass_seconds"] > pass_upper
            ):
                exceeds.append("validation")
            if independent["wall"] > cap:
                exceeds.append("complete wall")
            if exceeds:
                blockers.append(
                    f"holdout exceeds development bound for {name}: {', '.join(exceeds)}"
                )
            holdout[name] = count * independent["wall"]
        bounds[name] = {
            "phase_upper_seconds": upper,
            "complete_upper_seconds": cap,
            "validation_pass_upper_seconds": pass_upper,
            "holdout_measured": independent is not None,
            "holdout_exceeds": exceeds,
        }
        normal[name] = count * max(block["wall"] for block in development)
        stress[name] = count * cap
        size[name] = count * max(block["artifact"] for block in measured.values())

    def total(components):
        return (
            reserve + multiplier * math.fsum(components.values())
            if set(components) == set(roles)
            else None
        )

    projected = total(stress)
    holdout_projection = total(holdout)
    artifact = (
        max(history["artifacts"], sum(size.values()))
        if len(size) == len(roles)
        else None
    )
    if projected is not None and projected > limits["wall_seconds"]:
        blockers.append("projected aggregate runtime exceeds frozen ceiling")
    if holdout_projection is not None and holdout_projection > limits["wall_seconds"]:
        blockers.append("holdout scenario exceeds frozen runtime ceiling")
    if rss >= limits["rss_bytes"]:
        blockers.append("per-process RSS reached frozen ceiling")
    if artifact is not None and artifact > min(disk_free, limits["artifact_bytes"]):
        blockers.append("projected artifacts exceed frozen allowance or available disk")
    if diagnostic_only:
        blockers.append(
            "engineering diagnostic only: fresh source-bound v5 preflight required"
        )
    return {
        "schema": PREFLIGHT_SCHEMA,
        "estimator": ESTIMATOR,
        "status": "BLOCKED" if blockers else "READY",
        "blockers": blockers,
        "diagnostic_only": diagnostic_only,
        "sampling_plan": list(SAMPLES),
        "counts": operation_counts(roles, bundle["validation_batches"]),
        "role_plan": roles,
        "role_bounds": bounds,
        "observations": observations,
        "historical": history,
        "estimated_wall_seconds": projected,
        "development_projection_seconds": total(normal),
        "holdout_projection_seconds": holdout_projection,
        "holdout_verified": set(holdout) == set(roles)
        and not any(b["holdout_exceeds"] for b in bounds.values()),
        "peak_rss_bytes": rss,
        "rss_headroom_bytes": limits["rss_bytes"] - rss,
        "estimated_artifact_bytes": artifact,
        "artifact_headroom_bytes": limits["artifact_bytes"] - artifact
        if artifact is not None
        else None,
        "available_disk_bytes": disk_free,
        "limits": limits,
        "safety_multiplier": multiplier,
        "fixed_overhead_seconds": reserve,
    }
