"""Deterministic timing fixtures for the source-bound Task 025 resource gate."""

import json
import subprocess
import sys
from copy import deepcopy
from hashlib import sha256
from time import perf_counter
from types import SimpleNamespace

import pytest

from reprocore.optim import dynamic_study
from reprocore.optim.dynamic_checkpoint import record_sha256
from reprocore.optim.dynamic_study_inputs import REFRESH_MODES, load_config
from reprocore.optim.dynamic_study_policy import (
    POLICY_SHA256,
    execution_binding,
    load_execution_fields,
)
from reprocore.optim.dynamic_study_preflight import (
    SAMPLES,
    estimate_cohort,
    ledger,
    operation_counts,
    workload,
)
from scripts import run_dynamic_allocation_study as cli


@pytest.fixture
def measurements():
    config = load_config()
    bundle = {
        "config": config,
        "validation_batches": 233,
        "source": {"git_head": "v6-source-fixture"},
        **load_execution_fields(cli.ROOT, config),
    }
    roles = workload(bundle, REFRESH_MODES)
    history = {"floors": {name: {} for name in roles}, "artifacts": 100, "rss": 100}
    samples = {
        sample: {name: receipt(spec) for name, spec in roles.items()}
        for sample in SAMPLES
    }
    return bundle, roles, samples, history


def receipt(spec, *, setup=0.5, first=0.05, update=0.007, evaluation=0.3):
    rows = []
    steps = sorted(
        {
            step
            for phase in ("updates", "validation", "calibration", "checkpoint")
            for step in spec[phase]
        }
    )
    for step in steps:
        row = {"step": step, "wall": 0.001}
        if step in spec["updates"]:
            row["update"] = True
            row["wall"] = first if step == spec["updates"][0] else update
        for phase, seconds in (
            ("validation", evaluation),
            ("calibration", 0.03),
            ("checkpoint", 0.02),
        ):
            if step in spec[phase]:
                row[phase] = seconds
                row["wall"] += seconds
        if "validation" in row:
            row["validation_batches"] = 233
        rows.append(row)
    work = 0.01 + sum(row["wall"] for row in rows)
    return {
        "status": "COMPLETE",
        "timing_rows": rows,
        "work_seconds": work,
        "elapsed_seconds": setup + work,
        "peak_rss_bytes": 200,
        "artifact_bytes": 20,
    }


def project(measurements, *, disk_free=2**30, diagnostic_only=False):
    return estimate_cohort(
        *measurements, disk_free=disk_free, diagnostic_only=diagnostic_only
    )


def test_exact_workload_operation_counts(measurements):
    bundle, roles, _, _ = measurements
    assert operation_counts(roles, bundle["validation_batches"]) == {
        "worker_launches": 53,
        "supervisors": 2,
        "full_audits": 1,
        "validation_batches_per_pass": 233,
        "first_updates": 49,
        "updates": 3560,
        "validation": 190,
        "calibration": 69,
        "checkpoint": 77,
    }
    assert roles["warm"]["updates"] == list(range(1, 81))
    assert roles["warm-replay"]["updates"] == list(range(41, 81))
    assert roles["share"]["calibration"] == [0]
    assert roles["arm-rank4_refit"]["checkpoint"] == [40, 80]
    assert roles["replay-rank4_refit"]["validation"] == [60, 80]
    assert roles["replay-rank4_refit"]["calibration"] == [60]
    assert "replay-fixed_repro" not in roles
    assert bundle["config"]["initialization_seeds"] == [260, 262, 264, 266]
    assert bundle["config"]["preflight"]["safety_multiplier"] == 2.5
    assert bundle["config"]["preflight"]["fixed_overhead_seconds"] == 60


def test_disjoint_timing_and_role_specific_archived_bounds(measurements):
    _, roles, samples, history = measurements
    samples[SAMPLES[0]]["warm"] = receipt(roles["warm"], first=0.29)
    samples[SAMPLES[1]]["warm"] = receipt(roles["warm"], setup=0.93)
    history["floors"]["share"] = {"setup": 1.19}
    output = project(measurements)
    warm = output["role_bounds"]["warm"]["phase_upper_seconds"]
    assert warm["first_update"] == pytest.approx(0.29)
    assert warm["steady_updates"] == pytest.approx(79 * 0.007)
    assert warm["setup"] == pytest.approx(0.93)
    assert warm["checkpoint"] == pytest.approx(0.04)
    share = output["role_bounds"]["share"]["phase_upper_seconds"]
    assert share["setup"] == pytest.approx(1.19)
    assert output["role_bounds"]["warm-replay"]["phase_upper_seconds"][
        "setup"
    ] == pytest.approx(0.5)
    assert output["role_bounds"]["warm-replay"]["phase_upper_seconds"][
        "steady_updates"
    ] == pytest.approx(39 * 0.007)
    assert output["estimated_wall_seconds"] == pytest.approx(
        60
        + 2.5
        * sum(
            roles[name]["count"] * block["complete_upper_seconds"]
            for name, block in output["role_bounds"].items()
        )
    )
    assert output["status"] == "READY"


def test_a_batch_outlier_is_charged_once_in_complete_pass(measurements):
    _, roles, samples, _ = measurements
    arm = "arm-fixed_repro"
    row = samples[SAMPLES[0]][arm]["timing_rows"][0]
    row["batch_seconds"] = [0.001] * 232 + [0.068]
    assert sum(row["batch_seconds"]) == pytest.approx(row["validation"])
    normal = project(measurements)
    terms = normal["role_bounds"][arm]["phase_upper_seconds"]
    assert terms["validation"] == pytest.approx(5 * 0.3)
    assert terms["validation"] < 0.068 * 233
    slow = samples[SAMPLES[1]][arm]
    slow["timing_rows"][0].update(validation=1.4, wall=1.401)
    slow["work_seconds"] += 1.1
    slow["elapsed_seconds"] += 1.1
    result = project(measurements)
    assert result["role_bounds"][arm]["phase_upper_seconds"][
        "validation"
    ] == pytest.approx(2.6)
    assert result["estimated_wall_seconds"] == pytest.approx(
        normal["estimated_wall_seconds"] + 1.1 * roles[arm]["count"] * 2.5
    )
    assert set(result["observations"][arm]) == set(SAMPLES)


def test_holdout_role_excursion_is_retained_without_vetoing_a_valid_cohort(
    measurements,
):
    _, roles, samples, _ = measurements
    original = project(measurements)
    arm = "replay-dynamic_repro"
    # The holdout has a faster launch but a slower complete validation block.
    samples[SAMPLES[-1]][arm] = receipt(roles[arm], setup=0.1, evaluation=0.45)
    result = project(measurements)
    assert (
        result["development_stress_projection_seconds"]
        == original["development_stress_projection_seconds"]
    )
    assert result["estimated_wall_seconds"] == pytest.approx(
        original["estimated_wall_seconds"] + 0.3 * 2.5
    )
    assert result["role_bounds"][arm]["holdout_exceeds"] == ["validation"]
    assert result["observations"][arm][SAMPLES[-1]]["phases"][
        "validation"
    ] == pytest.approx(0.9)
    assert result["holdout_verified"] is True
    assert result["status"] == "READY"


def test_holdout_process_spike_is_counted_and_audit_harness_launch_is_excluded(
    measurements,
):
    _, roles, samples, _ = measurements
    samples[SAMPLES[0]]["audit"] = receipt(roles["audit"], setup=22)
    output = project(measurements)
    assert output["role_bounds"]["audit"]["phase_upper_seconds"]["setup"] == 0
    assert output["role_bounds"]["audit"]["complete_upper_seconds"] == pytest.approx(
        0.01
    )
    samples[SAMPLES[-1]]["warm"] = receipt(roles["warm"], setup=22)
    result = project(measurements)
    assert result["estimated_wall_seconds"] == pytest.approx(
        output["estimated_wall_seconds"] + 2.5 * 4 * (22 - 0.5)
    )
    assert result["role_bounds"]["warm"]["holdout_exceeds"] == ["complete wall"]
    assert result["status"] == "READY"


@pytest.mark.parametrize("target, accepted", [(1500, True), (1801, False)])
def test_holdout_compares_complete_count_weighted_wall_to_approved_ceiling(
    measurements, target, accepted
):
    bundle, roles, samples, _ = measurements
    baseline = project(measurements)["holdout_projection_seconds"]
    setup = 0.5 + (target - baseline) / (2.5 * roles["warm"]["count"])
    samples[SAMPLES[-1]]["warm"] = receipt(roles["warm"], setup=setup)
    result = project(measurements)
    held = samples[SAMPLES[-1]]
    expected = 60 + 2.5 * sum(
        spec["count"]
        * (
            held[name]["work_seconds"]
            if name == "audit"
            else held[name]["elapsed_seconds"]
        )
        for name, spec in roles.items()
    )
    assert result["holdout_projection_seconds"] == pytest.approx(expected)
    assert result["panel_projection_seconds"][SAMPLES[-1]] == pytest.approx(expected)
    assert expected == pytest.approx(target)
    assert bundle["config"]["limits"]["wall_seconds"] == 1200
    assert result["limits"]["wall_seconds"] == 1800
    assert result["holdout_verified"] is accepted
    assert (
        "holdout scenario exceeds frozen runtime ceiling" in result["blockers"]
    ) is not accepted
    assert result["status"] == ("READY" if accepted else "BLOCKED")


def test_cross_panel_phase_maxima_can_block_even_if_every_panel_fits(measurements):
    _, roles, samples, _ = measurements
    samples[SAMPLES[0]]["warm"] = receipt(roles["warm"], setup=100)
    samples[SAMPLES[-1]]["arm-fixed_repro"] = receipt(
        roles["arm-fixed_repro"], setup=100
    )
    result = project(measurements)
    assert all(value < 1800 for value in result["panel_projection_seconds"].values())
    assert result["holdout_verified"] is True
    assert result["estimated_wall_seconds"] > 1800
    assert result["blockers"] == ["projected aggregate runtime exceeds frozen ceiling"]


def test_deterministic_estimate_preserves_all_slow_observations(measurements):
    bundle, roles, samples, history = measurements
    samples[SAMPLES[-1]]["arm-rank4_refit"] = receipt(
        roles["arm-rank4_refit"], evaluation=1.4
    )
    result = project(measurements)
    reversed_inputs = (
        bundle,
        dict(reversed(roles.items())),
        {
            name: dict(reversed(rows.items()))
            for name, rows in reversed(samples.items())
        },
        history,
    )
    assert project(reversed_inputs) == result
    assert result["observations"]["arm-rank4_refit"][SAMPLES[-1]][
        "max_validation_pass_seconds"
    ] == pytest.approx(1.4)
    assert result["role_bounds"]["arm-rank4_refit"]["phase_upper_seconds"][
        "validation"
    ] == pytest.approx(7.0)


@pytest.mark.parametrize(
    "role,change",
    [
        ("warm", {"work_seconds": float("nan")}),
        ("share", {"elapsed_seconds": -1}),
        ("supervisor", {"peak_rss_bytes": None}),
        ("warm-replay", {"status": "FAILED"}),
        ("warm-replay", {"exit_code": 2}),
        ("audit", {"work_seconds": 0}),
        ("audit", {"timing_rows": {}}),
        ("audit", {"status": "RESOURCE_STOPPED"}),
    ],
)
def test_invalid_or_interrupted_measurement_blocks(measurements, role, change):
    _, _, samples, _ = measurements
    samples[SAMPLES[0]][role].update(change)
    output = project(measurements)
    assert output["status"] == "BLOCKED"
    assert output["estimated_wall_seconds"] is None
    assert any(f"{SAMPLES[0]}/{role}" in reason for reason in output["blockers"])
    assert output["holdout_projection_seconds"] is not None


def test_missing_role_and_invalid_timing_rows_fail_closed(measurements):
    _, roles, samples, _ = measurements
    del samples[SAMPLES[-1]]["audit"]
    assert project(measurements)["status"] == "BLOCKED"
    spec = roles["arm-rank4_refit"]
    data = receipt(spec)
    rows = data["timing_rows"]
    rows[0]["validation_batches"] = 232
    with pytest.raises(ValueError, match="incomplete validation pass"):
        ledger(spec, rows, data["work_seconds"], 0.1, 233)
    rows[0]["validation_batches"] = 233
    rows[0]["wall"] = 0.2
    with pytest.raises(ValueError, match="overlapping"):
        ledger(spec, rows, data["work_seconds"], 0.1, 233)
    rows[0]["wall"] = 0.301
    with pytest.raises(ValueError, match="unordered timing operations"):
        ledger(spec, list(reversed(rows)), data["work_seconds"], 0.1, 233)


def test_incomplete_replay_ledger_blocks_even_with_a_completed_audit(measurements):
    _, _, samples, _ = measurements
    replay = samples[SAMPLES[-1]]["replay-rank4_refit"]
    del replay["timing_rows"][-1]["checkpoint"]
    result = project(measurements)
    assert result["status"] == "BLOCKED"
    assert result["holdout_projection_seconds"] is None
    assert any(
        "holdout-1/replay-rank4_refit: missing, extra or unordered" in message
        for message in result["blockers"]
    )


@pytest.mark.parametrize(
    "failure, audit_required", [("replay-rank4_refit", False), ("supervisor", True)]
)
def test_failed_worker_only_prevents_dependent_benchmark_audit(
    tmp_path, monkeypatch, measurements, failure, audit_required
):
    bundle, _, samples, history = measurements
    phase = SAMPLES[1]
    launched = []
    out = tmp_path / "preflight"
    monkeypatch.setattr(
        cli, "read_freeze", lambda *_args, **_kwargs: ({"schema": cli.V4_SCHEMA}, "v4")
    )
    monkeypatch.setattr(cli, "historical_measurements", lambda *_args: history)

    def measure(_args, _root, sample, role, _deadline, _diagnostic):
        launched.append((sample, role))
        return (
            {"status": "FAILED"}
            if (sample, role) == (phase, failure)
            else samples[sample][role]
        )

    monkeypatch.setattr(cli, "_measure_role", measure)
    assert (
        cli._preflight(
            SimpleNamespace(output=out),
            {**bundle, "source": {}},
            "fixture",
            diagnostic_only=False,
        )
        == 3
    )
    assert ((phase, "audit") in launched) is audit_required
    assert (SAMPLES[0], "audit") in launched and (SAMPLES[-1], "audit") in launched
    report = json.loads((out / "preflight.json").read_bytes())
    assert report["estimated_wall_seconds"] is None
    assert report["holdout_projection_seconds"] is not None
    if not audit_required:
        audit = json.loads(
            (out / "receipts" / f"{phase}-audit.process.json").read_bytes()
        )
        assert audit["failed_dependencies"] == [failure] and audit["exit_code"] is None
        assert (
            f"{phase}/audit: incomplete audit dependencies: {failure}"
            in report["blockers"]
        )
    plan = json.loads((out / "plan.json").read_bytes())
    assert plan["limits"]["wall_seconds"] == 1800
    assert plan["deadline"] - plan["started"] == 1800
    assert plan["execution_policy_sha256"] == POLICY_SHA256


def test_sustained_slow_roles_rss_and_artifact_limits(measurements):
    _, roles, samples, history = measurements
    for sample in SAMPLES:
        samples[sample]["warm"] = receipt(roles["warm"], update=3)
    samples[SAMPLES[-1]]["share"]["peak_rss_bytes"] = 2**30
    history["artifacts"] = 128 * 2**20 + 1
    output = project(measurements)
    assert output["estimated_wall_seconds"] > 1800
    assert output["status"] == "BLOCKED"
    assert "projected aggregate runtime exceeds frozen ceiling" in output["blockers"]
    assert "per-process RSS reached frozen ceiling" in output["blockers"]
    assert (
        "projected artifacts exceed frozen allowance or available disk"
        in output["blockers"]
    )
    assert output["rss_headroom_bytes"] == 0
    assert output["artifact_headroom_bytes"] == -1


def test_diagnostic_or_disk_shortage_never_authorizes(measurements):
    assert project(measurements, diagnostic_only=True)["status"] == "BLOCKED"
    assert project(measurements, disk_free=100)["status"] == "BLOCKED"


def test_approved_amendment_is_separate_from_original_configuration(measurements):
    bundle, _, _, _ = measurements
    policy = bundle["execution_policy"]
    assert policy["approval"]["date"] == "2026-11-28"
    assert (
        policy["previous_wall_seconds"]
        == bundle["config"]["limits"]["wall_seconds"]
        == 1200
    )
    assert policy["approved_wall_seconds"] == 1800
    assert policy["separate_stage_b_authorization_required"] is True
    assert policy["scientific_settings_unchanged"] is True
    assert record_sha256(policy) == POLICY_SHA256
    projection = project(measurements)
    assert projection["limits"] == {
        "wall_seconds": 1800,
        "rss_bytes": 1073741824,
        "artifact_bytes": 134217728,
    }
    assert projection["execution_policy_sha256"] == POLICY_SHA256
    assert (
        policy["safety_multiplier"]
        == bundle["config"]["preflight"]["safety_multiplier"]
        == 2.5
    )
    assert (
        policy["fixed_overhead_seconds"]
        == bundle["config"]["preflight"]["fixed_overhead_seconds"]
        == 60
    )


@pytest.mark.parametrize(
    "field, expected",
    [
        ("effective_limits", "effective execution limits disagree"),
        ("execution_policy", "approved amendment"),
        ("execution_policy_sha256", "incorrect execution policy SHA-256"),
        ("config", "original frozen protocol"),
    ],
)
def test_tampering_with_policy_or_original_limits_blocks(measurements, field, expected):
    bundle = deepcopy(measurements[0])
    if field == "effective_limits":
        bundle[field]["wall_seconds"] = 2400
    elif field == "execution_policy":
        bundle[field]["approved_wall_seconds"] = 2400
    elif field == "execution_policy_sha256":
        bundle["execution_policy"]["approved_wall_seconds"] = 2400
        bundle[field] = record_sha256(bundle["execution_policy"])
    else:
        bundle[field]["limits"]["wall_seconds"] = 1800
    with pytest.raises(ValueError, match=expected):
        execution_binding(bundle)


@pytest.mark.parametrize("stop", [False, True])
def test_execution_supervisors_share_aggregate_deadline(
    tmp_path, monkeypatch, measurements, stop
):
    bundle = {**measurements[0], "run_matrix": []}
    bundle["config"] = {**bundle["config"], "arms": []}
    root = tmp_path / "execution"
    args = SimpleNamespace(output=root)
    deadlines = []
    now = perf_counter()
    monkeypatch.setattr(cli, "perf_counter", lambda: now)
    monkeypatch.setattr(cli, "gate", lambda *_: "approval")
    monkeypatch.setattr(cli, "emit", lambda _: None)

    def invoke(_args, operation, out, deadline, seed, *, budget):
        assert deadline == budget.deadline
        assert budget.limits == bundle["effective_limits"]
        deadlines.append((operation, deadline))
        if operation in {"warm", "warm-replay"}:
            folder = cli._seed_dir(out, operation, seed)
            folder.mkdir()
            cli._publish_manifest(
                folder / "warm.json",
                {
                    "endpoint": {"model_sha256": f"model-{seed}"},
                    "initial_model_sha256": f"initial-{seed}",
                    "exact_replay": True,
                },
            )
        code = 3 if stop and operation == "share" else 0
        return {"exit_code": code, "reason": "simulated wall stop" if code else None}

    monkeypatch.setattr(cli, "_invoke", invoke)
    monkeypatch.setattr(
        cli,
        "audit_results",
        lambda *_a, **_kw: (
            pytest.fail("audit launched after resource stop")
            if stop
            else {"status_counts": {"COMPLETE": 36}}
        ),
    )
    monkeypatch.setattr(cli, "report_results", lambda *_: {})
    warm_started = now - 250
    assert cli._prepare_warm(args, bundle, "fixture", warm_started) == 0
    assert {deadline for _, deadline in deadlines} == {warm_started + 1800}

    continuation_started = now - 900
    assert cli._cohort(args, bundle, "fixture", continuation_started) == (
        3 if stop else 0
    )
    assert {deadline for role, deadline in deadlines if role == "share"} == {
        continuation_started + 1550
    }
    resources = cli.audit_execution_resources(bundle, "fixture", root)
    assert resources["compliant"] is not stop
    if stop:
        assert "simulated wall stop" in resources["reason"]
        assert not (root / "session.json").exists()
    else:
        assert resources["aggregate_seconds"] == 1150
        assert resources["limits"] == bundle["effective_limits"]


def test_worker_rejects_deadline_override_before_workload(
    tmp_path, monkeypatch, measurements
):
    bundle = measurements[0]
    monkeypatch.setattr(cli, "verified", lambda *_a, **_kw: (bundle, "digest", None))
    monkeypatch.setattr(cli, "gate", lambda *_: "approval")
    monkeypatch.setattr(
        cli, "_execute_role", lambda *_: pytest.fail("workload launched")
    )
    (tmp_path / "warm").mkdir()
    started = perf_counter()
    deadline = started + 1800
    cli._publish_manifest(
        tmp_path / "warm/started.json",
        {
            **cli._execution_identity(bundle, "digest", "approval"),
            "started": started,
            "deadline": deadline,
        },
    )
    args = SimpleNamespace(
        operation="warm", root=tmp_path, seed=260, arm=None, deadline=deadline + 1
    )
    with pytest.raises(ValueError, match="authorized supervisor deadline"):
        cli._worker(args, bundle["config"])


def test_actual_supervisor_budget_uses_sealed_resource_limits(
    tmp_path, monkeypatch, measurements
):
    limits = execution_binding(measurements[0])["limits"]
    clock, rss, artifacts = 1500, 200, 2**27
    monkeypatch.setattr(dynamic_study, "perf_counter", lambda: clock)
    monkeypatch.setattr(dynamic_study, "peak_rss_bytes", lambda: rss)
    monkeypatch.setattr(dynamic_study, "tree_bytes", lambda _: artifacts)
    budget = cli.ResourceBudget(tmp_path, limits, 1800)
    budget.check()
    budget.check_artifacts()
    with pytest.raises(cli.ResourceStop, match="artifact"):
        budget.check(publication_bytes=1)
    clock = 1800
    with pytest.raises(cli.ResourceStop, match="wall clock"):
        budget.check()
    clock = 1500
    rss = 2**30
    with pytest.raises(cli.ResourceStop, match="peak RSS"):
        budget.check()


@pytest.mark.parametrize(
    "alteration",
    [
        {"schema": "reprocore.task025.preflight.v5"},
        {"freeze_sha256": "different-freeze"},
        {"holdout_projection_seconds": 1801},
        {"estimated_wall_seconds": 1801},
        {"limits": {"wall_seconds": 1200, "rss_bytes": 2**30, "artifact_bytes": 2**27}},
        {"execution_policy_sha256": "other-policy"},
        {"source": {"git_head": "other-commit"}},
        {"safety_multiplier": 1.5},
        {"fixed_overhead_seconds": 0},
        {"observations": {}},
        {"peak_rss_bytes": 2**30},
        {"estimated_artifact_bytes": 2**27 + 1},
    ],
)
def test_stage_b_requires_fresh_bound_preflight_and_approved_ceiling(
    tmp_path, measurements, alteration
):
    bundle = measurements[0]
    limits = bundle["config"]["limits"]
    assert limits == {"wall_seconds": 1200, "rss_bytes": 2**30, "artifact_bytes": 2**27}
    digest = "fixture-v6"
    args = SimpleNamespace(
        preflight_record=tmp_path / "preflight.json",
        approval=tmp_path / "approval.json",
    )
    original = {
        **project(measurements),
        "freeze_sha256": digest,
        "source": bundle["source"],
        "synthetic_only": True,
    }

    def write_fixture(preflight):
        raw = json.dumps(preflight).encode()
        args.preflight_record.write_bytes(raw)
        args.approval.write_text(
            json.dumps(
                {
                    "schema": cli.APPROVAL_SCHEMA,
                    "freeze_sha256": digest,
                    "preflight_sha256": sha256(raw).hexdigest(),
                    "execution_policy_sha256": POLICY_SHA256,
                    "limits": bundle["effective_limits"],
                    "stage_b_authorized": True,
                    "independent_reviewer": "unit-test fixture",
                }
            )
        )

    write_fixture(original)
    assert (
        cli.gate(args, digest, bundle) == sha256(args.approval.read_bytes()).hexdigest()
    )
    args.preflight_record.write_bytes(args.preflight_record.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="recorded independent review"):
        cli.gate(args, digest, bundle)
    write_fixture({**original, **alteration})
    with pytest.raises(ValueError, match="successful preflight"):
        cli.gate(args, digest, bundle)
    write_fixture(original)
    approval = json.loads(args.approval.read_bytes())
    approval.pop("execution_policy_sha256")
    args.approval.write_text(json.dumps(approval))
    with pytest.raises(ValueError, match="recorded independent review"):
        cli.gate(args, digest, bundle)


@pytest.mark.parametrize("already_verified", [False, True])
def test_worker_timeout_keeps_manifest_and_terminal_log(
    tmp_path, monkeypatch, already_verified
):
    (tmp_path / "receipts").mkdir()
    sample = SAMPLES[0]
    (tmp_path / sample).mkdir()
    args = SimpleNamespace(
        **{
            field: tmp_path / field
            for field in (
                "bundle",
                "reference_v2",
                "corpus",
                "historical_full",
                "historical_subset",
            )
        }
    )
    prefix = tmp_path / "receipts" / f"{sample}-warm"
    if already_verified:
        prefix.with_suffix(".hardware.json").write_text('{"status":"COMPLETE"}')

    def interrupted(command, *, stdout, timeout, **kwargs):
        stdout.write(b"partial benchmark output\n")
        raise subprocess.TimeoutExpired(command, timeout=timeout)

    monkeypatch.setattr(cli.subprocess, "run", interrupted)
    record = cli._measure_role(args, tmp_path, sample, "warm", 9999, True)
    assert record["status"] == "RESOURCE_STOPPED" and record["exit_code"] == 3
    assert record["hardware_verification"]["status"] == (
        "COMPLETE" if already_verified else "SUPERVISOR_TIMEOUT"
    )
    assert (
        prefix.with_suffix(".terminal.log").read_bytes()
        == b"partial benchmark output\n"
    )
    assert json.loads(prefix.with_suffix(".process.json").read_bytes()) == record


def test_worker_supervisor_terminates_stalled_verification(tmp_path, monkeypatch):
    args = SimpleNamespace(
        **{
            field: tmp_path / field
            for field in (
                "bundle",
                "reference_v2",
                "corpus",
                "historical_full",
                "historical_subset",
            )
        }
    )
    run = subprocess.run

    def stalled(_command, **kwargs):
        # Substitute a stalled process without launching the scientific worker.
        return run([sys.executable, "-c", "import time; time.sleep(60)"], **kwargs)

    monkeypatch.setattr(cli.subprocess, "run", stalled)
    record = cli._invoke(args, "warm", tmp_path, perf_counter() + 0.5, 260)
    assert record["exit_code"] == 3 and record["status"] == "RESOURCE_STOPPED"
    assert record["hardware_verification"]["status"] == "SUPERVISOR_TIMEOUT"
    assert json.loads((tmp_path / "worker-warm-260.json").read_bytes()) == record


def test_worker_cannot_succeed_without_live_hardware_receipt(tmp_path, monkeypatch):
    args = SimpleNamespace(
        **{
            field: tmp_path / field
            for field in (
                "bundle",
                "reference_v2",
                "corpus",
                "historical_full",
                "historical_subset",
            )
        }
    )
    monkeypatch.setattr(
        cli.subprocess, "run", lambda *_args, **_kw: SimpleNamespace(returncode=0)
    )
    record = cli._invoke(args, "warm", tmp_path, perf_counter() + 30, 260)
    assert record["exit_code"] == 2 and record["status"] == "FAILED"
    assert record["hardware_verification"]["status"] == "INCOMPLETE"


@pytest.mark.parametrize("invalid_payload", [b"[]", b'{"invalid": NaN}', b"malformed"])
def test_invalid_process_receipt_is_preserved_and_blocks(
    tmp_path, monkeypatch, invalid_payload
):
    (tmp_path / "receipts").mkdir()
    sample = SAMPLES[0]
    (tmp_path / sample).mkdir()
    path = tmp_path / "receipts" / f"{sample}-warm.json"
    path.write_bytes(invalid_payload)
    args = SimpleNamespace(
        **{
            field: tmp_path / field
            for field in (
                "bundle",
                "reference_v2",
                "corpus",
                "historical_full",
                "historical_subset",
            )
        }
    )
    monkeypatch.setattr(
        cli.subprocess, "run", lambda *args, **kwargs: SimpleNamespace(returncode=0)
    )
    result = cli._measure_role(args, tmp_path, sample, "warm", 9999, True)
    assert result["status"] == "FAILED"
    assert "invalid benchmark receipt" in result["process_failure"]
    assert path.read_bytes() == invalid_payload
