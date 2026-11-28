"""Deterministic timing fixtures for the source-bound Task 025 resource gate."""

import json
import subprocess
import sys
from time import perf_counter
from types import SimpleNamespace

import pytest

from reprocore.optim.dynamic_study_inputs import REFRESH_MODES, load_config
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
    bundle = {"config": load_config(), "validation_batches": 233}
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


def test_holdout_is_never_used_to_fit_the_bound(measurements):
    _, roles, samples, _ = measurements
    original = project(measurements)
    arm = "replay-dynamic_repro"
    # A faster launch must not conceal a sustained validation regression.
    samples[SAMPLES[-1]][arm] = receipt(roles[arm], setup=0.1, evaluation=0.45)
    result = project(measurements)
    assert result["estimated_wall_seconds"] == original["estimated_wall_seconds"]
    assert result["role_bounds"][arm]["holdout_exceeds"] == ["validation"]
    assert result["observations"][arm][SAMPLES[-1]]["phases"][
        "validation"
    ] == pytest.approx(0.9)
    assert result["status"] == "BLOCKED"


def test_holdout_process_spike_blocks_and_audit_harness_launch_is_excluded(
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
    assert result["estimated_wall_seconds"] == output["estimated_wall_seconds"]
    assert result["role_bounds"]["warm"]["holdout_exceeds"] == ["complete wall"]
    assert result["status"] == "BLOCKED"


@pytest.mark.parametrize(
    "role,change",
    [
        ("warm", {"work_seconds": float("nan")}),
        ("share", {"elapsed_seconds": -1}),
        ("supervisor", {"peak_rss_bytes": None}),
        ("warm-replay", {"status": "FAILED"}),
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


def test_sustained_slow_roles_rss_and_artifact_limits(measurements):
    _, roles, samples, history = measurements
    for sample in SAMPLES:
        samples[sample]["warm"] = receipt(roles["warm"], update=2)
    samples[SAMPLES[-1]]["share"]["peak_rss_bytes"] = 2**30
    history["artifacts"] = 128 * 2**20 + 1
    output = project(measurements)
    assert output["estimated_wall_seconds"] > 1200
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
