"""Synthetic checks for the Task 019 audit and public evidence contract."""

import csv
import json
import subprocess
import sys
from hashlib import sha256

import pytest

from scripts import audit_memory_accuracy_tradeoff as audit


def test_paired_signs_and_missing_random_draw():
    runs = {
        key: {"status": "valid", "validation": [{"step": 80, "loss": loss}]}
        for key, loss in (("repro", 2.0), ("pooled", 1.0), ("r1", 2.5), ("r2", 3.5))
    }
    arms = {method: "pooled" for method in audit.COMPARATORS}
    arms.update(
        {
            audit.REPRO: "repro",
            "random_R1-adaptive": "r1",
            "random_R2-adaptive": "r2",
        }
    )
    blocks = [{"seed": 1, "plan": "A", "runs": arms}]
    rows = audit.matched_rows(runs, blocks, [80])
    by_method = {r["comparator"]: r for r in rows}
    assert by_method["energy_pooled-adaptive"]["delta"] == 1.0
    assert by_method["random_average-adaptive"]["delta"] == -1.0
    assert by_method["random_average-adaptive"]["comparator_runs"] == "r1|r2"

    runs["r2"]["validation"] = []
    rows = audit.matched_rows(runs, blocks, [80])
    assert (
        next(r for r in rows if r["comparator"] == "random_average-adaptive")["delta"]
        is None
    )


def test_equal_plan_then_equal_seed_weighting_and_sign_counts():
    rows = [
        {"seed": seed, "plan": plan, "delta": delta}
        for seed, plan, delta in ((1, "A", -5), (1, "B", 1), (2, "A", 2), (2, "B", 6))
    ]
    result = audit.describe(rows, (1, 2), ("A", "B"))
    assert result["seed_1_mean"] == -2
    assert result["seed_2_mean"] == 4
    assert result["plan_A_mean"] == -1.5
    assert result["plan_B_mean"] == 3.5
    assert result["equal_seed_mean"] == 1
    assert result["seed_sample_sd"] == pytest.approx(18**0.5)
    assert (result["negative"], result["positive"]) == (1, 3)
    assert (result["best"], result["worst"]) == (-5, 6)

    incomplete = audit.describe(rows[:-1], (1, 2), ("A", "B"))
    assert incomplete["seed_2_mean"] is None
    assert incomplete["equal_seed_mean"] is None
    assert incomplete["missing"] == 1


def test_shared_controls_count_once():
    specs = [{"id": run} for run in ("repro-A", "repro-B", "r1", "r2", "adamw")]
    blocks = [
        {"runs": {"repro": f"repro-{plan}", "r1": "r1", "r2": "r2", "adamw": "adamw"}}
        for plan in ("A", "B")
    ]
    assert len(audit.distinct_runs(specs, blocks)) == 5
    with pytest.raises(ValueError, match="unique run"):
        audit.distinct_runs([*specs, specs[-1]], blocks)


def test_memory_uses_backing_bytes_and_does_not_double_count_common_state():
    memory = audit.account_memory(
        {
            "parameters": {
                "weight": {
                    "path": "selected",
                    "tensors": {
                        "basis": {"bytes": 4, "storage_bytes": 8},
                        "exp_avg": {"bytes": 4, "storage_bytes": 4},
                        "exp_avg_sq": {"bytes": 4, "storage_bytes": 4},
                        "step": {"bytes": 8, "storage_bytes": 8},
                    },
                },
                "bias": {
                    "path": "common",
                    "tensors": {"exp_avg": {"bytes": 4, "storage_bytes": 4}},
                },
            },
            "model_parameter_bytes": 20,
        }
    )
    assert memory["fixed_basis_bytes"] == 8
    assert memory["common_adamw_bytes"] == 4
    assert memory["common_first_moment_bytes"] == 4
    assert memory["selected_step_counter_bytes"] == 8
    assert memory["optimizer_state_bytes"] == 28
    assert memory["combined_bytes"] == 48


def test_pareto_strictness_tradeoffs_and_missing_loss():
    assert audit.dominates(1, 10, 2, 10)
    assert audit.dominates(1, 10, 1, 11)
    assert not audit.dominates(1, 10, 1, 10)
    assert not audit.dominates(1, 20, 2, 10)
    assert not audit.dominates(2, 10, 1, 20)
    assert not audit.dominates(1, 10, None, 20)


def test_compute_missing_is_unknown_and_slower_repro_never_breaks_even():
    run = {
        "status": "valid",
        "spec": {"mode": "adaptive", "plan": None, "variant": audit.REPRO},
        "training": [{"step": 1}],
        "timing": {"optimizer_seconds": 0.14},
    }
    rows, updates, setup, random = audit.compute_rows({"test": run}, {}, {})
    assert setup is random is None
    assert updates[audit.REPRO] is None
    optimizer = [
        r
        for r in rows
        if r["scope"] == "method_per_update" and r["metric"] == "optimizer_seconds"
    ]
    assert optimizer[0]["seconds"] == 0.14
    assert audit.break_even(setup, 2, 1, 80)["net_seconds_saved_at_horizon"] is None
    slower = audit.break_even(0.5, 2, 1, 80)
    assert slower["net_seconds_saved_at_horizon"] == -80.5
    assert slower["break_even_updates"] is None
    assert audit.break_even(0.5, 1, 1.25, 80)["break_even_updates"] == 2


def test_source_digest_explicitly_verified_and_mismatch_fails(tmp_path):
    source = tmp_path / "input.json"
    data = b'{"status":"valid"}\n'
    source.write_bytes(data)
    digest = sha256(data).hexdigest()
    source.with_suffix(".sha256").write_text(f"{digest}  input.json\n")
    inventory = audit.Sources(tmp_path)
    assert inventory.sealed("input.json", digest) == {"status": "valid"}
    assert inventory.inventory["input.json"] == {
        "sha256": digest,
        "matched_expected_sha256": True,
    }
    source.write_bytes(b"{}\n")
    with pytest.raises(ValueError, match="SHA-256"):
        audit.Sources(tmp_path).sealed("input.json", digest)


def test_stable_exports_keep_historical_inputs_read_only(tmp_path):
    archive = tmp_path / audit.ARCHIVE
    archive.mkdir(parents=True)
    old = archive / "frozen.csv"
    old.write_bytes(b"pre-existing bytes")
    output = tmp_path / audit.LOCAL
    output.mkdir()
    export = output / old.name
    export.hardlink_to(old)
    data = audit.csv_bytes([{"method": "a", "delta": -1}, {"method": "b", "delta": 2}])
    assert data == b"method,delta\na,-1\nb,2\n"
    for _ in range(2):
        audit.write_exports(tmp_path, audit.LOCAL, {old.name: data})
        assert export.read_bytes() == data
        assert old.read_bytes() == b"pre-existing bytes"
    export.unlink()
    export.symlink_to(old)
    with pytest.raises(ValueError, match="redirected"):
        audit.write_exports(tmp_path, audit.LOCAL, {old.name: data})
    assert old.read_bytes() == b"pre-existing bytes"


def test_public_pairs_match_all_run_losses_and_aggregate():
    evidence = audit.ROOT / audit.PUBLIC

    def table(name):
        with (evidence / name).open(newline="") as stream:
            return list(csv.DictReader(stream))

    index = json.loads((evidence / "evidence_provenance.json").read_bytes())
    for filename, expected in index["data_files_sha256"].items():
        assert sha256((evidence / filename).read_bytes()).hexdigest() == expected
    endpoints = table("task018_unique_runs.csv")
    runs = {r["run_id"]: r for r in endpoints}
    assert len(endpoints) == len(runs) == 48
    assert index["logical_run_references"] == 72
    matched = table("task018_matched_deltas.csv")
    assert len(matched) == 108
    for row in matched:
        field = f"step_{row['step']}_nats_per_token"
        left = float(runs[row["repro_run"]][field])
        right = audit.mean(
            float(runs[key][field]) for key in row["comparator_runs"].split("|")
        )
        assert (float(row["repro_loss"]), float(row["comparator_loss"])) == (
            left,
            right,
        )
        assert float(row["delta"]) == left - right
    for result in table("task018_loss_summary.csv"):
        rows = [
            {**r, "seed": int(r["seed"]), "delta": float(r["delta"])}
            for r in matched
            if (r["step"], r["comparator"]) == (result["step"], result["comparator"])
        ]
        values = audit.describe(rows, (186, 188, 190), ("A", "B"))
        assert all(result[key] == str(value) for key, value in values.items())
    adverse = next(
        r
        for r in table("task018_loss_summary.csv")
        if r["step"] == "80" and r["comparator"] == "adamw"
    )
    assert (adverse["negative"], adverse["positive"]) == ("0", "6")
    assert float(adverse["equal_seed_mean"]) == pytest.approx(0.0639505263)


def test_audit_cli_help_and_missing_archive(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(audit, "ROOT", tmp_path)
    with pytest.raises(SystemExit) as help_exit:
        audit.main(["--help"])
    assert help_exit.value.code == 0
    assert "--check-public" in capsys.readouterr().out
    with pytest.raises(SystemExit) as error_exit:
        audit.main(["--check-public"])
    assert error_exit.value.code == 1
    assert "Cannot verify Task 018 archive" in capsys.readouterr().err
    assert not (tmp_path / audit.PUBLIC).exists()
    assert not (tmp_path / audit.LOCAL).exists()


def test_synthetic_optimizer_cli():
    completed = subprocess.run(
        [sys.executable, str(audit.ROOT / "scripts/smoke_fixed_subspace.py")],
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(completed.stdout) == {
        "device": "cpu",
        "optimizer_state_bytes": 52,
        "status": "ok",
        "updates": 1,
    }
