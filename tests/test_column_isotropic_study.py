"""Task 015 archived-input CLI, invariance fixture, and controlled tiny replay."""

import csv
import json
from pathlib import Path
from statistics import mean, stdev

import pytest
import torch
from test_optimizer_study import protocol as historical_protocol
from test_optimizer_study import single_thread, tiny_history  # noqa: F401

from reprocore.analysis.reproducibility import write_report
from reprocore.data.wikitext import sha256_file
from reprocore.optim import optimizer_study as legacy
from reprocore.optim import orientation_study as orientation
from reprocore.optim import orientation_study_report as reporting
from reprocore.optim.column_isotropic_profile import profile
from scripts import run_column_isotropic_study as cli

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/wikitext2_column_isotropic_study_v1.json"
ORIENTATION_CONFIG = ROOT / "configs/wikitext2_orientation_study_v1.json"


def read(path):
    return json.loads(path.read_bytes())


# tiny_history requests the module-local Task 013 config fixture.
protocol = historical_protocol


def test_frozen_synthetic_numerical_and_memory_controls():
    p = read(CONFIG)
    measured = profile(p)
    assert measured["passed"] and len(measured["rows"]) == 30
    assert {row["fixture"] for row in measured["rows"]} == {
        "rank4_identity",
        "rank4_signed_permutation",
        "rank4_haar_a",
        "rank4_haar_b",
        "rank1_reflection",
    }
    assert all(
        row["direction_max_abs"] == 0
        for row in measured["rows"]
        if row["fixture"] == "rank4_identity"
    )
    controls = measured["controls"]
    assert controls["old_coordinatewise_weight_max_abs"] > 1e-4
    assert controls["old_state_bytes"] - controls["new_state_bytes"] == 60
    assert len(orientation.crossed_blocks(p)) == 18
    assert orientation.make_rotations(p) == orientation.make_rotations(p)


def test_canonical_seed_aggregation_and_incomplete_pair():
    p = read(CONFIG)
    runs = {}
    design = orientation.crossed_blocks(p)
    repro, pooled = legacy.PROJECTED
    seed_plan_delta = {
        (180, "A"): -0.375,
        (180, "B"): 0.125,
        (182, "A"): -0.625,
        (182, "B"): -0.125,
        (184, "A"): 0.25,
        (184, "B"): 0.125,
    }
    for block in design:
        seed, plan, q = (
            block[key] for key in ("initialization_seed", "plan", "orientation")
        )
        for method, identifier in block["runs"].items():
            loss = 2.0
            if method == repro:
                loss += seed_plan_delta[seed, plan] + (0.5 if q != "canonical" else 0)
            runs[identifier] = {
                "identity": {
                    "calibration_sha256": plan,
                    "schedule_sha256": "schedule",
                    "basis_sha256": {"weight": method},
                    "rotation_sha256": {"weight": q},
                },
                "status": "valid",
                "initial_model_tensor_sha256": {"weight": str(seed)},
                "training": [{"step": 1, "window_indices": [4, 5]}],
                "validation": [
                    {"step": 0, "loss": 3.0, "target_tokens": 24},
                    {"step": 40, "loss": loss, "target_tokens": 24},
                ],
                **{slot: {"total_state_bytes": 80} for slot in reporting.MEMORY},
            }

    def canonical():
        blocks, shifts = reporting.compare(design, runs, 40)
        summary = reporting.aggregate(
            p, {"blocks": blocks, "orientation_shifts": shifts, "runs": runs}
        )
        return blocks, summary["selection_by_orientation"]["canonical"][reporting.DELTA]

    blocks, summary = canonical()
    seed_means = [-0.125, -0.375, 0.1875]
    assert summary["mean"] == mean(seed_means)
    assert summary["sample_sd"] == stdev(seed_means)
    assert [
        r[reporting.DELTA] for r in blocks if r["orientation"] == "canonical"
    ] == list(seed_plan_delta.values())
    broken = runs[design[0]["runs"][pooled]]
    broken.update(status="invalid", failure={"code": "nonfinite_gradient"})
    blocks, summary = canonical()
    assert blocks[0][reporting.DELTA] is None
    assert blocks[0]["pair_failures"][0]["code"] == "nonfinite_gradient"
    assert summary == {"mean": None, "sample_sd": None, "available_model_seeds": 2}


def _legacy_archives(tmp_path, tiny, config, paths):
    p13 = tmp_path / "task013"
    p14 = tmp_path / "task014"
    tiny["checkpoints"] = tiny["checkpoints"][:1]
    matrices = tiny["selection"]["eligible_matrices"]
    tiny["selection"]["rank"] = 2
    for method in legacy.PROJECTED:
        tiny["expected_state_bytes"][method] += sum(
            4 * rows + 8 * columns for rows, columns in matrices.values()
        )
    tiny_config = tmp_path / "task013.json"
    write_report(tiny_config, tiny)
    revision = {"git_head": tiny["git_head"]}
    d13 = legacy.freeze(p13, tiny_config, paths, revision, {})
    archived = read(p13 / "protocol.json")
    p14_settings = read(ORIENTATION_CONFIG)
    for key in (
        "git_head",
        "source",
        "model",
        "model_parameter_count",
        "checkpoints",
        "dataset",
        "continuation",
        "selection",
    ):
        p14_settings[key] = tiny[key]
    p14_settings["primary"]["endpoint"] = config["primary"]["endpoint"] = 4
    p14_settings["continuation"] = {**tiny["continuation"], "schedules": {"1": 230}}
    p14_settings["runtime"] = {
        **p14_settings["runtime"],
        **tiny["runtime"],
        "profile_block": {
            "initialization_seed": 180,
            "plan": "A",
            "schedule": "1",
            "orientation": "haar_a",
        },
    }
    p14_settings["expected_state_bytes"] = {
        m: tiny["expected_state_bytes"][m] for m in legacy.PROJECTED
    }
    p14_settings["historical_task013"].update(
        protocol_sha256=d13,
        plan_sha256={
            key: archived["frozen_artifact_sha256"][key]
            for key in (
                "calibration_A.json",
                "calibration_B.json",
                "schedule_1.json",
            )
        },
    )
    f14 = tmp_path / "task014.json"
    write_report(f14, p14_settings)
    p14.mkdir()
    d14 = orientation.freeze(p14, f14, p13, paths, revision, {})
    frozen, _, artifacts = orientation.load_frozen(p14, revision, {})
    prepared_digest = orientation.prepare(
        p14 / "prepare", frozen, d14, artifacts, paths, lambda _: None
    )
    prepared = read(p14 / "prepare/manifest.json")
    cp = tiny["checkpoints"][0]
    checkpoint, corpus, record = orientation._verified_model(
        frozen, cp, artifacts, paths
    )
    schedule = artifacts["schedule_1.json"]
    initial = record["model_tensor_sha256"]
    identity = {
        "initial_model_tensor_sha256": initial,
        "checkpoint_sha256": cp["checkpoint_sha256"],
        "shuffle_seed": cp["shuffle_seed"],
        "schedule_sha256": sha256_file(p14 / "schedule_1.json"),
    }

    def arm(output, settings, method, identifier, fields, bases=None):
        result = legacy.run_arm(
            output / "run/runs" / identifier,
            checkpoint,
            corpus,
            schedule,
            settings,
            method,
            bases,
            {**identity, **fields, "method": method, "run_id": identifier},
            profile=False,
            replay=False,
        )
        assert result["status"] == "valid", result.get("failure")
        return result

    ref_id = legacy.run_id(180, None, "1", legacy.REFERENCE)
    ref = arm(p13, archived, legacy.REFERENCE, ref_id, {})
    write_report(
        p13 / "run/raw_results.json", {"protocol_sha256": d13, "runs": {ref_id: ref}}
    )
    runs = {}
    for block in artifacts["design.json"]["blocks"]:
        plan, q = block["plan"], block["orientation"]
        key = orientation.calibration_key(180, plan)
        entry = prepared["calibrations"][key]
        bundle = entry["prepared_bases"]
        tensors = orientation._load_bases(p14 / "prepare" / key, bundle)
        for method, identifier in block["runs"].items():
            fields = {
                "calibration_sha256": entry["identity"]["calibration_sha256"],
                "rotation_sha256": {
                    n: value["sha256"]
                    for n, value in artifacts["rotations.json"][q].items()
                },
                "basis_sha256": bundle["orientations"][q][method]["basis_sha256"],
            }
            runs[identifier] = arm(
                p14, frozen, method, identifier, fields, tensors[q][method]
            )
    write_report(
        p14 / "run/raw_results.json",
        {"protocol_sha256": d14, "prepared_sha256": prepared_digest, "runs": runs},
    )
    for key in (
        "git_head",
        "source",
        "model",
        "model_parameter_count",
        "checkpoints",
        "dataset",
        "continuation",
        "selection",
        "historical_task013",
    ):
        config[key] = p14_settings[key]
    config["runtime"].update(
        {
            key: tiny["runtime"][key]
            for key in (
                "threads",
                "torch_version",
                "python_major_minor",
                "replay_interruption_step",
            )
        }
    )
    old_bytes = tiny["expected_state_bytes"][legacy.PROJECTED[0]]
    new_bytes = old_bytes - sum(4 * columns for _, columns in matrices.values())
    config["expected_state_bytes"] = dict.fromkeys(legacy.PROJECTED, new_bytes)
    config["historical_state_bytes"] = {
        "coordinatewise": old_bytes,
        "restarted_adamw": ref["memory_final"]["total_state_bytes"],
    }
    config["historical_task013_results_sha256"] = sha256_file(
        p13 / "run/raw_results.json"
    )
    config["historical_task014"] = {
        key: sha256_file(p14 / key) for key in config["historical_task014"]
    }
    return p13, p14


def test_tiny_cli_archived_inputs_and_replay(tiny_history, tmp_path, monkeypatch):  # noqa: F811
    pytest.importorskip("matplotlib")
    tiny, _, (task008, corpus, manifest), _ = tiny_history
    # The CLI requires the output to be outside the historical manifest directory.
    target = tmp_path / "full_manifest" / manifest.name
    target.parent.mkdir()
    target.write_bytes(manifest.read_bytes())
    config = read(CONFIG)
    deterministic = torch.are_deterministic_algorithms_enabled()
    precision = torch.get_float32_matmul_precision()
    threads = torch.get_num_threads()
    monkeypatch.setattr(torch, "set_num_interop_threads", lambda _: None)
    monkeypatch.setattr(cli, "_source_revision", lambda: {"git_head": tiny["git_head"]})
    monkeypatch.setenv("MPLCONFIGDIR", str(tmp_path / "matplotlib"))
    try:
        with torch.random.fork_rng(devices=[]):
            torch.use_deterministic_algorithms(True)
            torch.set_float32_matmul_precision("highest")
            p13, p14 = _legacy_archives(
                tmp_path, tiny, config, (task008, corpus, target)
            )
            settings = tmp_path / "task015.json"
            write_report(settings, config)
            out = tmp_path / "task015"
            arguments = [
                "--config",
                str(settings),
                "--task008-dir",
                str(task008),
                "--corpus-dir",
                str(corpus),
                "--full-manifest",
                str(target),
                "--task013-dir",
                str(p13),
                "--task014-dir",
                str(p14),
                "--output-dir",
                str(out),
            ]
            extract = legacy.pilot.extract_gradients
            calls = []

            def observe(model, batch, **kwargs):
                calls.append(batch[0].tolist())
                return extract(model, batch, **kwargs)

            def unexpected_redraw(*args, **kwargs):
                pytest.fail("Task 015 attempted to redraw an archived plan")

            monkeypatch.setattr(legacy, "freeze_plans", unexpected_redraw)
            monkeypatch.setattr(legacy.pilot, "extract_gradients", observe)
            for phase in ("freeze", "profile", "run"):
                cli.main([phase, *arguments])
    finally:
        torch.set_num_threads(threads)
        torch.use_deterministic_algorithms(deterministic)
        torch.set_float32_matmul_precision(precision)
    planned = [
        read(out / f"calibration_{plan}.json")["pairs"][0] for plan in ("A", "B")
    ]
    _, _, _, original_corpus = tiny_history
    assert calls == [
        [
            original_corpus.datasets["train"][row["index"]][0].tolist()
            for row in pair[role]
        ]
        for pair in planned
        for role in ("batch_a", "batch_b")
    ]
    run = out / "run"
    raw = read(run / "raw_results.json")
    assert sha256_file(out / "protocol.json") == raw["protocol_sha256"]
    assert len(raw["runs"]) == 12 and len(raw["blocks"]) == 6
    assert read(run / "replay.json")["verified"]
    assert read(run / "engineering_summary.json")[
        "all_prespecified_numerical_checks_passed"
    ]
    assert read(run / "failure_audit.json")["failure_count"] == 0
    for block in raw["blocks"]:
        a, b = (raw["runs"][identifier] for identifier in block["runs"].values())
        assert a["initial_model_tensor_sha256"] == b["initial_model_tensor_sha256"]
        assert a["memory_final"] == b["memory_final"]
        assert (
            a["memory_final"]["total_state_bytes"]
            < config["historical_state_bytes"]["coordinatewise"]
        )
        assert (
            block[reporting.DELTA]
            == a["validation"][-1]["loss"] - b["validation"][-1]["loss"]
        )
        for row in (a, b):
            assert [step["window_indices"] for step in row["training"]] == [
                [entry["index"] for entry in batch]
                for batch in read(out / "schedule_1.json")["batches"]
            ]
            final = run / "runs" / row["identity"]["run_id"] / "final.pt"
            assert (
                torch.load(final, weights_only=True)["optimizer"]["format_version"] == 2
            )
    for file, count in (
        ("training", 48),
        ("validation", 36),
        ("numerical_invariance", 8),
        ("historical_comparison", 6),
        ("state_accounting", 36),
    ):
        with (run / f"{file}.csv").open() as stream:
            assert len(list(csv.DictReader(stream))) == count
    assert len(list((run / "plots").glob("*.png"))) == 5

    (out / "schedule_1.json").write_text("{}")
    frozen = read(out / "protocol.json")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        orientation.load_frozen(out, frozen["source_revision"], frozen["environment"])
