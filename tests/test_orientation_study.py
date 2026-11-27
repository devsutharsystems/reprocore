"""Synthetic regression and CLI controls for Task 014."""

import csv
import json
import math
from pathlib import Path
from statistics import stdev

import pytest
import test_optimizer_study
import torch
from torch import nn

from reprocore.analysis.reproducibility import write_report
from reprocore.data.wikitext import sha256_file
from reprocore.optim import optimizer_study as legacy
from reprocore.optim import orientation_study as study
from reprocore.optim import orientation_study_report as reporting
from reprocore.optim.checkpoint import tensor_sha256
from reprocore.optim.fixed_subspace import FixedSubspaceAdamW
from reprocore.training.config import TrainingConfig
from scripts import run_orientation_study as cli

CONFIG = (
    Path(__file__).resolve().parents[1] / "configs/wikitext2_orientation_study_v1.json"
)
REPRO, POOLED = legacy.PROJECTED
protocol = test_optimizer_study.protocol
tiny_history = test_optimizer_study.tiny_history


def read(path):
    return json.loads(path.read_bytes())


def test_keyed_haar_qr_convention_and_reproducibility():
    seed, name, rank = 240, "blocks.0.attn.q_proj.weight", 4
    key = study.rotation_key(seed, name)
    assert (
        len(
            {
                key,
                study.rotation_key(241, name),
                study.rotation_key(seed, name + ".other"),
            }
        )
        == 3
    )
    rng = torch.random.get_rng_state().clone()
    q = study.haar_rotation(seed, name, rank)
    assert torch.equal(q, study.haar_rotation(seed, name, rank))
    assert torch.equal(rng, torch.random.get_rng_state())
    z = torch.randn(
        rank, rank, dtype=torch.float64, generator=torch.Generator().manual_seed(key)
    )
    r = q.T @ z
    assert torch.all(r.diagonal() > 0)
    torch.testing.assert_close(r, r.triu(), atol=1e-14, rtol=0)
    torch.testing.assert_close(
        q.T @ q, torch.eye(rank, dtype=q.dtype), atol=1e-14, rtol=0
    )
    determinants = [
        torch.linalg.det(study.haar_rotation(s, name, rank)).sign().item()
        for s in (240, 241, 242, 243, 244)
    ]
    assert set(determinants) == {-1, 1}


def test_fp32_subspace_and_gradient_checks():
    u = torch.linalg.qr(
        torch.tensor([[1.0, 2.0], [-2.0, 1.0], [3.0, -4.0], [2.0, 1.0]])
    ).Q
    q = study.haar_rotation(241, "matrix", 2)
    v = (u.double() @ q).float()
    gradients = {
        "a": torch.arange(12, dtype=torch.float32).reshape(4, 3) - 3,
        "b": torch.zeros(4, 3),
    }
    settings = read(CONFIG)["orientations"]
    result = study.basis_diagnostics(u, v, q, gradients, settings)
    assert result["passed"] and result["rank"] == u.shape[1]
    for key in ("canonical_gram_max_abs", "oriented_gram_max_abs", "projector_max_abs"):
        assert result[key] < 4e-7
    for key in (
        "captured_energy_abs_diff",
        "coordinate_relative_error",
        "projection_relative_error",
        "residual_relative_error",
    ):
        assert result["gradients"]["a"][key] < 4e-7
        assert result["gradients"]["b"][key] == 0
    assert not study.basis_diagnostics(u, v * 1.01, q, gradients, settings)["passed"]
    with pytest.raises(legacy.InvalidRun, match="rank or shape"):
        study.basis_diagnostics(u, v[:, :1], q, gradients, settings)


def _optimizer_fixture(u):
    model = nn.Module()
    model.register_parameter(
        "weight", nn.Parameter(torch.tensor([[1.0, 2.0], [3.0, 2.0], [2.0, 5.0]]))
    )
    model.register_parameter("common", nn.Parameter(torch.tensor([3.0, -2.0])))
    settings = TrainingConfig(learning_rate=0.01, weight_decay=0.04, device="cpu")
    return model, FixedSubspaceAdamW(model, {"weight": u}, settings, tail_scale=1.0)


@pytest.mark.parametrize(
    "q",
    [
        torch.tensor([[-1.0, 0.0], [0.0, 1.0]]),
        torch.tensor([[0.0, 1.0], [1.0, 0.0]]),
        torch.tensor([[0.0, -1.0], [1.0, 0.0]]),
    ],
    ids=["sign", "permutation", "signed-permutation"],
)
def test_signed_permutations_preserve_updates(q):
    u = torch.eye(3)[:, :2]
    model, a = _optimizer_fixture(u)
    rotated, b = _optimizer_fixture(u @ q)
    for step in (1, 2, 3):
        g = torch.tensor([[2.0, -1.0], [3.0, 8.0], [-1.0, 2.0]]) - 0.3 * step
        for m, optimizer in ((model, a), (rotated, b)):
            m.weight.grad = g.clone()
            m.common.grad = torch.tensor([2.0, -1.0])
            optimizer.step()
        torch.testing.assert_close(model.weight, rotated.weight, atol=2e-7, rtol=0)
        assert torch.equal(model.common, rotated.common)
        selected_a = a.state_dict()["selected"]["weight"]
        selected_b = b.state_dict()["selected"]["weight"]
        torch.testing.assert_close(q.T @ selected_a["exp_avg"], selected_b["exp_avg"])
        torch.testing.assert_close(
            q.abs().T @ selected_a["exp_avg_sq"], selected_b["exp_avg_sq"]
        )
        assert torch.equal(selected_b["basis"], u @ q)
        assert a.memory() == b.memory()


def test_general_rotation_changes_adam_update_at_fixed_subspace():
    u = torch.eye(3)[:, :2]
    q = torch.tensor([[1.0, -1.0], [1.0, 1.0]]) / math.sqrt(2)
    model, a = _optimizer_fixture(u)
    rotated, b = _optimizer_fixture(u @ q)
    g = torch.tensor([[1.0, -1.0], [3.0, 8.0], [-1.0, 2.0]])
    for m, optimizer in ((model, a), (rotated, b)):
        m.weight.grad = g.clone()
        m.common.grad = torch.tensor([2.0, -1.0])
        optimizer.step()
    assert (model.weight - rotated.weight).abs().max() > 0.009
    assert torch.equal(model.weight[2], rotated.weight[2])
    assert torch.equal(model.common, rotated.common)
    assert a.memory() == b.memory()
    assert b.state_dict()["selected"]["weight"]["exp_avg_sq"].shape == (2, 2)


def test_frozen_grid_has_unique_projected_runs():
    p = read(CONFIG)
    rows = study.crossed_blocks(p)
    assert len(rows) == 18
    assert len({arm for b in rows for arm in b["runs"].values()}) == 36
    assert all(tuple(b["runs"]) == legacy.PROJECTED for b in rows)
    assert {b["schedule"] for b in rows} == {"1"}
    assert {b["orientation_seed"] for b in rows} == {None, 240, 241}
    assert (
        len({(b["initialization_seed"], b["plan"], b["orientation"]) for b in rows})
        == 18
    )
    target = legacy._profile_block(p, rows)
    assert (target["initialization_seed"], target["plan"], target["orientation"]) == (
        180,
        "A",
        "haar_a",
    )


def _synthetic_results(p):
    design = study.crossed_blocks(p)
    runs = {}
    for b in design:
        seed, plan, q = (b[k] for k in ("initialization_seed", "plan", "orientation"))
        for method, key in b["runs"].items():
            canonical_delta = {180: -0.25, 182: 0.125, 184: -0.375}[seed] + (
                0 if plan == "A" else 0.125
            )
            shift = (
                {"canonical": 0.0, "haar_a": 0.5, "haar_b": -0.125}[q]
                if method == REPRO
                else 0.0
            )
            runs[key] = {
                "identity": {
                    "calibration_sha256": plan,
                    "schedule_sha256": "S",
                    "basis_sha256": {"w": method},
                    "rotation_sha256": {"w": q},
                },
                "initial_model_tensor_sha256": {"w": str(seed)},
                "status": "valid",
                "training": [{"step": 1, "window_indices": [2, 3]}],
                "validation": [
                    {"step": 0, "loss": 3.0, "target_tokens": 16},
                    {
                        "step": 40,
                        "loss": 2.0
                        + (canonical_delta + shift if method == REPRO else shift),
                        "target_tokens": 16,
                    },
                ],
                **{key: {"total_state_bytes": 100} for key in reporting.MEMORY},
            }
    return design, runs


def test_paired_sign_shifts_reversals_and_seed_aggregation():
    p = read(CONFIG)
    design, runs = _synthetic_results(p)
    blocks, shifts = reporting.compare(design, runs, 40)
    raw = {"blocks": blocks, "orientation_shifts": shifts, "runs": runs}
    first, rotated_a, rotated_b = blocks[:3]
    assert first[reporting.DELTA] == -0.25 and first["winner"] == REPRO
    assert rotated_a[reporting.DELTA] == 0.25 and rotated_a["winner"] == POOLED
    assert rotated_a["winner_reversal"] and not rotated_b["winner_reversal"]
    assert rotated_a[reporting.EFFECT] == 0.5
    assert shifts[2]["shift"] == 0.5 and shifts[2]["absolute_shift"] == 0.5
    assert shifts[4]["shift"] == -0.125 and shifts[4]["absolute_shift"] == 0.125
    summary = reporting.aggregate(p, raw)
    means = [-0.1875, 0.1875, -0.3125]
    assert (
        summary["selection_by_orientation"]["canonical"][reporting.DELTA]["mean"]
        == sum(means) / 3
    )
    assert summary["selection_by_orientation"]["canonical"][reporting.DELTA][
        "sample_sd"
    ] == stdev(means)
    assert (
        summary["sensitivity_by_method"][REPRO]["mean_absolute_shift"]["mean"] == 0.3125
    )
    assert summary["counts"]["winner_reversals"] == 4
    assert summary["counts"]["tie_transitions"] == 1
    assert summary["counts"]["tied"] == 1
    assert summary["plan_b_minus_a"][0][reporting.DELTA] == 0.125


@pytest.mark.parametrize(
    "fault,code",
    [
        ("pair_rotation", "pairing_mismatch"),
        ("schedule", "pairing_mismatch"),
        ("state_memory", "state_memory_mismatch"),
        ("arm", "nonfinite_loss"),
    ],
)
def test_failed_cells_are_preserved_and_excluded(fault, code):
    p = read(CONFIG)
    design, runs = _synthetic_results(p)
    index = 1
    arm = runs[design[index]["runs"][REPRO]]
    if fault == "pair_rotation":
        arm["identity"]["rotation_sha256"] = {"w": "changed"}
    elif fault == "schedule":
        arm["training"][0]["window_indices"] = [7, 8]
    elif fault == "state_memory":
        arm["memory_final"] = {"total_state_bytes": 101}
    else:
        arm.update(status="invalid", failure={"code": code, "detail": "synthetic"})
    blocks, shifts = reporting.compare(design, runs, 40)
    assert len(blocks) == 18 and len(shifts) == 36
    assert blocks[index]["pair_failures"][0]["code"] == code
    assert blocks[index][reporting.DELTA] is None
    assert blocks[index]["winner_reversal"] is None
    summary = reporting.aggregate(
        p, {"blocks": blocks, "orientation_shifts": shifts, "runs": runs}
    )
    assert (
        summary["selection_by_orientation"]["haar_a"][reporting.DELTA]["mean"] is None
    )
    assert (
        summary["selection_by_orientation"]["haar_a"][reporting.DELTA][
            "available_model_seeds"
        ]
        == 2
    )


def test_rotation_failure_is_kept_without_redraw(monkeypatch):
    p = read(CONFIG)
    original = study.haar_rotation
    target = next(iter(p["selection"]["eligible_matrices"]))
    attempts = []

    def fail_once(seed, name, rank):
        attempts.append((seed, name))
        if (seed, name) == (240, target):
            return torch.zeros((rank, rank), dtype=torch.float64)
        return original(seed, name, rank)

    monkeypatch.setattr(study, "haar_rotation", fail_once)
    records = study.make_rotations(p)
    failed = records["haar_a"][target]
    assert failed["orientation_seed"] == 240
    assert failed["local_seed"] == study.rotation_key(240, target)
    assert failed["failure"]["code"] == "orthogonality_failure"
    assert attempts.count((240, target)) == 1
    assert records["haar_b"][target]["status"] == "valid"
    assert len(attempts) == 24


def test_tiny_cli_freeze_profile_run_and_artifacts(tiny_history, tmp_path, monkeypatch):
    pytest.importorskip("matplotlib")
    historical, _, (old, corpus_dir, reference), corpus = tiny_history
    pinned = tmp_path / "full_corpus" / reference.name
    pinned.parent.mkdir()
    pinned.write_bytes(reference.read_bytes())
    reference = pinned
    historical["selection"]["rank"] = 2
    matrices = historical["selection"]["eligible_matrices"]
    for method in legacy.PROJECTED:
        historical["expected_state_bytes"][method] += sum(
            4 * m + 8 * n for m, n in matrices.values()
        )
    plans, schedules = legacy.freeze_plans(corpus, historical)
    history = tmp_path / "task013"
    originals = {}
    for prefix, records in (("calibration", plans), ("schedule", schedules)):
        for name, record in records.items():
            file = history / f"{prefix}_{name}.json"
            write_report(file, record)
            originals[file.name] = sha256_file(file)
    historical["frozen_artifact_sha256"] = originals
    write_report(history / "protocol.json", historical)

    p = read(CONFIG)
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
        p[key] = historical[key]
    p["primary"]["endpoint"] = 4
    p["continuation"]["schedules"] = {"1": 230}
    p["runtime"].update(
        {
            key: historical["runtime"][key]
            for key in (
                "threads",
                "replay_interruption_step",
                "torch_version",
                "python_major_minor",
            )
        }
    )
    p["historical_task013"].update(
        protocol_sha256=sha256_file(history / "protocol.json"),
        plan_sha256={k: v for k, v in originals.items() if k != "schedule_2.json"},
    )
    p["expected_state_bytes"] = {
        m: historical["expected_state_bytes"][m] for m in legacy.PROJECTED
    }
    cfg = tmp_path / "orientation.json"
    write_report(cfg, p)
    output = tmp_path / "orientation"
    args = [
        "--config",
        str(cfg),
        "--output-dir",
        str(output),
        "--task008-dir",
        str(old),
        "--task013-dir",
        str(history),
        "--corpus-dir",
        str(corpus_dir),
        "--full-manifest",
        str(reference),
    ]

    def reject_redraw(*args):
        pytest.fail("Task 014 attempted to redraw archival training windows")

    monkeypatch.setattr(legacy, "freeze_plans", reject_redraw)
    monkeypatch.setattr(torch, "set_num_interop_threads", lambda _: None)
    monkeypatch.setattr(cli, "_source_revision", lambda: {"git_head": p["git_head"]})
    monkeypatch.setenv("MPLCONFIGDIR", str(tmp_path / "matplotlib"))
    original_extract = legacy.pilot.extract_gradients
    calibration_batches = []

    def observe(model, batch, **kwargs):
        calibration_batches.append(batch[0].tolist())
        return original_extract(model, batch, **kwargs)

    monkeypatch.setattr(legacy.pilot, "extract_gradients", observe)
    threads = torch.get_num_threads()
    deterministic = torch.are_deterministic_algorithms_enabled()
    precision = torch.get_float32_matmul_precision()
    try:
        with torch.random.fork_rng(devices=[]):
            cli.main(["freeze", *args])
            assert not calibration_batches
            assert {
                name: sha256_file(output / name)
                for name in p["historical_task013"]["plan_sha256"]
            } == p["historical_task013"]["plan_sha256"]
            cli.main(["prepare", *args])
            assert len(calibration_batches) == 12
            expected = [
                [
                    corpus.datasets["train"][row["index"]][0].tolist()
                    for row in plans[plan]["pairs"][0][role]
                ]
                for _ in p["checkpoints"]
                for plan in ("A", "B")
                for role in ("batch_a", "batch_b")
            ]
            assert calibration_batches == expected
            for phase in ("profile", "run"):
                cli.main([phase, *args])
    finally:
        torch.set_num_threads(threads)
        torch.use_deterministic_algorithms(deterministic)
        torch.set_float32_matmul_precision(precision)
    assert len(calibration_batches) == 12
    assert all(
        sha256_file(history / name) == digest for name, digest in originals.items()
    )

    run = output / "run"
    raw = read(run / "raw_results.json")
    assert sha256_file(output / "protocol.json") == raw["protocol_sha256"]
    assert sha256_file(output / "prepare" / "manifest.json") == raw["prepared_sha256"]
    assert read(run / "summary.json")["run_counts"] == {"valid": 36}
    assert read(run / "replay.json")["verified"]
    assert len(raw["calibrations"]) == 6
    assert len(raw["blocks"]) == 18
    assert len(raw["orientation_shifts"]) == 36
    assert (
        sum(bool(r.get("profile_prefix_verified")) for r in raw["runs"].values()) == 2
    )
    assert (
        sum(bool(r["replay"] and r["replay"]["verified"]) for r in raw["runs"].values())
        == 2
    )

    for block in raw["blocks"]:
        matched = [raw["runs"][block["runs"][m]] for m in legacy.PROJECTED]
        a, b = matched
        assert a["memory_final"] == b["memory_final"]
        assert (
            a["memory_final"]["total_state_bytes"] == p["expected_state_bytes"][REPRO]
        )
        assert a["initial_model_tensor_sha256"] == b["initial_model_tensor_sha256"]
        assert (
            a["identity"]["calibration_sha256"] == b["identity"]["calibration_sha256"]
        )
        assert a["identity"]["rotation_sha256"] == b["identity"]["rotation_sha256"]
        for r in matched:
            assert r["fresh_optimizer_state_verified"]
            assert r["identity"]["schedule_sha256"] == originals["schedule_1.json"]
            assert [t["window_indices"] for t in r["training"]] == [
                [e["index"] for e in batch] for batch in schedules["1"]["batches"]
            ]
            assert [v["step"] for v in r["validation"]] == [0, 2, 4]
            if r["replay"]:
                saved = torch.load(
                    run / "runs" / r["identity"]["run_id"] / "final.pt",
                    weights_only=True,
                )
                assert {
                    k: tensor_sha256(v["basis"])
                    for k, v in saved["optimizer"]["selected"].items()
                } == r["identity"]["basis_sha256"]
                assert all(
                    v["step"].item() == 4
                    for v in saved["optimizer"]["selected"].values()
                )
    assert (run / "report.md").read_text().count("## ") >= 7
    assert len(list((run / "plots").glob("*.png"))) == 5
    for name, expected in (
        ("training", 144),
        ("validation", 108),
        ("arms", 36),
        ("matched_differences", 18),
        ("orientation_shifts", 36),
        ("seed_aggregates", 3),
        ("memory", 108),
        ("replay", 2),
    ):
        with (run / f"{name}.csv").open() as stream:
            assert len(list(csv.DictReader(stream))) == expected

    (output / "schedule_1.json").write_text("{}")
    frozen = read(output / "protocol.json")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        study.load_frozen(output, frozen["source_revision"], frozen["environment"])
