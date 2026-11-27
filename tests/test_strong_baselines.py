"""Synthetic checks for Task 018; no cached data or historical checkpoints needed."""

import csv
import json
import os
import subprocess
import sys
from collections import Counter
from copy import deepcopy
from pathlib import Path
from statistics import fmean

import pytest
import torch
from torch import nn
from torch.optim import AdamW
from torch.utils.data import DataLoader, TensorDataset

from reprocore.analysis.gradients import projection_weights
from reprocore.models.transformer import Transformer, TransformerConfig
from reprocore.optim import strong_baselines_inputs as inputs
from reprocore.optim import strong_baselines_report as report
from reprocore.optim import strong_baselines_study as study
from reprocore.optim.checkpoint import model_hashes, same_state
from reprocore.optim.fixed_subspace import ColumnIsotropicProjectedAdamW, adamw_options
from reprocore.optim.independent_seed_inputs import seal_json
from reprocore.optim.orientation_study import _read_sealed
from reprocore.optim.strong_baselines_optim import (
    FullGradientFirstOrder,
    ResidualTailOnly,
    basis_record,
    random_basis,
)
from reprocore.training.config import TrainingConfig

ROOT = Path(__file__).resolve().parents[1]
SETTINGS = TrainingConfig(device="cpu", learning_rate=0.003, weight_decay=0.19)


@pytest.fixture
def config():
    return json.loads(
        (ROOT / "configs/wikitext2_strong_baselines_v1.json").read_bytes()
    )


@pytest.fixture
def model():
    fixture = nn.Module()
    fixture.weight = nn.Parameter(
        torch.arange(12, dtype=torch.float32).reshape(4, 3) / 7
    )
    fixture.alias = fixture.weight
    fixture.common = nn.Parameter(torch.tensor([0.3, -0.7]))
    return fixture


def _random(seed=250, initialization_seed=186, name="weight"):
    return random_basis(
        12, 4, basis_seed=seed, initialization_seed=initialization_seed, parameter=name
    )


def test_random_basis_determinism_and_independence():
    global_rng = torch.get_rng_state()
    result = _random()
    assert torch.equal(global_rng, torch.get_rng_state())
    calibration_a = torch.ones(12, 8)
    calibration_b = torch.zeros_like(calibration_a)
    calibration_a.mul_(100)
    calibration_b[0, 0] = -7
    # The random function has no operands from either calibration, makes its
    # own generator, and agrees after unrelated calibration computations.
    torch.linalg.svd(torch.cat([calibration_a, calibration_b], dim=1))
    torch.randn(10)
    assert torch.equal(result, _random())
    for differing in (
        _random(seed=251),
        _random(initialization_seed=188),
        _random(name="other"),
    ):
        assert not torch.allclose(result @ result.T, differing @ differing.T)


def test_gaussian_qr_and_hash():
    result = _random()
    assert result.shape == (12, 4) and result.dtype == torch.float32
    torch.testing.assert_close(result.T @ result, torch.eye(4), rtol=0, atol=1e-6)
    first = basis_record(result)
    assert first == basis_record(_random())
    assert first["sha256"] != basis_record(_random(251))["sha256"]
    with pytest.raises(ValueError, match="orthogonality"):
        basis_record(torch.ones_like(result))
    with pytest.raises(ValueError, match="rank"):
        random_basis(2, 4, basis_seed=250, initialization_seed=186, parameter="w")


def test_adaptive_selectors_have_identical_state_schema(model):
    method_bases = [torch.eye(4)[:, i : i + 2] for i in range(3)]
    method_bases.append(
        random_basis(4, 2, basis_seed=251, initialization_seed=186, parameter="weight")
    )
    budgets = []
    for basis in method_bases:
        arm = deepcopy(model)
        optimizer = ColumnIsotropicProjectedAdamW(
            arm, {"weight": basis}, SETTINGS, tail_scale=1
        )
        arm.weight.grad, arm.common.grad = (
            torch.ones_like(arm.weight),
            torch.ones_like(arm.common),
        )
        optimizer.step()
        budgets.append(optimizer.memory())
    assert all(budget == budgets[0] for budget in budgets)
    assert budgets[0]["total_state_bytes"] == 96


def test_tail_only_removes_selected_gradient_and_applies_decay(model):
    basis = torch.tensor([[0.6, 0.0], [0.8, 0.0], [0.0, 0.8], [0.0, 0.6]])
    tail_scale = 0.7
    optimizer = ResidualTailOnly(
        model, {"weight": basis}, SETTINGS, tail_scale=tail_scale
    )
    reference_basis = basis.clone()
    basis.zero_()
    before = model.weight.detach().clone()
    grad = torch.arange(12, dtype=torch.float32).view(4, 3) / 11 - 0.4
    model.weight.grad = grad.clone()
    model.common.grad = torch.tensor([0.2, -0.4])
    optimizer.step()
    state = optimizer.state_dict()
    assert set(state["bases"]) == {"weight"}
    assert set(state["common"]["state"]) == {0}
    after_decay = before * (1 - SETTINGS.learning_rate * SETTINGS.weight_decay)
    tail = grad - reference_basis @ (reference_basis.T @ grad)
    torch.testing.assert_close(
        model.weight, after_decay - SETTINGS.learning_rate * tail_scale * tail
    )
    torch.testing.assert_close(
        reference_basis.T @ (model.weight - after_decay),
        torch.zeros(2, 3),
        atol=1e-7,
        rtol=0,
    )
    measured = optimizer.memory()
    assert measured["parameters"]["weight"]["tensors"].keys() == {"basis"}
    assert measured["basis_bytes"] == 32 and measured["selected_state_bytes"] == 0
    assert measured["total_state_bytes"] == 52


@pytest.mark.parametrize("lr", [0.003, 0.010, 0.030])
def test_first_order_uses_full_gradient_and_keeps_common_adamw(model, lr):
    optimizer = FullGradientFirstOrder(model, ("weight",), SETTINGS, selected_lr=lr)
    before = model.weight.detach().clone()
    common = nn.Parameter(model.common.detach().clone())
    adamw = AdamW([common], **adamw_options(SETTINGS))
    for step in range(4):
        grad = torch.sin(torch.arange(12).view(4, 3) + step)
        model.weight.grad = grad
        model.common.grad = common.grad = torch.tensor([0.2 - step, -0.4])
        optimizer.step()
        adamw.step()
        before = (
            1 - SETTINGS.learning_rate * SETTINGS.weight_decay
        ) * before - lr * grad
        torch.testing.assert_close(model.weight, before)
        assert torch.equal(model.common, common)
    state = optimizer.state_dict()
    assert state["selected_names"] == ("weight",) and state["common_names"] == (
        "common",
    )
    assert state["bases"] == {}
    assert same_state(state["common"], adamw.state_dict())
    assert optimizer.memory()["total_state_bytes"] == 20


@pytest.mark.parametrize(
    "names", [("weight", "weight"), ("missing",), ("common",), ("alias",)]
)
def test_partition_rejects_missing_duplicate_and_nonmatrix_parameters(model, names):
    with pytest.raises(ValueError):
        FullGradientFirstOrder(model, names, SETTINGS, selected_lr=0.003)


def test_grid_shares_runs_and_has_exact_counts(config):
    design = inputs.design(config)
    assert Counter(run["mode"] for run in design["runs"]) == {
        "adaptive": 18,
        "tail_only": 18,
        "first_order": 9,
        "adamw": 3,
    }
    assert len({run["id"] for run in design["runs"]}) == 48
    assert {
        run["selected_lr"] for run in design["runs"] if run["mode"] == "first_order"
    } == {0.003, 0.010, 0.030}
    assert sum(run["replay"] for run in design["runs"]) == 6
    for a, b in zip(design["blocks"][::2], design["blocks"][1::2], strict=True):
        assert a["seed"] == b["seed"]
        assert sum(a["runs"][method] == b["runs"][method] for method in a["runs"]) == 8
        assert (
            a["runs"]["reproducibility-adaptive"]
            != b["runs"]["reproducibility-adaptive"]
        )


def _fake_runs(config):
    design = inputs.design(config)
    runs = {}
    for spec in design["runs"]:
        repro = spec["selector"] == "reproducibility" and spec["mode"] == "adaptive"
        losses = (
            [2.0, 2.0]
            if not repro
            else [
                1.99,
                2.0
                + {
                    (186, "A"): -0.005,
                    (186, "B"): 0.001,
                    (188, "A"): 0.005,
                    (188, "B"): 0.003,
                    (190, "A"): 0.0005,
                    (190, "B"): 0.0025,
                }[spec["seed"], spec["plan"]],
            ]
        )
        runs[spec["id"]] = {
            **study.run_result(spec),
            "status": "valid",
            "validation": [
                {"step": step, "loss": loss}
                for step, loss in zip((40, 80), losses, strict=True)
            ],
        }
    return design, runs


def test_primary_secondary_paired_sign_preserved_and_equal_weighting(config):
    design, runs = _fake_runs(config)
    rows = report.comparisons(config, design, runs)
    seeds = [186, 188, 190]
    summary = report.aggregate(rows, seeds)
    step80 = next(
        row
        for row in summary
        if row["family"] == "selector"
        and row["contrast"] == "energy_pooled"
        and row["step"] == 80
    )
    assert step80["by_seed"] == pytest.approx(
        {"186": -0.002, "188": 0.004, "190": 0.0015}
    )
    assert step80["equal_seed_mean"] == pytest.approx(fmean((-0.002, 0.004, 0.0015)))
    assert step80["favorable"] == 1 and step80["unfavorable"] == 5
    assert step80["best"] == pytest.approx(-0.005) and step80["worst"] == pytest.approx(
        0.005
    )
    step40 = next(
        row
        for row in summary
        if row["family"] == "selector"
        and row["contrast"] == "energy_pooled"
        and row["step"] == 40
    )
    assert step40["equal_seed_mean"] == pytest.approx(-0.01)
    gates = report.decisions(config, summary, runs, {"break_even_vs": {}})
    assert gates[0]["status"] == "failed"


def test_invalid_primary_cell_disables_cohort_mean_and_keeps_partial_loss(config):
    design, runs = _fake_runs(config)
    failed = runs["seed-186-A-reproducibility-adaptive"]
    failed["status"] = "invalid"
    assert failed["validation"][-1]["step"] == 80 and report.outcome(failed, 80) is None
    summary = report.aggregate(
        report.comparisons(config, design, runs), [186, 188, 190]
    )
    row = next(
        row
        for row in summary
        if row["family"] == "selector"
        and row["contrast"] == "energy_pooled"
        and row["step"] == 80
    )
    assert row["by_seed"]["186"] is None and row["invalid"] == 1
    assert (
        row["equal_seed_mean"] is None and row["sample_sd_across_model_seeds"] is None
    )


def test_compute_components_and_no_break_even_for_slower_method():
    result = {
        "training": [
            {
                "forward_backward_seconds": 1.0,
                "clipping_seconds": 0.1,
                "optimizer_seconds": 0.2,
                "diagnostic_seconds": 0.4,
                "update_compute_seconds": 1.3,
            }
        ],
        "validation": [{"seconds": 0.7}],
    }
    measured = study.timing(result, 3)
    assert measured["update_compute_seconds"] == pytest.approx(
        measured["forward_backward_seconds"]
        + measured["clipping_seconds"]
        + measured["optimizer_seconds"]
    )
    assert measured["evaluation_seconds"] == 0.7 and measured["wall_seconds"] == 3
    assert report._break_even(0.1, -0.001, 80)["break_even_updates"] is None
    assert report._break_even(0.2, 0.01, 80)["break_even_updates"] == 20


def test_seal_and_basis_manifest_detect_mutation(tmp_path):
    path = tmp_path / inputs.PROTOCOL
    record = {"schema": 1, "schedule_seed": 234}
    digest = seal_json(path, record)
    assert _read_sealed(path) == (record, digest)
    path.write_text('{"schema": 1, "schedule_seed": 235}')
    with pytest.raises(ValueError, match="SHA-256"):
        _read_sealed(path)
    directory = tmp_path / "bases" / "186-random_R1"
    directory.mkdir(parents=True)
    tensors = {"weight": _random()}
    metadata = inputs._save_bases(
        directory, {"random_R1": tensors}, {"status": "valid"}
    )
    cfg = {"eligible_parameters": {"weight": [12, 8]}, "selection": {"rank": 4}}
    inputs.verify_basis_manifest(tmp_path, cfg, {"186-random_R1": metadata})
    with (directory / "bases.pt").open("ab") as stream:
        stream.write(b"x")
    with pytest.raises(ValueError, match="SHA-256"):
        inputs.verify_basis_manifest(tmp_path, cfg, {"186-random_R1": metadata})


@pytest.mark.parametrize("mode", ["adaptive", "tail_only", "first_order", "adamw"])
def test_exact_cpu_replay_and_shared_schedule(tmp_path, config, mode):
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        generator = torch.Generator().manual_seed(19)
        model_config = TransformerConfig(
            vocab_size=13,
            context_length=4,
            n_layers=1,
            d_model=8,
            n_heads=2,
            mlp_ratio=2,
            dropout=0,
            tie_weights=True,
        )
        initial = Transformer(model_config)
        weights = {
            key: value.detach().clone() for key, value in initial.state_dict().items()
        }
        h = model_hashes(initial)
        eligible = projection_weights(initial)
        bases = (
            {key: torch.eye(w.size(0))[:, :2] for key, w in eligible.items()}
            if mode in {"adaptive", "tail_only"}
            else None
        )
        ordinary = tuple(
            p for key, p in initial.named_parameters() if key not in eligible
        )
        common = sum(p.numel() * 8 + 4 for p in ordinary)
        basis = sum(w.size(0) * 2 * 4 for w in eligible.values())
        config["memory"].update(
            model_bytes=sum(p.numel() * 4 for p in initial.parameters()),
            adaptive_bytes=common
            + basis
            + sum((2 + 1) * w.size(1) * 4 + 8 for w in eligible.values()),
            tail_only_bytes=common + basis,
            first_order_bytes=common,
            adamw_bytes=sum(p.numel() * 8 + 4 for p in initial.parameters()),
        )
        del initial
        config["selection"]["rank"] = 2
        config["continuation"]["training"]["max_steps"] = 4
        config["continuation"]["evaluation_steps"] = [0, 2, 4]
        config["replay"]["interruption_step"] = 2
        config["validation_target_tokens"] = 32
        tokens = torch.randint(13, (8, 5), generator=generator)
        dataset = TensorDataset(tokens[:, :-1], tokens[:, 1:])
        loader = DataLoader(dataset, batch_size=2, generator=generator)
        batches = ((0, 1), (2, 3), (4, 5), (6, 7))
        observed = []

        def factory():
            model = Transformer(model_config)
            model.load_state_dict(weights)
            observed.append(model_hashes(model))
            return model

        spec = {"mode": mode, "selected_lr": 0.003, "replay": True}
        result = study.run_result(spec)
        study.run_arm(
            tmp_path,
            spec,
            factory,
            bases,
            dataset,
            loader,
            batches,
            config,
            {"initial_model_tensor_sha256": h},
            lambda: None,
            result,
        )
        assert result["status"] == "valid" and result["replay"]["status"] == "exact"
        assert all(result["replay"]["restored"].values()) and all(
            result["replay"]["endpoint"].values()
        )
        assert observed == [h, h]
        assert [row["window_indices"] for row in result["training"]] == list(
            map(list, batches)
        )
        assert [row["step"] for row in result["validation"]] == [0, 2, 4]
        assert (
            result["memory"]["1"]["total_state_bytes"]
            == config["memory"][f"{mode}_bytes"]
        )
    finally:
        torch.set_num_threads(previous_threads)


def test_export_json_and_csv_preserve_all_planned_failures(tmp_path, config):
    design = inputs.design(config)
    runs = {
        spec["id"]: {
            **study.run_result(spec),
            "status": "blocked",
            "failure": {"code": "missing_checkpoint"},
        }
        for spec in design["runs"]
    }
    summary = report.export(tmp_path, config, design, runs, {}, {}, {}, [])
    assert summary["valid_runs"] == 0 and summary["planned_runs"] == 48
    assert all(gate["status"] == "inconclusive" for gate in summary["decisions"])
    data = json.loads((tmp_path / "raw_results.json").read_bytes())
    assert len(data["runs"]) == 48
    with (tmp_path / "endpoints.csv").open() as stream:
        assert (
            sum(
                row["failure"] == "missing_checkpoint" for row in csv.DictReader(stream)
            )
            == 48
        )


def test_cli_smoke_missing_archive_keeps_grid(tmp_path):
    output = tmp_path / "task018"
    result = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/run_strong_baselines.py"),
            "--output-dir",
            str(output),
            "--task016",
            str(tmp_path / "missing_archive"),
        ],
        env={**os.environ, "PYTHONPATH": str(ROOT)},
        capture_output=True,
        text=True,
        check=False,
    )
    assert (
        result.returncode == 1 and "preserved invalid or blocked runs" in result.stderr
    )
    raw = json.loads((output / "run/raw_results.json").read_bytes())
    assert len(raw["runs"]) == 48
    assert all(run["status"] == "blocked" for run in raw["runs"].values())
