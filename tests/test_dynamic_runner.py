"""Train-only calibration, allocator adapters and independent exact CPU replay."""

import json
import random
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from dynamic_fixture import (
    CUTS,
    assert_exact,
    checkpoint_payload,
    fixture,
    fresh_runner,
    resume_runner,
)

from reprocore.optim import dynamic_candidates
from reprocore.optim.checkpoint import CPU
from reprocore.optim.dynamic_allocation import MatrixSpec, own_basis, quantize_utility
from reprocore.optim.dynamic_candidates import (
    choose_training_bases,
    extract_training_triplet,
)
from reprocore.optim.dynamic_runner import FrozenBatches
from reprocore.training.checkpoint import capture_rng, restore_rng

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def cpu_state():
    previous = torch.get_num_threads()
    rng = capture_rng(CPU)
    torch.set_num_threads(2)
    try:
        yield
    finally:
        torch.set_num_threads(previous)
        restore_rng(rng, CPU)


def _process(output, *args):
    result = subprocess.run(
        [
            sys.executable,
            str(ROOT / "tests" / "dynamic_fixture.py"),
            str(output),
            *map(str, args),
        ],
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    return json.loads(result.stdout)


def test_fresh_process_exact_replay_on_canonical_schedule(tmp_path):
    reference_dir = tmp_path / "reference"
    smoke = _process(reference_dir)
    assert smoke["budget"] == smoke["live_bytes"] == 4424
    assert [row["step"] for row in smoke["refresh"]] == [20, 40, 60]
    assert smoke["refresh"][0]["ranks"] != dict.fromkeys(
        smoke["refresh"][0]["ranks"], 2
    )
    assert smoke["refresh"][1]["ranks"] == smoke["refresh"][0]["ranks"]
    assert [row["resets"] for row in smoke["refresh"]] == [6, 6, 0]
    replay = _process(tmp_path / "replay", "--replay-from", reference_dir)
    assert replay["exact_replay_steps"] == list(CUTS)
    for cut in CUTS:
        saved = checkpoint_payload(reference_dir / f"step-{cut:08d}.json")
        assert saved["progress"]["next_batch_index"] == cut
        assert saved["progress"]["refresh_cursor"] == sum(
            step <= cut for step in (20, 40, 60)
        )
        assert saved["model"]["state"]["training_forwards"].item() == cut
        assert saved["model"]["buffers"]["calibration_probe"].item() == 0
    final = checkpoint_payload(reference_dir / "step-00000080.json")
    assert [
        m["step"] for m in final["metrics"] if m["validation_loss"] is not None
    ] == [0, 20, 40, 60, 80]
    assert any(row["gradient_norm"] > 1 for row in final["metrics"][1:])


@pytest.mark.parametrize("fail", [False, True])
def test_calibration_preserves_modes_buffers_rng_and_existing_gradients(
    monkeypatch, fail
):
    model, _, _, inputs = fixture()
    model.blocks[0].attn.eval()
    modes = tuple(m.training for m in model.modules())
    original = dynamic_candidates.extract_gradients
    batches = inputs.calibration_triplet(60)
    seen = []

    def extract(model, batch):
        seen.append(batch)
        random.random()
        np.random.random()
        torch.rand(3)
        if fail and len(seen) == 2:
            raise RuntimeError("calibration exception")
        return original(model, batch)

    before_weights = {name: p.detach().clone() for name, p in model.named_parameters()}
    model.calibration_probe.fill_(8)
    references = {}
    for name, p in model.named_parameters():
        p.grad = torch.full_like(p, 42)
        references[name] = p.grad
    monkeypatch.setattr(dynamic_candidates, "extract_gradients", extract)
    rng = capture_rng(CPU)
    if fail:
        with pytest.raises(RuntimeError, match="calibration exception"):
            extract_training_triplet(model, batches)
    else:
        outputs = extract_training_triplet(model, batches)
        assert all(
            not g.requires_grad and g.grad_fn is None and g.dtype == torch.float32
            for bundle in outputs
            for g in bundle.values()
        )
        assert all(grad.count_nonzero() == 0 for grad in outputs[2].values())
        assert any(grad.count_nonzero() for grad in outputs[0].values())
        for before, after in zip(batches, seen, strict=True):
            assert before is after
    assert_exact(capture_rng(CPU), rng)
    assert tuple(m.training for m in model.modules()) == modes
    assert model.training_forwards.item() == 0 and model.calibration_probe.item() == 8
    for name, p in model.named_parameters():
        assert p.grad is references[name] and torch.all(p.grad == 42)
        assert_exact(p, before_weights[name].as_subclass(type(p)))


def _bundle_fixture():
    matrices = (MatrixSpec("a", 4, 4, 1, 3), MatrixSpec("b", 4, 4, 1, 3))
    fit = torch.diag(torch.tensor([4.0, 3.0, 2.0, 1.0]))
    a = {"a": fit, "b": fit.clone()}
    b = {"a": fit / 2, "b": fit * 2}
    c = {
        "a": torch.diag(torch.tensor([1e-25, 3e-25, 8e-25, 0.0])),
        "b": torch.diag(torch.tensor([9e28, 1e28, 1e28, 0.0])),
    }
    ranks = dict.fromkeys(a, 2)
    bases = {name: own_basis(torch.eye(4)[:, :2]) for name in a}
    kwargs = {
        "current_bases": bases,
        "common_elements": {},
        "budget_bytes": 176,
        "completed_step": 20,
        "candidate_rank": 4,
    }
    return matrices, (a, b, c), ranks, kwargs


def test_fp64_capture_drives_deterministic_exact_rank_change():
    matrices, gradients, ranks, kwargs = _bundle_fixture()
    proposal = choose_training_bases(
        matrices, gradients, ranks, method="pooled", **kwargs
    )
    assert proposal.ranks == {"a": 3, "b": 1}
    assert proposal.diagnostics["allocation"]["reserved_bytes"] == 176
    for name in ranks:
        rank = proposal.ranks[name]
        basis = proposal.bases[name]
        g = gradients[2][name].double()
        expected = ((basis.double().T @ g).square().sum() / g.square().sum()).item()
        row = proposal.diagnostics["matrices"][name]["options"][str(rank)]
        assert row["capture"] == pytest.approx(expected, abs=1e-15)
        assert row["utility"] == quantize_utility(expected)
    again = choose_training_bases(
        matrices[::-1], gradients, ranks, method="pooled", **kwargs
    )
    assert_exact(again.bases, proposal.bases)
    assert_exact(again.diagnostics, proposal.diagnostics)


@pytest.mark.parametrize("failure", ["missing", "nonfinite", "solver"])
def test_bad_calibration_inputs_or_required_solver_failure(monkeypatch, failure):
    matrices, gradients, ranks, kwargs = _bundle_fixture()
    if failure == "missing":
        del gradients[1]["b"]
    elif failure == "nonfinite":
        gradients[2]["a"].fill_(float("inf"))
    else:
        original = dynamic_candidates.select_bases

        def fail(*args, **kwargs):
            selections, info = original(*args, **kwargs)
            info["a"]["status"] = "gradient_svd_failed"
            return selections, info

        monkeypatch.setattr(dynamic_candidates, "select_bases", fail)
    with pytest.raises((ValueError, FloatingPointError)):
        choose_training_bases(matrices, gradients, ranks, **kwargs)


def test_degeneracy_uses_valid_current_fallback_and_zero_c_is_byte_identical():
    matrices, gradients, ranks, kwargs = _bundle_fixture()
    a, b, c = gradients
    a["a"].zero_()
    b["a"].zero_()
    c["b"].zero_()
    proposal = choose_training_bases(
        matrices, gradients, ranks, method="pooled", **kwargs
    )
    assert proposal.ranks == ranks
    assert_exact(proposal.bases, kwargs["current_bases"])
    details = proposal.diagnostics["matrices"]
    assert (
        details["a"]["options"]["2"]["status"]
        == "live_basis_fallback:insufficient_energy_rank"
    )
    assert details["b"]["options"] == {
        "2": {"status": "zero_c_live_basis", "capture": 0.0, "utility": 0}
    }
    with pytest.raises(ValueError, match="invalid initial basis"):
        choose_training_bases(
            matrices,
            gradients,
            ranks,
            **(kwargs | {"current_bases": None, "completed_step": 0}),
        )


def test_random_rank_and_basis_streams_independent_of_gradients_and_global_rng():
    matrices, gradients, ranks, kwargs = _bundle_fixture()
    rng = capture_rng(CPU)
    kwargs |= {"method": "random", "draw_seed": 272, "initialization_seed": 260}
    first = choose_training_bases(matrices, gradients, ranks, **kwargs)
    zeros = tuple(
        {name: torch.zeros_like(g) for name, g in bundle.items()}
        for bundle in gradients
    )
    again = choose_training_bases(matrices, zeros, ranks, **kwargs)
    assert first.ranks == again.ranks
    assert_exact(first.bases, again.bases)
    assert first.diagnostics["rank_key"] == "task022/v1|random_rank|272|260|20"
    for name, rank in first.ranks.items():
        key = first.diagnostics["matrices"][name]["options"][str(rank)]["key"]
        assert key == f"task022/v1|random_basis|272|260|20|{name}"
    second = choose_training_bases(
        matrices, gradients, ranks, **(kwargs | {"draw_seed": 273})
    )
    assert all(not torch.equal(first.bases[n], second.bases[n]) for n in ranks)
    assert_exact(capture_rng(CPU), rng)


def test_runner_rejects_changed_input_hash_and_declines_to_repeat_sealed_refresh(
    tmp_path,
):
    runner = fresh_runner()
    manifest = runner.advance(20, directory=tmp_path, checkpoint_at=(20,))[20]
    trusted = runner.inputs
    training = tuple(trusted.training_batch(i) for i in range(80))
    training[0][0][0, 0] = (training[0][0][0, 0] + 1) % 30
    changed = FrozenBatches(
        training,
        {step: trusted.calibration_triplet(step) for step in (0, 20, 40, 60)},
        trusted.validation_batches(),
    )
    with pytest.raises(ValueError, match="frozen inputs"):
        changed.validate(runner.spec)
    replay = resume_runner(manifest)
    assert replay.next_batch_index == 20
    assert replay.optimizer.refresh_cursor == 1
    replay.advance(21)
    assert replay.next_batch_index == 21
    assert [event["step"] for event in replay.optimizer.refresh_history] == [20]
    assert all(p.grad is None for p in replay.model.parameters())
