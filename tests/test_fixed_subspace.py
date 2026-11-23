"""Numerical and storage checks for the FP32 projected update."""

from copy import deepcopy

import pytest
import torch
from torch import nn
from torch.optim import AdamW

from reprocore.optim.checkpoint import same_state
from reprocore.optim.fixed_subspace import FixedSubspaceAdamW, adamw_options
from reprocore.training.config import TrainingConfig


class Weights(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.tensor([[0.2, -0.3], [0.8, 0.6], [0.1, 0.4]]))
        self.bias = nn.Parameter(torch.tensor([-0.5, 0.5]))


def _selected(optimizer):
    return optimizer.state_dict()["selected"]["weight"]


def test_projected_update_moments_bias_correction_and_tail():
    model = Weights()
    basis = torch.tensor([[0.6], [0.8], [0.0]])
    settings = TrainingConfig(
        learning_rate=0.07, betas=(0.4, 0.6), epsilon=0.12, weight_decay=0.04
    )
    optimizer = FixedSubspaceAdamW(model, {"weight": basis}, settings, tail_scale=0.35)
    state = _selected(optimizer)
    assert state["exp_avg"].shape == state["exp_avg_sq"].shape == (1, 2)
    assert state["step"].item() == 0
    assert (
        torch.count_nonzero(state["exp_avg"])
        == torch.count_nonzero(state["exp_avg_sq"])
        == 0
    )
    initial = model.weight.detach().double()
    first, second = (
        torch.zeros(1, 2, dtype=torch.float64),
        torch.zeros(1, 2, dtype=torch.float64),
    )
    u = basis.double()
    gradients = (
        [[2.0, -0.5], [0.5, -0.25], [3.0, -2.0]],
        [[-1.5, 0.25], [-0.2, 0.75], [-4.0, 5.0]],
        [[0.0, 0.0], [0.0, 0.0], [0.0, 0.0]],
    )
    for step, values in enumerate(gradients, 1):
        model.weight.grad = torch.tensor(values)
        gradient = model.weight.grad.double()
        h = u.T @ gradient
        assert h.shape == (1, 2)
        first = 0.4 * first + 0.6 * h
        second = 0.6 * second + 0.4 * h.square()
        adaptive = (first / (1 - 0.4**step)) / (
            (second / (1 - 0.6**step)).sqrt() + 0.12
        )
        direction = u @ adaptive + 0.35 * (gradient - u @ h)
        initial = (1 - 0.07 * 0.04) * initial - 0.07 * direction
        optimizer.step()
        assert state["step"].item() == step
        torch.testing.assert_close(state["exp_avg"], first.float())
        torch.testing.assert_close(state["exp_avg_sq"], second.float())
        torch.testing.assert_close(model.weight, initial.float())


@pytest.mark.parametrize("tail_scale", [0.0, 0.4, 1.0])
def test_pure_tail_matches_raw_gradient_and_single_decay(tail_scale):
    model = Weights()
    basis = torch.tensor([[1.0], [0.0], [0.0]])
    settings = TrainingConfig(learning_rate=0.2, weight_decay=0.25)
    optimizer = FixedSubspaceAdamW(
        model, {"weight": basis}, settings, tail_scale=tail_scale
    )
    model.weight.grad = torch.tensor([[0.0, 0.0], [1.0, -2.0], [3.0, -4.0]])
    expected = 0.95 * model.weight.detach() - 0.2 * tail_scale * model.weight.grad
    optimizer.step()
    torch.testing.assert_close(model.weight, expected)
    assert not torch.count_nonzero(_selected(optimizer)["exp_avg_sq"])
    assert model.bias.grad is None
    assert optimizer.memory()["common_state_bytes"] == 0


@pytest.mark.parametrize("tail_scale", [0.0, 1.0])
def test_identity_basis_matches_adamw(tail_scale):
    model = Weights()
    reference = deepcopy(model)
    settings = TrainingConfig(learning_rate=0.013, epsilon=0.005, weight_decay=0.15)
    projected = FixedSubspaceAdamW(
        model, {"weight": torch.eye(3)}, settings, tail_scale=tail_scale
    )
    full = AdamW(reference.parameters(), **adamw_options(settings))
    rng = torch.Generator().manual_seed(3)
    for step in range(7):
        for p, q in zip(model.parameters(), reference.parameters(), strict=True):
            gradient = None if step == 3 else torch.randn(p.shape, generator=rng)
            p.grad = gradient
            q.grad = gradient.clone() if gradient is not None else None
        projected.step()
        full.step()
        torch.testing.assert_close(model.weight, reference.weight, rtol=1e-6, atol=2e-8)
        torch.testing.assert_close(model.bias, reference.bias, rtol=0, atol=0)
    assert _selected(projected)["step"].item() == 6


@pytest.mark.parametrize(
    "basis, error",
    [
        (torch.zeros(3, 1), "orthonormal"),
        (torch.ones(3, 1), "orthonormal"),
        (torch.tensor([[1.0], [torch.nan], [0.0]]), "orthonormal"),
        (torch.tensor([[1.0, 1.0], [0.0, 0.0], [0.0, 0.0]]), "orthonormal"),
        (torch.eye(2), "compatible"),
        (torch.eye(3, dtype=torch.float64), "compatible"),
        (torch.empty(3, 0), "compatible"),
    ],
)
def test_invalid_basis_rejected(basis, error):
    with pytest.raises(ValueError, match=error):
        FixedSubspaceAdamW(
            Weights(), {"weight": basis}, TrainingConfig(), tail_scale=1.0
        )


def test_exact_storage_distinct_bases_and_frozen_copy():
    settings = TrainingConfig()
    a, b = Weights(), Weights()
    basis_a = torch.eye(3)[:, :1]
    basis_b = torch.eye(3)[:, 1:2]
    first = FixedSubspaceAdamW(a, {"weight": basis_a}, settings, tail_scale=1.0)
    second = FixedSubspaceAdamW(b, {"weight": basis_b}, settings, tail_scale=1.0)
    expected_basis = basis_a.clone()
    basis_a.zero_()
    assert (
        first.memory()["total_state_bytes"] == 36
    )  # 12 basis + 16 moments + 8 counter
    for model, opt in ((a, first), (b, second)):
        for p in model.parameters():
            p.grad = torch.ones_like(p)
        opt.step()
    actual = first.memory()
    assert actual == second.memory()
    assert actual["basis_bytes"] == 12
    assert actual["selected_state_bytes"] == 24
    assert actual["common_state_bytes"] == 20  # two length-2 FP32 moments and a step
    assert actual["total_state_bytes"] == 56
    state = actual["parameters"]["weight"]["tensors"]
    assert state["basis"]["shape"] == [3, 1]
    assert state["exp_avg"]["shape"] == state["exp_avg_sq"]["shape"] == [1, 2]
    assert state["basis"]["storage_bytes"] == 12  # input was a larger storage view
    assert torch.equal(_selected(first)["basis"], expected_basis)


@pytest.mark.parametrize("select_shared", [False, True])
def test_shared_parameters_are_partitioned_and_updated_once(select_shared):
    model = Weights()
    model.alias = model.weight
    if not select_shared:
        model.extra = nn.Parameter(torch.eye(2))
    bases = {"alias": torch.eye(3)} if select_shared else {"extra": torch.eye(2)}
    settings = TrainingConfig(learning_rate=0.1, weight_decay=0.2)
    opt = FixedSubspaceAdamW(model, bases, settings, tail_scale=1.0)
    initial = model.weight.detach().clone()
    model.weight.grad = torch.zeros_like(model.weight)
    opt.step()
    assert model.alias is model.weight
    torch.testing.assert_close(model.weight, initial * 0.98, rtol=0, atol=0)
    state = opt.state_dict()
    assert set(state["selected_names"]).isdisjoint(state["common_names"])
    assert set(state["selected_names"] + state["common_names"]) == set(
        dict(model.named_parameters())
    )
    with pytest.raises(ValueError, match="duplicate selection"):
        FixedSubspaceAdamW(
            model,
            {"alias": torch.eye(3), "weight": torch.eye(3)},
            settings,
            tail_scale=1.0,
        )


@pytest.mark.parametrize("name", ["weight", "bias"])
@pytest.mark.parametrize("value", [torch.nan, torch.inf])
def test_nonfinite_gradient_rejects_both_paths_without_partial_update(name, value):
    model = Weights()
    opt = FixedSubspaceAdamW(
        model, {"weight": torch.eye(3)[:, :1]}, TrainingConfig(), tail_scale=1.0
    )
    for parameter in model.parameters():
        parameter.grad = torch.ones_like(parameter)
    opt.step()
    before = deepcopy(model.state_dict())
    state = deepcopy(opt.state_dict())
    getattr(model, name).grad.fill_(value)
    with pytest.raises(FloatingPointError, match=name):
        opt.step()
    assert same_state(model.state_dict(), before)
    assert same_state(opt.state_dict(), state)


def test_missing_and_zero_gradient_step_and_decay_are_distinct():
    model = Weights()
    optimizer = FixedSubspaceAdamW(
        model,
        {"weight": torch.eye(3)},
        TrainingConfig(learning_rate=0.1, weight_decay=0.2),
        tail_scale=1.0,
    )
    model.weight.grad = torch.ones_like(model.weight)
    optimizer.step()
    weight = model.weight.detach().clone()
    state = deepcopy(optimizer.state_dict())
    optimizer.zero_grad(set_to_none=True)
    optimizer.step()
    assert same_state(optimizer.state_dict(), state)
    assert torch.equal(model.weight, weight)
    model.weight.grad = torch.ones_like(model.weight)
    optimizer.zero_grad(set_to_none=False)
    optimizer.step()
    assert _selected(optimizer)["step"].item() == 2
    assert torch.count_nonzero(_selected(optimizer)["exp_avg"])
    assert not torch.equal(model.weight, weight)


def test_state_load_rejects_incompatible_group_and_basis():
    model = Weights()
    settings = TrainingConfig()
    basis = torch.eye(3)[:, :1]
    optimizer = FixedSubspaceAdamW(model, {"weight": basis}, settings, tail_scale=1.0)
    for p in model.parameters():
        p.grad = torch.ones_like(p)
    optimizer.step()
    state = deepcopy(optimizer.state_dict())
    fresh = FixedSubspaceAdamW(Weights(), {"weight": basis}, settings, tail_scale=1.0)
    bad_group = deepcopy(state)
    bad_group["common"]["param_groups"][0]["lr"] *= 2
    with pytest.raises(ValueError, match="group settings"):
        fresh.load_state_dict(bad_group)
    bad_basis = deepcopy(state)
    bad_basis["selected"]["weight"]["basis"].neg_()
    with pytest.raises(ValueError, match="fixed basis"):
        fresh.load_state_dict(bad_basis)
    fresh.load_state_dict(state)
    assert same_state(state, fresh.state_dict())
