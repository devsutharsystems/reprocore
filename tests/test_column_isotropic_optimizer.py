"""Column-isotropic projected state, reference update and regression controls."""

from copy import deepcopy

import pytest
import torch
from torch import nn
from torch.optim import AdamW

from reprocore.optim.fixed_subspace import (
    ColumnIsotropicProjectedAdamW,
    FixedSubspaceAdamW,
    adamw_options,
)
from reprocore.training.config import TrainingConfig

SETTINGS = TrainingConfig(
    device="cpu",
    learning_rate=0.035,
    weight_decay=0.19,
    betas=(0.72, 0.91),
    epsilon=0.13,
)


def model_fixture():
    model = nn.Module()
    model.weight = nn.Parameter(torch.arange(12, dtype=torch.float32).reshape(4, 3) / 7)
    model.alias = model.weight
    model.common = nn.Parameter(torch.tensor([0.3, -0.7]))
    model.tied_common = model.common
    return model


def test_reference_update_and_tied_parameters():
    model = model_fixture()
    u = torch.tensor([[0.6, 0.0], [0.8, 0.0], [0.0, 0.8], [0.0, 0.6]])
    frozen = u.clone()
    scale = 0.37
    optimizer = ColumnIsotropicProjectedAdamW(
        model, {"alias": u}, SETTINGS, tail_scale=scale
    )
    state = optimizer.state_dict()
    assert state["selected_names"] == ("weight",)
    assert state["common_names"] == ("common",)
    s = state["selected"]["weight"]
    assert {key: value.shape for key, value in s.items()} == {
        "basis": (4, 2),
        "exp_avg": (2, 3),
        "exp_avg_sq": (3,),
        "step": (),
    }
    assert all(s[key].count_nonzero() == 0 for key in ("exp_avg", "exp_avg_sq", "step"))
    with pytest.raises(ValueError, match="duplicate selection"):
        ColumnIsotropicProjectedAdamW(
            model, {"weight": u, "alias": u}, SETTINGS, tail_scale=scale
        )
    u.zero_()

    common = nn.Parameter(model.common.detach().clone())
    reference = AdamW([common], **adamw_options(SETTINGS))
    basis = frozen.double()
    first = torch.zeros((2, 3), dtype=torch.float64)
    second = torch.zeros(3, dtype=torch.float64)
    beta1, beta2 = SETTINGS.betas
    for step in range(1, 5):
        weight = model.weight.detach().double()
        model.weight.grad = (torch.arange(12).reshape(4, 3) * (0.13 * step)).cos() - 0.5
        model.common.grad = torch.tensor([0.8 / step, -1.3])
        common.grad = model.common.grad.clone()
        gradient = model.weight.grad.double()
        h = basis.T @ gradient
        first = beta1 * first + (1 - beta1) * h
        second = beta2 * second + (1 - beta2) * h.square().sum(dim=0) / 2
        proj = basis @ (
            (first / (1 - beta1**step))
            / ((second / (1 - beta2**step)).sqrt() + SETTINGS.epsilon)
        )
        full = proj + scale * (gradient - basis @ h)
        weight = (
            1 - SETTINGS.learning_rate * SETTINGS.weight_decay
        ) * weight - SETTINGS.learning_rate * full

        optimizer.step()
        reference.step()
        torch.testing.assert_close(model.weight, weight.float(), rtol=0, atol=2e-7)
        torch.testing.assert_close(s["exp_avg"], first.float(), rtol=0, atol=1e-7)
        torch.testing.assert_close(s["exp_avg_sq"], second.float(), rtol=0, atol=1e-7)
        assert s["step"].item() == step
        assert torch.equal(s["basis"], frozen)
        assert torch.equal(model.common, common)
        assert model.weight is model.alias
        assert model.common is model.tied_common
        assert len(optimizer.state_dict()["common"]["state"]) == 1


@pytest.mark.parametrize("key", ["basis", "exp_avg", "exp_avg_sq", "step"])
def test_state_load_rejects_wrong_shape(key):
    model = model_fixture()
    optimizer = ColumnIsotropicProjectedAdamW(
        model, {"weight": torch.eye(4)[:, :2]}, SETTINGS, tail_scale=1.0
    )
    state = deepcopy(optimizer.state_dict())
    state["selected"]["weight"][key] = state["selected"]["weight"][key].unsqueeze(0)
    with pytest.raises(ValueError, match=f"invalid state tensor weight.{key}"):
        optimizer.load_state_dict(state)


def test_rank_one_matches_coordinatewise_and_schema_boundary():
    model = model_fixture()
    other = deepcopy(model)
    bases = {"weight": torch.tensor([[0.0], [0.6], [0.8], [0.0]])}
    new = ColumnIsotropicProjectedAdamW(model, bases, SETTINGS, tail_scale=1.0)
    old = FixedSubspaceAdamW(other, bases, SETTINGS, tail_scale=1.0)
    for step in range(3):
        gradient = (torch.arange(12).reshape(4, 3) * 0.33 + step).sin()
        model.weight.grad = other.weight.grad = gradient
        new.step()
        old.step()
        torch.testing.assert_close(model.weight, other.weight, rtol=0, atol=1e-7)
    assert new.memory()["total_state_bytes"] == old.memory()["total_state_bytes"]
    assert new.state_dict()["format_version"] == 2
    assert old.state_dict()["format_version"] == 1
    for a, b in ((new, old), (old, new)):
        with pytest.raises(ValueError, match="format"):
            a.load_state_dict(b.state_dict())


@pytest.mark.parametrize("nonfinite_path", ["weight", "common"])
def test_nonfinite_gradient_rejects_both_paths_before_updates(nonfinite_path):
    model = model_fixture()
    optimizer = ColumnIsotropicProjectedAdamW(
        model, {"weight": torch.eye(4)[:, :2]}, SETTINGS, tail_scale=1.0
    )
    before = deepcopy(model.state_dict())
    for p in model.parameters():
        p.grad = torch.ones_like(p)
    getattr(model, nonfinite_path).grad.flatten()[0] = float("nan")
    with pytest.raises(FloatingPointError, match=nonfinite_path):
        optimizer.step()
    assert all(torch.equal(p, before[name]) for name, p in model.state_dict().items())
    state = optimizer.state_dict()
    assert not state["common"]["state"]
    assert state["selected"]["weight"]["step"].item() == 0


def test_missing_gradient_skips_and_zero_gradient_advances_and_decays():
    model = model_fixture()
    optimizer = ColumnIsotropicProjectedAdamW(
        model, {"weight": torch.eye(4)[:, :2]}, SETTINGS, tail_scale=1.0
    )
    before = model.weight.detach().clone()
    optimizer.step()
    assert torch.equal(model.weight, before)
    model.weight.grad = torch.zeros_like(model.weight)
    optimizer.step()
    assert torch.equal(
        model.weight, before * (1 - SETTINGS.learning_rate * SETTINGS.weight_decay)
    )
    s = optimizer.state_dict()["selected"]["weight"]
    assert s["step"].item() == 1
    assert not s["exp_avg"].count_nonzero() and not s["exp_avg_sq"].count_nonzero()
