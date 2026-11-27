"""Task 024 construction, exact updates and transactional refresh tests."""

import weakref
from copy import deepcopy
from dataclasses import replace

import pytest
import torch
from dynamic_fixture import assert_exact
from torch import nn

from reprocore.analysis.gradients import projection_weights
from reprocore.models.transformer import Transformer, TransformerConfig
from reprocore.optim import dynamic_subspace
from reprocore.optim.checkpoint import same_state
from reprocore.optim.dynamic_allocation import (
    MatrixSpec,
    account_state,
    own_basis,
    partition_trainable_parameters,
)
from reprocore.optim.dynamic_subspace import DynamicColumnIsotropicProjectedAdamW
from reprocore.optim.fixed_subspace import ColumnIsotropicProjectedAdamW
from reprocore.training.config import TrainingConfig

SETTINGS = TrainingConfig(
    device="cpu",
    learning_rate=0.035,
    weight_decay=0.19,
    betas=(0.72, 0.91),
    epsilon=0.13,
)


class Weights(nn.Module):
    def __init__(self):
        super().__init__()
        # Intentionally different from allocator order.
        self.z = nn.Parameter(torch.arange(16, dtype=torch.float32).reshape(4, 4) / 9)
        self.y_common = nn.Parameter(torch.tensor([0.3, -0.7]))
        self.a = nn.Parameter(self.z.detach().clone() / 2)
        self.b_common = nn.Parameter(torch.tensor([0.8]))
        self.tied_z = self.z
        self.tied_common = self.y_common


def construct(model=None, bases=None, *, refresh=(1, 2, 3), budget_delta=0):
    model = Weights() if model is None else model
    specs = (MatrixSpec("z", 4, 4, 1, 3), MatrixSpec("a", 4, 4, 1, 3))
    bases = (
        {name: torch.eye(4)[:, :2].contiguous() for name in ("z", "a")}
        if bases is None
        else bases
    )
    budget = 208 + budget_delta  # 2*(24+2*32) selected + (20+12) common.
    return model, DynamicColumnIsotropicProjectedAdamW(
        model,
        specs,
        bases,
        SETTINGS,
        tail_scale=0.37,
        budget_bytes=budget,
        refresh_steps=refresh,
    )


def test_canonical_budget_on_actual_historical_transformer():
    model = Transformer(
        TransformerConfig(
            vocab_size=257,
            context_length=64,
            n_layers=2,
            d_model=64,
            n_heads=4,
            mlp_ratio=2,
        )
    )
    selected, common = partition_trainable_parameters(model, projection_weights(model))
    matrices = tuple(MatrixSpec(name, *p.shape, 2, 7) for name, p in selected.items())
    ranks = dict.fromkeys(selected, 4)
    budget = account_state(
        matrices, ranks, common_elements={name: p.numel() for name, p in common.items()}
    ).reserved_bytes
    bases = {name: torch.eye(p.size(0))[:, :4] for name, p in selected.items()}
    optimizer = DynamicColumnIsotropicProjectedAdamW(
        model, matrices, bases, SETTINGS, tail_scale=1, budget_bytes=budget
    )
    report = optimizer.memory()
    assert model.token_embedding.weight is model.lm_head.weight
    assert len(common) == 24 and len(selected) == 12
    assert report["common_reserved_bytes"] == 176_736
    assert report["selected_fixed_bytes"] == 3_680
    assert report["rank_dependent_bytes"] == 28_672
    assert report["selected_bytes"] == report["live_bytes"] == 32_352
    assert report["reserved_bytes"] == 209_088
    # Initialize common state through the normal step without running a model benchmark.
    for p in model.parameters():
        p.grad = torch.zeros_like(p)
    optimizer.step()
    assert optimizer.memory()["live_bytes"] == 209_088


@pytest.mark.parametrize(
    "failure", ["dtype", "device", "rank", "basis", "budget", "overlap"]
)
def test_construction_rejects_invalid_inputs(failure):
    model = Weights()
    bases = {name: torch.eye(4)[:, :2].contiguous() for name in ("z", "a")}
    if failure == "dtype":
        bases["z"] = bases["z"].double()
    if failure == "device":
        bases["z"] = torch.empty(4, 2, device="meta")
    if failure == "rank":
        bases["z"] = torch.eye(4)
    if failure == "basis":
        bases["z"].fill_(0.5)
    if failure == "overlap":
        model.a = nn.Parameter(model.z.detach())
    with pytest.raises(ValueError):
        construct(model, bases, budget_delta=int(failure == "budget"))


def test_canonical_aliases_and_storage_ownership():
    model = Weights()
    specs = (MatrixSpec("z", 4, 4), MatrixSpec("tied_z", 4, 4))
    with pytest.raises(ValueError, match="duplicate selection"):
        DynamicColumnIsotropicProjectedAdamW(
            model, specs, {}, SETTINGS, tail_scale=1, budget_bytes=208
        )
    with pytest.raises(ValueError, match="canonical"):
        DynamicColumnIsotropicProjectedAdamW(
            model, specs[1:], {}, SETTINGS, tail_scale=1, budget_bytes=208
        )
    parent = torch.eye(4)
    _, optimizer = construct(model, {"z": parent[:, :2], "a": parent[:, :2]})
    parent.zero_()
    for name, state in optimizer.state_dict()["selected"].items():
        assert torch.equal(state["basis"], torch.eye(4)[:, :2])
        assert state["basis"].untyped_storage().nbytes() == 32
        assert state["exp_avg"].shape == (2, 4)
        assert state["exp_avg_sq"].shape == (4,)
        assert state["step"].shape == () and state["step"].dtype == torch.int64
        assert all(
            not state[key].count_nonzero() for key in ("exp_avg", "exp_avg_sq", "step")
        )
        state["basis"].zero_()
        assert torch.equal(optimizer.bases[name], torch.eye(4)[:, :2])


@pytest.mark.parametrize("tail_scale", [0.0, 0.37, 1.0])
def test_no_refresh_exact_fixed_update_and_round_trip(tail_scale):
    model = Weights()
    fixed_model = deepcopy(model)
    initial = torch.tensor([[0.6, 0.0], [0.8, 0.0], [0.0, 0.8], [0.0, 0.6]])
    bases = {"z": initial, "a": initial.flip(0)}
    specs = (MatrixSpec("z", 4, 4), MatrixSpec("a", 4, 4))
    dynamic = DynamicColumnIsotropicProjectedAdamW(
        model,
        specs,
        bases,
        SETTINGS,
        tail_scale=tail_scale,
        budget_bytes=208,
        refresh_steps=(),
    )
    fixed = ColumnIsotropicProjectedAdamW(
        fixed_model, bases, SETTINGS, tail_scale=tail_scale
    )
    generator = torch.Generator().manual_seed(441)
    for step in range(7):
        for index, ((_, p), q) in enumerate(
            zip(model.named_parameters(), fixed_model.parameters(), strict=True)
        ):
            grad = (
                None
                if (step + index) % 5 == 0
                else torch.randn(p.shape, generator=generator)
            )
            if step == 3 and grad is not None:
                grad.zero_()
            p.grad = grad
            q.grad = None if grad is None else grad.clone()
        dynamic_norm = nn.utils.clip_grad_norm_(model.parameters(), 0.31)
        fixed_norm = nn.utils.clip_grad_norm_(fixed_model.parameters(), 0.31)
        assert torch.equal(dynamic_norm, fixed_norm)
        dynamic.step()
        fixed.step()
        assert_exact(model.state_dict(), fixed_model.state_dict())
        for key in ("selected", "common"):
            assert_exact(dynamic.state_dict()[key], fixed.state_dict()[key])
        memory = dynamic.memory()
        assert memory["reserved_bytes"] == 208 and memory["live_bytes"] <= 208
        if step == 2:
            # Resume using different valid initialization bases.
            snapshot = dynamic.state_dict()
            dynamic = DynamicColumnIsotropicProjectedAdamW(
                model,
                specs,
                {name: torch.eye(4)[:, 2:] for name in bases},
                SETTINGS,
                tail_scale=tail_scale,
                budget_bytes=208,
                refresh_steps=(),
            )
            dynamic.load_state_dict(snapshot)
            assert same_state(dynamic.state_dict(), snapshot)
            with pytest.raises(ValueError, match="format"):
                dynamic.load_state_dict(fixed.state_dict())
            with pytest.raises(ValueError, match="format"):
                fixed.load_state_dict(dynamic.state_dict())


@pytest.mark.parametrize("parameter", ["a", "y_common"])
@pytest.mark.parametrize("kind", ["nan", "inf", "sparse"])
def test_bad_gradient_rejected_before_either_path_updates(parameter, kind):
    model, optimizer = construct()
    for p in model.parameters():
        p.grad = torch.ones_like(p)
    p = getattr(model, parameter)
    if kind == "sparse":
        p.grad = p.grad.to_sparse()
    else:
        p.grad.fill_(float(kind))
    before = deepcopy(model.state_dict()), optimizer.state_dict()
    with pytest.raises((ValueError, FloatingPointError), match=parameter):
        optimizer.step()
    assert same_state(before, (model.state_dict(), optimizer.state_dict()))


def _advance(model, optimizer):
    for p in model.parameters():
        p.grad = torch.full_like(p, 0.2)
    optimizer.step()
    optimizer.zero_grad()


def test_refresh_resets_only_changed_and_releases_old_storage():
    model, optimizer = construct()
    _advance(model, optimizer)
    before = deepcopy(model.state_dict()), optimizer.state_dict()["common"]
    old_a, old_z = optimizer._state["a"], optimizer._state["z"]
    weak_z = weakref.ref(old_z.basis)
    del old_z
    ranks, bases = optimizer.ranks, optimizer.bases
    bases["z"] = -bases["z"]
    event = optimizer.refresh(1, ranks, bases)
    assert event["matrices"]["a"]["action"] == "preserve"
    assert optimizer._state["a"] is old_a
    assert event["matrices"]["z"]["kind"] == "same_span_representation_change"
    assert event["matrices"]["z"]["new_age"] == 0
    assert weak_z() is None
    assert same_state(before, (model.state_dict(), optimizer.state_dict()["common"]))
    for key in ("exp_avg", "exp_avg_sq", "step"):
        assert not optimizer.state_dict()["selected"]["z"][key].count_nonzero()
    with pytest.raises(ValueError, match="duplicate"):
        optimizer.refresh(1, ranks, bases)
    _advance(model, optimizer)
    assert optimizer.state_dict()["selected"]["z"]["step"].item() == 1
    ranks = {"a": 3, "z": 1}
    candidate = {
        "a": own_basis(torch.eye(4)[:, :3]),
        "z": own_basis(torch.eye(4)[:, 3:]),
    }
    event = optimizer.refresh(2, ranks, candidate)
    assert optimizer.ranks == ranks
    assert event["matrices"]["a"]["kind"] == "rank_increase"
    assert event["matrices"]["z"]["kind"] == "rank_decrease"
    assert (
        optimizer.memory()["live_bytes"] == optimizer.memory()["reserved_bytes"] == 208
    )
    _advance(model, optimizer)
    candidate["a"] = own_basis(torch.eye(4)[:, 1:])
    event = optimizer.refresh(3, ranks, candidate)
    assert event["matrices"]["a"]["kind"] == "span_replacement"
    assert event["matrices"]["z"]["action"] == "preserve"


@pytest.mark.parametrize(
    "failure",
    [
        "nonfinite",
        "nonorthogonal",
        "mapping",
        "rank",
        "budget",
        "shared",
        "parent_view",
        "moment",
        "staging",
        "precommit",
        "diagnostics",
    ],
)
def test_refresh_rejection_is_atomic(failure, monkeypatch):
    model, optimizer = construct()
    _advance(model, optimizer)
    before = deepcopy(model.state_dict()), optimizer.state_dict()
    live_state = optimizer._state
    ranks, bases = optimizer.ranks, optimizer.bases
    bases["a"] = -bases["a"]
    diagnostics = {}
    if failure == "nonfinite":
        bases["z"].fill_(float("nan"))
    if failure == "nonorthogonal":
        bases["z"].fill_(1)
    if failure == "mapping":
        ranks["unknown"] = ranks.pop("z")
    if failure == "rank":
        ranks["z"] = 4
    if failure == "budget":
        ranks["z"], bases["z"] = 3, own_basis(torch.eye(4)[:, :3])
    if failure == "shared":
        bases["z"] = bases["a"].detach()
    if failure == "parent_view":
        bases["z"] = torch.eye(4)[:, :2]
    if failure in {"moment", "staging"}:
        original = dynamic_subspace.new_reset_state

        def broken(*args, **kwargs):
            if failure == "staging":
                raise RuntimeError("staged allocation failed")
            state = original(*args, **kwargs)
            return replace(state, exp_avg=state.exp_avg.fill_(float("nan")))

        monkeypatch.setattr(dynamic_subspace, "new_reset_state", broken)
    if failure == "precommit":
        original = optimizer._prepare_refresh

        def fail_after_staging(*args):
            original(*args)
            raise RuntimeError("before commit")

        monkeypatch.setattr(optimizer, "_prepare_refresh", fail_after_staging)
    if failure == "diagnostics":
        diagnostics = {"candidate": torch.ones(1)}
    with pytest.raises((ValueError, RuntimeError, TypeError)):
        optimizer.refresh(1, ranks, bases, diagnostics=diagnostics)
    assert optimizer.refresh_cursor == 0 and optimizer._state is live_state
    assert same_state(before, (model.state_dict(), optimizer.state_dict()))
    with pytest.raises(ValueError, match="pending"):
        optimizer.step()
