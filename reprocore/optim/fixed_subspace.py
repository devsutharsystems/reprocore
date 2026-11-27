"""FP32 projected AdamW with a fixed left basis and a first-order tail."""

import math
from collections.abc import Mapping
from copy import deepcopy

import torch
from torch import Tensor, nn
from torch.optim import AdamW

from reprocore.training.config import TrainingConfig


def _check_basis(weight: Tensor, basis: Tensor) -> None:
    if (
        weight.ndim != 2
        or basis.ndim != 2
        or basis.size(0) != weight.size(0)
        or not 1 <= basis.size(1) <= basis.size(0)
        or basis.dtype != torch.float32
        or basis.device != weight.device
        or basis.layout != torch.strided
    ):
        raise ValueError("basis must be a compatible FP32 left-subspace matrix")
    identity = torch.eye(basis.size(1), dtype=basis.dtype, device=basis.device)
    if not torch.allclose(basis.T @ basis, identity, atol=1e-5, rtol=1e-5):
        raise ValueError("basis columns must be finite and orthonormal")


def adamw_options(settings: TrainingConfig) -> dict:
    return {
        "lr": settings.learning_rate,
        "weight_decay": settings.weight_decay,
        "betas": settings.betas,
        "eps": settings.epsilon,
        "foreach": False,
    }


class FixedSubspaceAdamW:
    """Own selected projected state and delegate all other parameters to AdamW.

    Uses dense FP32 CPU parameters. A missing gradient skips moments, step and
    decay for that parameter. A present zero gradient advances the Adam step.
    """

    _format_version = 1

    @staticmethod
    def _second_moment_shape(rank: int, columns: int) -> tuple[int, ...]:
        return rank, columns

    @staticmethod
    def _update_second(second: Tensor, projected: Tensor, beta: float) -> None:
        second.mul_(beta).addcmul_(projected, projected, value=1 - beta)

    @torch.no_grad()
    def __init__(
        self,
        model: nn.Module,
        bases: Mapping[str, Tensor],
        settings: TrainingConfig,
        *,
        tail_scale: float,
    ) -> None:
        if not bases:
            raise ValueError("at least one fixed basis is required")
        if not math.isfinite(tail_scale) or tail_scale < 0:
            raise ValueError("tail_scale must be finite and nonnegative")
        self._tail_scale = float(tail_scale)
        self._options = adamw_options(settings)
        parameters = {
            name: p for name, p in model.named_parameters() if p.requires_grad
        }
        aliases = dict(model.named_parameters(remove_duplicate=False))
        canonical_names = {id(p): name for name, p in parameters.items()}
        selected = {}
        for alias, basis in bases.items():
            if alias not in aliases or id(aliases[alias]) not in canonical_names:
                raise ValueError(f"selected parameter {alias!r} is not trainable")
            name = canonical_names[id(aliases[alias])]
            if name in selected:
                raise ValueError(f"duplicate selection for shared parameter {name}")
            selected[name] = basis

        self._selected = {}
        self._state = {}
        self._common = {}
        for name, weight in parameters.items():
            if weight.dtype != torch.float32 or weight.device.type != "cpu":
                raise ValueError(f"{name} must be an FP32 CPU parameter")
            if name not in selected:
                self._common[name] = weight
                continue
            basis = selected[name]
            with torch.autocast(device_type="cpu", enabled=False):
                _check_basis(weight, basis)
            self._selected[name] = weight
            shape = (basis.size(1), weight.size(1))
            self._state[name] = {
                "basis": basis.detach().clone(memory_format=torch.contiguous_format),
                "exp_avg": weight.new_zeros(shape),
                "exp_avg_sq": weight.new_zeros(self._second_moment_shape(*shape)),
                "step": torch.zeros((), dtype=torch.int64, device=weight.device),
            }
        self._adamw = (
            AdamW(self._common.values(), **self._options) if self._common else None
        )

    def zero_grad(self, *, set_to_none: bool = True) -> None:
        for _, weight in self._parameters():
            if set_to_none:
                weight.grad = None
            elif weight.grad is not None:
                weight.grad.detach_().zero_()

    def _parameters(self):
        yield from self._selected.items()
        yield from self._common.items()

    @torch.no_grad()
    def step(self) -> None:
        # Validate both paths before either one modifies weights or moments.
        for name, weight in self._parameters():
            gradient = weight.grad
            if gradient is None:
                continue
            if gradient.layout != torch.strided:
                raise ValueError(f"{name} requires a dense gradient")
            if not torch.isfinite(gradient).all():
                raise FloatingPointError(f"nonfinite gradient for {name}")

        lr = self._options["lr"]
        beta1, beta2 = self._options["betas"]
        eps = self._options["eps"]
        decay = 1 - lr * self._options["weight_decay"]
        with torch.autocast(device_type="cpu", enabled=False):
            for name, weight in self._selected.items():
                gradient = weight.grad
                if gradient is None:
                    continue
                direction = self._direction(
                    gradient, self._state[name], beta1, beta2, eps
                )
                weight.mul_(decay).add_(direction, alpha=-lr)
            if self._adamw is not None:
                self._adamw.step()

    def _direction(self, gradient, state, beta1, beta2, eps):
        basis, first, second = state["basis"], state["exp_avg"], state["exp_avg_sq"]
        projected = basis.T @ gradient
        first.lerp_(projected, 1 - beta1)
        self._update_second(second, projected, beta2)
        state["step"].add_(1)
        step = state["step"].item()
        denominator = second.sqrt().div_(math.sqrt(1 - beta2**step)).add_(eps)
        direction = basis @ (first.div(1 - beta1**step) / denominator)
        if self._tail_scale:
            tail = torch.addmm(gradient, basis, projected, alpha=-1)
            direction.add_(tail, alpha=self._tail_scale)
        return direction

    def state_dict(self) -> dict:
        """Return live optimizer tensors, following PyTorch state_dict semantics."""
        return {
            "format_version": self._format_version,
            "selected": {name: state.copy() for name, state in self._state.items()},
            "selected_names": tuple(self._selected),
            "common_names": tuple(self._common),
            "options": self._options.copy(),
            "tail_scale": self._tail_scale,
            "common": self._adamw.state_dict() if self._adamw is not None else None,
        }

    def load_state_dict(self, state: dict) -> None:
        """Restore only into the same partition, settings and fixed bases."""
        expected = self.state_dict()
        if set(state) != set(expected) or any(
            state[key] != expected[key]
            for key in expected.keys() - {"selected", "common"}
        ):
            raise ValueError(
                "projected optimizer format, settings or parameter names differ"
            )
        saved = state["selected"]
        if saved.keys() != self._state.keys():
            raise ValueError("selected optimizer state names differ")
        for name, tensors in self._state.items():
            if saved[name].keys() != tensors.keys():
                raise ValueError(f"unexpected optimizer state fields for {name}")
            for key, value in saved[name].items():
                _check_tensor(value, tensors[key], f"{name}.{key}")
            if not torch.equal(saved[name]["basis"], tensors["basis"]):
                raise ValueError(f"fixed basis differs for {name}")
            if saved[name]["step"].item() < 0 or (saved[name]["exp_avg_sq"] < 0).any():
                raise ValueError(f"invalid moment or step for {name}")
        if self._adamw is not None:
            restore_adamw(self._adamw, self._common, state["common"])
        elif state["common"] is not None:
            raise ValueError("unexpected common AdamW state")
        for name, tensors in self._state.items():
            for key in ("exp_avg", "exp_avg_sq", "step"):
                tensors[key].copy_(saved[name][key])

    def memory(self) -> dict:
        """Measure live state, including the storage owning each tensor."""
        return measure_state(
            self._state,
            adamw_tensors(self._adamw, self._common) if self._adamw is not None else {},
        )


class ColumnIsotropicProjectedAdamW(FixedSubspaceAdamW):
    """FP32 fixed-subspace AdamW with one mean squared coordinate per column."""

    _format_version = 2

    @staticmethod
    def _second_moment_shape(rank: int, columns: int) -> tuple[int, ...]:
        return (columns,)

    @staticmethod
    def _update_second(second: Tensor, projected: Tensor, beta: float) -> None:
        second.mul_(beta).add_(projected.square().mean(dim=0), alpha=1 - beta)


def _check_tensor(value: Tensor, expected: Tensor, label: str) -> None:
    if (
        not isinstance(value, Tensor)
        or value.shape != expected.shape
        or value.dtype != expected.dtype
        or value.device != expected.device
        or value.layout != torch.strided
        or not torch.isfinite(value).all()
    ):
        raise ValueError(f"invalid state tensor {label}")


def restore_adamw(optimizer: AdamW, parameters: Mapping[str, Tensor], saved: dict):
    """Validate one CPU AdamW group and its lazily initialized per-parameter state."""
    expected_groups = optimizer.state_dict()["param_groups"]
    if saved["param_groups"] != expected_groups:
        raise ValueError("AdamW group settings or parameter IDs differ")
    ids = expected_groups[0]["params"]
    states = saved["state"]
    if not states.keys() <= set(ids):
        raise ValueError("unexpected AdamW state parameter ID")
    for (name, parameter), index in zip(parameters.items(), ids, strict=True):
        if index not in states:
            continue
        state = states[index]
        if set(state) != {"exp_avg", "exp_avg_sq", "step"}:
            raise ValueError(f"unexpected AdamW state fields for {name}")
        for key in ("exp_avg", "exp_avg_sq"):
            _check_tensor(state[key], parameter, f"{name}.{key}")
        _check_tensor(state["step"], parameter.new_zeros(()), f"{name}.step")
        step = state["step"].item()
        if step < 1 or not step.is_integer() or (state["exp_avg_sq"] < 0).any():
            raise ValueError(f"invalid AdamW moment or step for {name}")
    optimizer.load_state_dict(deepcopy(saved))


def adamw_tensors(optimizer: AdamW, parameters: Mapping[str, Tensor]) -> dict:
    return {
        name: optimizer.state[weight]
        for name, weight in parameters.items()
        if weight in optimizer.state
    }


def measure_state(selected: Mapping, common: Mapping) -> dict:
    """Account for all persistent optimizer tensors by path and by purpose."""
    matrices = {}
    seen = set()
    for path, states in (("selected", selected), ("common", common)):
        for name, state in states.items():
            records = {}
            for key, tensor in state.items():
                storage = tensor.untyped_storage()
                if storage.data_ptr() in seen:
                    raise ValueError("unexpected shared optimizer tensor storage")
                seen.add(storage.data_ptr())
                records[key] = {
                    "shape": list(tensor.shape),
                    "dtype": str(tensor.dtype),
                    "bytes": tensor.numel() * tensor.element_size(),
                    "storage_bytes": storage.nbytes(),
                }
            matrices[name] = {"path": path, "tensors": records}

    basis = sum(
        m["tensors"].get("basis", {}).get("storage_bytes", 0) for m in matrices.values()
    )
    totals = {"selected": 0, "common": 0}
    for matrix in matrices.values():
        totals[matrix["path"]] += sum(
            t["storage_bytes"] for key, t in matrix["tensors"].items() if key != "basis"
        )
    return {
        "selected_state_bytes": totals["selected"],
        "common_state_bytes": totals["common"],
        "basis_bytes": basis,
        "total_state_bytes": sum(totals.values()) + basis,
        "parameters": matrices,
    }
