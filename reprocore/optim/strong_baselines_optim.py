"""Task 018 first-order controls and gradient-independent random bases."""

import math
from hashlib import sha256

import torch
from torch.optim import AdamW

from .checkpoint import tensor_sha256
from .fixed_subspace import _check_basis, adamw_options, adamw_tensors, measure_state


def random_basis(rows, rank, *, basis_seed, initialization_seed, parameter):
    if not 1 <= rank <= rows:
        raise ValueError("random basis rank exceeds matrix row dimension")
    key = f"task018/random/v1|{basis_seed}|{initialization_seed}|{parameter}"
    seed = int.from_bytes(sha256(key.encode()).digest()[:8], "big")
    generator = torch.Generator(device="cpu").manual_seed(seed)
    gaussian = torch.randn(rows, rank, generator=generator, dtype=torch.float64)
    q, r = torch.linalg.qr(gaussian, mode="reduced")
    signs = torch.where(r.diag() < 0, -1, 1)
    return (q * signs).to(torch.float32).contiguous()


def basis_record(basis):
    gram_error = (basis.T @ basis - torch.eye(basis.size(1))).abs().max().item()
    if not math.isfinite(gram_error) or gram_error > 1e-5:
        raise ValueError("basis failed FP32 orthogonality check")
    return {
        "sha256": tensor_sha256(basis),
        "shape": list(basis.shape),
        "dtype": str(basis.dtype),
        "max_abs_gram_error": gram_error,
    }


class _SelectedFirstOrder:
    """Share the ordinary AdamW path; selected parameters own no moments."""

    def __init__(self, model, selected_names, settings):
        parameters = {
            name: p for name, p in model.named_parameters() if p.requires_grad
        }
        names = tuple(selected_names)
        if (
            not names
            or len(set(names)) != len(names)
            or not set(names) <= parameters.keys()
        ):
            raise ValueError("missing or duplicate selected parameter")
        if any(
            p.dtype != torch.float32 or p.device.type != "cpu"
            for p in parameters.values()
        ):
            raise ValueError("expected FP32 CPU parameters")
        self._selected = {name: parameters[name] for name in names}
        if any(p.ndim != 2 for p in self._selected.values()):
            raise ValueError("selected parameters must be matrices")
        self._common = {
            name: p for name, p in parameters.items() if name not in self._selected
        }
        self._options = adamw_options(settings)
        self._adamw = (
            AdamW(self._common.values(), **self._options) if self._common else None
        )
        self._bases = {}

    def zero_grad(self, *, set_to_none=True):
        if self._adamw is not None:
            self._adamw.zero_grad(set_to_none=set_to_none)
        for weight in self._selected.values():
            if set_to_none:
                weight.grad = None
            elif weight.grad is not None:
                weight.grad.detach_().zero_()

    @torch.no_grad()
    def step(self):
        for name, weight in (*self._selected.items(), *self._common.items()):
            gradient = weight.grad
            if gradient is not None and (
                gradient.layout != torch.strided or not torch.isfinite(gradient).all()
            ):
                raise FloatingPointError(f"invalid or nonfinite gradient for {name}")
        decay = 1 - self._options["lr"] * self._options["weight_decay"]
        for name, weight in self._selected.items():
            if weight.grad is not None:
                weight.mul_(decay).add_(
                    self._direction(name, weight.grad), alpha=-self._selected_lr
                )
        if self._adamw is not None:
            self._adamw.step()

    def state_dict(self):
        return {
            "format": self._format,
            "selected_names": tuple(self._selected),
            "common_names": tuple(self._common),
            "options": self._options.copy(),
            "selected_lr": self._selected_lr,
            "tail_scale": self._tail_scale,
            "bases": self._bases.copy(),
            "common": self._adamw.state_dict() if self._adamw is not None else None,
        }

    def restore(self, state, completed_step):
        from .checkpoint import same_state
        from .fixed_subspace import restore_adamw

        expected = self.state_dict()
        if (
            not isinstance(state, dict)
            or expected.keys() != state.keys()
            or not same_state(
                {key: state[key] for key in state if key != "common"},
                {key: expected[key] for key in expected if key != "common"},
            )
        ):
            raise ValueError(
                "Task 018 optimizer format, parameters, settings or frozen bases differ"
            )
        if self._adamw is None:
            if state["common"] is not None:
                raise ValueError("unexpected common AdamW state")
        else:
            common = state["common"]
            if any(
                tensors["step"].item() > completed_step
                for tensors in common["state"].values()
            ):
                raise ValueError("optimizer step exceeds completed continuation step")
            restore_adamw(self._adamw, self._common, common)

    def memory(self):
        return measure_state(
            {name: {"basis": basis} for name, basis in self._bases.items()},
            adamw_tensors(self._adamw, self._common) if self._adamw is not None else {},
        )


class ResidualTailOnly(_SelectedFirstOrder):
    """Update selected matrices only along the fixed basis's orthogonal complement."""

    _format = "reprocore.task018.residual_tail_only.v1"

    def __init__(self, model, bases, settings, *, tail_scale):
        super().__init__(model, bases, settings)
        if not math.isfinite(tail_scale) or tail_scale < 0:
            raise ValueError("tail_scale must be finite and nonnegative")
        self._selected_lr = settings.learning_rate
        self._tail_scale = tail_scale
        for name, basis in bases.items():
            _check_basis(self._selected[name], basis)
            self._bases[name] = basis.detach().clone(
                memory_format=torch.contiguous_format
            )

    def _direction(self, name, gradient):
        basis = self._bases[name]
        projected = basis.T @ gradient
        return torch.addmm(gradient, basis, projected, alpha=-1).mul_(self._tail_scale)


class FullGradientFirstOrder(_SelectedFirstOrder):
    """Use the clipped full gradient on selected matrices and AdamW elsewhere."""

    _format = "reprocore.task018.full_gradient_first_order.v1"
    _tail_scale = None

    def __init__(self, model, selected_names, settings, *, selected_lr):
        super().__init__(model, selected_names, settings)
        if not math.isfinite(selected_lr) or selected_lr <= 0:
            raise ValueError("selected_lr must be finite and positive")
        self._selected_lr = selected_lr

    def _direction(self, name, gradient):
        return gradient
