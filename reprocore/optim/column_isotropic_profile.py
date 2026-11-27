"""Small deterministic FP32 checks for the column-isotropic study."""

import torch
from torch import nn

from reprocore.training.config import TrainingConfig

from .fixed_subspace import ColumnIsotropicProjectedAdamW, FixedSubspaceAdamW
from .orientation_study import haar_rotation


class _RecordingOptimizer(ColumnIsotropicProjectedAdamW):
    def _direction(self, gradient, state, beta1, beta2, eps):
        self.direction = super()._direction(gradient, state, beta1, beta2, eps)
        return self.direction


def _fixture(basis, optimizer):
    model = nn.Module()
    model.weight = nn.Parameter(torch.full((basis.shape[0], 5), 0.25))
    model.common = nn.Parameter(torch.tensor([0.125, 0.5]))
    settings = TrainingConfig(
        device="cpu", learning_rate=0.003, weight_decay=0.01, epsilon=1e-8
    )
    return model, optimizer(model, {"weight": basis}, settings, tail_scale=1.0)


def _step(model, optimizer, gradient):
    model.weight.grad = gradient
    model.common.grad = torch.tensor([0.5, -0.25])
    optimizer.step()


def tensor_errors(baseline, oriented):
    difference = oriented.double() - baseline.double()
    norm = baseline.double().norm().item()
    l2 = difference.norm().item()
    return difference.abs().max().item(), l2, l2 / norm if norm else l2


def profile(protocol):
    tolerances = protocol["numerical_tolerances"]["synthetic"]
    generator_input = torch.arange(28, dtype=torch.float64).reshape(7, 4)
    basis4 = torch.linalg.qr((generator_input / 5).sin() + torch.eye(7, 4)).Q.float()
    permutation = torch.eye(4, dtype=torch.float64)[:, [2, 0, 3, 1]]
    rotations = {
        "rank4_identity": (basis4, torch.eye(4, dtype=torch.float64)),
        "rank4_signed_permutation": (
            basis4,
            permutation * torch.tensor([-1, 1, 1, -1]),
        ),
        "rank4_haar_a": (basis4, haar_rotation(240, "weight", 4)),
        "rank4_haar_b": (basis4, haar_rotation(241, "weight", 4)),
        "rank1_reflection": (basis4[:, :1], -torch.eye(1, dtype=torch.float64)),
    }
    rows = []
    for label, (u, q) in rotations.items():
        v = (u.double() @ q).float()
        canonical, a = _fixture(u, _RecordingOptimizer)
        rotated, b = _fixture(v, _RecordingOptimizer)
        sa, sb = (o.state_dict()["selected"]["weight"] for o in (a, b))
        for t in range(1, protocol["synthetic"]["steps"] + 1):
            x = torch.arange(35, dtype=torch.float32).reshape(7, 5)
            g = (0.17 * x + t * 0.25).cos() + (x * (0.025 * t)).sin()
            g[:, -1] = 0
            _step(canonical, a, g)
            _step(rotated, b, g)
            h, k = u.T @ g, v.T @ g
            direction_max, _, direction_rel = tensor_errors(a.direction, b.direction)
            errors = {
                "direction_max_abs": direction_max,
                "direction_relative_l2": direction_rel,
                "first_moment_max_abs": tensor_errors(
                    q.T @ sa["exp_avg"].double(), sb["exp_avg"]
                )[0],
                "second_moment_max_abs": tensor_errors(
                    sa["exp_avg_sq"], sb["exp_avg_sq"]
                )[0],
                "weight_max_abs": tensor_errors(
                    canonical.weight.detach(), rotated.weight.detach()
                )[0],
                "column_norm_max_abs": tensor_errors(h.norm(dim=0), k.norm(dim=0))[0],
                "residual_max_abs": tensor_errors(g - u @ h, g - v @ k)[0],
                "projector_max_abs": tensor_errors(
                    u.double() @ u.double().T, v.double() @ v.double().T
                )[0],
            }
            rows.append(
                {
                    "fixture": label,
                    "step": t,
                    **errors,
                    "failed_checks": [
                        key
                        for key, bound in tolerances.items()
                        if not errors[key] <= bound
                    ],
                }
            )

    u, q = rotations["rank4_haar_a"]
    a_model, a_old = _fixture(u, FixedSubspaceAdamW)
    b_model, b_old = _fixture((u.double() @ q).float(), FixedSubspaceAdamW)
    new_model, new = _fixture(u, ColumnIsotropicProjectedAdamW)
    for model, optimizer in ((a_model, a_old), (b_model, b_old), (new_model, new)):
        _step(model, optimizer, g)
    old_bytes, new_bytes = (o.memory()["total_state_bytes"] for o in (a_old, new))
    expected_savings = 4 * (u.shape[1] - 1) * g.shape[1]
    old_weight_error = tensor_errors(a_model.weight.detach(), b_model.weight.detach())[
        0
    ]
    controls = {
        "old_coordinatewise_weight_max_abs": old_weight_error,
        "old_coordinatewise_control_passed": old_weight_error
        > tolerances["weight_max_abs"],
        "old_state_bytes": old_bytes,
        "new_state_bytes": new_bytes,
        "expected_savings_bytes": expected_savings,
        "memory_passed": old_bytes - new_bytes == expected_savings,
    }
    return {
        "rows": rows,
        "controls": controls,
        "passed": not any(row["failed_checks"] for row in rows)
        and controls["old_coordinatewise_control_passed"]
        and controls["memory_passed"],
    }
