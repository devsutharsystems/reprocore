"""Reduced SVD of gradient matrices in their output coordinates."""

from collections.abc import Sequence
from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass(frozen=True)
class GradientSubspace:
    """An orthonormal basis and diagnostics from a single gradient matrix."""

    basis: Tensor
    singular_values: tuple[float, ...]
    captured_energy: float | None
    numerical_rank: int
    near_tied_cutoff: bool

    @property
    def effective_rank(self) -> int:
        return self.basis.size(1)


def decompose_gradient(gradient: Tensor, rank: int) -> GradientSubspace:
    """Return up to `rank` leading left singular vectors of an FP32 matrix."""
    return decompose_gradient_ranks(gradient, (rank,))[rank]


def decompose_gradient_ranks(
    gradient: Tensor, ranks: Sequence[int]
) -> dict[int, GradientSubspace]:
    """Compute candidate-rank subspaces from one reduced FP32 SVD.

    Linear weights are laid out as [out_features, in_features]. The left
    subspace captures output directions of the gradient viewed as a linear
    map, and its ambient dimension is the number of rows. The numerical
    rank uses max(shape) * eps(FP32) * sigma_max as the zero tolerance.
    """
    if gradient.ndim != 2 or min(gradient.shape) == 0:
        raise ValueError("gradient must be a nonempty matrix")
    if not ranks or any(
        type(rank) is not int or not 1 <= rank <= min(gradient.shape) for rank in ranks
    ):
        raise ValueError(f"ranks must be integers in [1, {min(gradient.shape)}]")
    if gradient.dtype != torch.float32:
        raise ValueError("gradient matrix must use FP32")
    matrix = gradient.detach()
    if not torch.isfinite(matrix).all():
        raise FloatingPointError("nonfinite gradient matrix")
    scale = matrix.abs().max()
    scale_value = scale.item()
    if scale_value == 0:
        zero = GradientSubspace(
            matrix.new_empty((matrix.size(0), 0)),
            (0.0,) * min(matrix.shape),
            None,
            0,
            False,
        )
        return dict.fromkeys(ranks, zero)

    # Scaling keeps the decomposition and energy ratio in range in FP32.
    with torch.autocast(device_type=matrix.device.type, enabled=False):
        try:
            left, singular_values, _ = torch.linalg.svd(
                matrix / scale, full_matrices=False
            )
        except RuntimeError as exc:
            raise FloatingPointError(
                f"gradient SVD failed for shape {tuple(matrix.shape)}"
            ) from exc
    if not torch.isfinite(left).all() or not torch.isfinite(singular_values).all():
        raise FloatingPointError("gradient SVD produced nonfinite factors")
    tolerance = max(matrix.shape) * torch.finfo(matrix.dtype).eps * singular_values[0]
    numerical_rank = int((singular_values > tolerance).sum().item())
    energy = singular_values.square()
    total_energy = energy.sum()
    spectrum = tuple(value * scale_value for value in singular_values.tolist())
    subspaces = {}
    for rank in ranks:
        effective_rank = min(rank, numerical_rank)
        near_tied_cutoff = effective_rank < numerical_rank and bool(
            singular_values[effective_rank - 1] - singular_values[effective_rank]
            <= tolerance
        )
        subspaces[rank] = GradientSubspace(
            left[:, :effective_rank].contiguous(),
            spectrum,
            (energy[:effective_rank].sum() / total_energy).item(),
            numerical_rank,
            near_tied_cutoff,
        )
    return subspaces
