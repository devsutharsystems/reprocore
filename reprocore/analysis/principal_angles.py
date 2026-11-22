"""Compare subspaces using the singular values of the cross-basis Gram matrix."""

import math
from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass(frozen=True)
class PrincipalAngles:
    """Principal angles (radians) in ascending order and projection metrics."""

    cosines: tuple[float, ...]
    angles_radians: tuple[float, ...]
    squared_overlap: float
    normalized_overlap: float
    chordal_distance: float


@torch.no_grad()
def compare_subspaces(basis_a: Tensor, basis_b: Tensor) -> PrincipalAngles:
    """Compare nonempty orthonormal FP32 bases with the same ambient dimension.

    The squared overlap is the sum of the squared principal-angle cosines.
    Divide by min(r_A, r_B) so that containment scores 1 for unequal ranks.
    Chordal distance is ||P_A - P_B||_F / sqrt(2), which also accounts for
    unmatched dimensions when the ranks differ.
    """
    with torch.autocast(device_type=basis_a.device.type, enabled=False):
        cross = _cross_gram(basis_a, basis_b)
        try:
            cosines = torch.linalg.svdvals(cross)
        except RuntimeError as exc:
            raise FloatingPointError("principal-angle SVD failed") from exc
    return _summarize(cosines, *cross.shape)


@torch.no_grad()
def principal_pairs(
    basis_a: Tensor, basis_b: Tensor
) -> tuple[Tensor, Tensor, PrincipalAngles]:
    """Return paired principal directions in the shared ambient coordinates."""
    with torch.autocast(device_type=basis_a.device.type, enabled=False):
        cross = _cross_gram(basis_a, basis_b)
        try:
            left, cosines, right_t = torch.linalg.svd(cross, full_matrices=False)
        except RuntimeError as exc:
            raise FloatingPointError("principal-angle SVD failed") from exc
        return (
            basis_a @ left,
            basis_b @ right_t.T,
            _summarize(cosines, *cross.shape),
        )


def _cross_gram(basis_a: Tensor, basis_b: Tensor) -> Tensor:
    for label, basis in (("A", basis_a), ("B", basis_b)):
        if basis.ndim != 2 or not 1 <= basis.size(1) <= basis.size(0):
            raise ValueError(f"basis {label} must have shape [ambient, positive rank]")
        if basis.dtype != torch.float32:
            raise ValueError(f"basis {label} must use FP32")
        if not torch.isfinite(basis).all():
            raise FloatingPointError(f"basis {label} contains nonfinite values")
    if basis_a.size(0) != basis_b.size(0) or basis_a.device != basis_b.device:
        raise ValueError("bases must share the ambient dimension and device")

    for label, basis in (("A", basis_a), ("B", basis_b)):
        identity = torch.eye(basis.size(1), dtype=basis.dtype, device=basis.device)
        if not torch.allclose(basis.T @ basis, identity, atol=1e-5, rtol=1e-5):
            raise ValueError(f"basis {label} must have orthonormal columns")
    return basis_a.T @ basis_b


def _summarize(cosines: Tensor, rank_a: int, rank_b: int) -> PrincipalAngles:
    if not torch.isfinite(cosines).all():
        raise FloatingPointError("principal-angle SVD produced nonfinite values")
    cosines = cosines.clamp(0, 1)
    overlap = cosines.square().sum().item()
    return PrincipalAngles(
        tuple(cosines.tolist()),
        tuple(cosines.acos().tolist()),
        overlap,
        overlap / cosines.numel(),
        math.sqrt(max(0.0, (rank_a + rank_b) / 2 - overlap)),
    )
