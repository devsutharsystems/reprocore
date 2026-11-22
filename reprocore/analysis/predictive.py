"""Select fixed output-coordinate subspaces and measure gradient energy capture."""

from dataclasses import asdict, dataclass

import torch
from torch import Tensor

from .principal_angles import principal_pairs
from .subspace import GradientSubspace, decompose_gradient_ranks


@dataclass(frozen=True)
class BasisSelection:
    basis: Tensor | None
    status: str
    numerical_rank: int | None = None


def gradient_status(gradient: Tensor | None) -> str:
    if gradient is None:
        return "unavailable"
    if (
        gradient.ndim != 2
        or min(gradient.shape) == 0
        or gradient.dtype != torch.float32
    ):
        raise ValueError("gradient must be a nonempty FP32 matrix")
    if not torch.isfinite(gradient).all():
        return "nonfinite_gradient"
    return "ok" if torch.count_nonzero(gradient) else "zero_gradient"


def _normalized_gradient(gradient: Tensor) -> tuple[Tensor, Tensor, float]:
    scale = gradient.abs().max()
    normalized = gradient / scale
    norm = torch.linalg.vector_norm(normalized)
    return normalized, norm.square(), norm.item() * scale.item()


def _capture(basis: Tensor, normalized: Tensor, energy: Tensor) -> Tensor:
    return (
        (basis.transpose(-2, -1) @ normalized).square().sum(dim=(-2, -1)) / energy
    ).clamp(0, 1)


@torch.no_grad()
def predictive_score(basis: Tensor, gradient: Tensor) -> float | None:
    """Return the projected energy fraction, or None for a zero gradient."""
    status = gradient_status(gradient)
    if status == "nonfinite_gradient":
        raise FloatingPointError("nonfinite evaluation gradient")
    if (
        basis.ndim != 2
        or basis.size(0) != gradient.size(0)
        or not 1 <= basis.size(1) <= basis.size(0)
        or basis.dtype != torch.float32
        or basis.device != gradient.device
    ):
        raise ValueError("basis must be FP32 and match the gradient output coordinates")
    if not torch.isfinite(basis).all():
        raise FloatingPointError("nonfinite prediction basis")
    with torch.autocast(device_type=basis.device.type, enabled=False):
        identity = torch.eye(basis.size(1), dtype=basis.dtype, device=basis.device)
        if not torch.allclose(basis.T @ basis, identity, atol=1e-5, rtol=1e-5):
            raise ValueError("prediction basis must have orthonormal columns")
        if status == "zero_gradient":
            return None
        normalized, energy, _ = _normalized_gradient(gradient)
        return _capture(basis, normalized, energy).item()


def _energy_basis(
    subspace: GradientSubspace | None, status: str, k: int
) -> BasisSelection:
    if subspace is None:
        return BasisSelection(None, status)
    rank = subspace.numerical_rank
    if subspace.effective_rank < k:
        return BasisSelection(None, "insufficient_energy_rank", rank)
    if subspace.near_tied_cutoff:
        return BasisSelection(None, "energy_cutoff_tie", rank)
    return BasisSelection(subspace.basis, "ok", rank)


def _aligned_basis(
    a: Tensor, b: Tensor, cosines: tuple[float, ...], k: int
) -> BasisSelection:
    tolerance = a.size(0) * torch.finfo(torch.float32).eps
    resolved = sum(value > tolerance for value in cosines)
    if len(cosines) < k:
        return BasisSelection(None, "insufficient_candidate_rank", resolved)
    if resolved < k:
        return BasisSelection(None, "unresolved_principal_alignment", resolved)
    if k < len(cosines) and cosines[k - 1] - cosines[k] <= tolerance:
        return BasisSelection(None, "principal_cutoff_tie", resolved)
    # Paired directions share their SVD sign. The midpoint span is unchanged
    # by that joint sign or by a joint rotation of a fully selected tie block.
    try:
        basis = torch.linalg.qr(a[:, :k] + b[:, :k], mode="reduced").Q
    except RuntimeError:
        return BasisSelection(None, "midpoint_qr_failed", resolved)
    if not torch.isfinite(basis).all():
        return BasisSelection(None, "nonfinite_midpoint_basis", resolved)
    return BasisSelection(basis, "ok", resolved)


@torch.no_grad()
def aligned_midpoints(basis_a: Tensor, basis_b: Tensor, k: int) -> BasisSelection:
    """Select the top-k resolved principal midpoints of two candidate subspaces."""
    if type(k) is not int or k < 1:
        raise ValueError("evaluation rank must be a positive integer")
    with torch.autocast(device_type=basis_a.device.type, enabled=False):
        a, b, alignment = principal_pairs(basis_a, basis_b)
        return _aligned_basis(a, b, alignment.cosines, k)


def _decompose(
    gradient: Tensor | None, ranks: tuple[int, ...]
) -> tuple[dict[int, GradientSubspace], str]:
    status = gradient_status(gradient)
    if status in ("unavailable", "nonfinite_gradient"):
        return {}, status
    try:
        return decompose_gradient_ranks(gradient, ranks), status
    except FloatingPointError:
        return {}, "gradient_svd_failed"


def _subspace_record(subspace: GradientSubspace | None, status: str) -> dict:
    return {
        "status": status,
        "numerical_rank": subspace.numerical_rank if subspace is not None else None,
        "effective_rank": subspace.effective_rank if subspace is not None else None,
        "near_tied_cutoff": subspace.near_tied_cutoff if subspace is not None else None,
    }


@torch.no_grad()
def select_bases(
    gradient_a: Tensor | None,
    gradient_b: Tensor | None,
    ranks: tuple[int, ...],
    candidate_rank: int,
    *,
    include_a_only: bool,
) -> tuple[dict[int, dict[str, BasisSelection]], dict]:
    """Fit all data-dependent methods using only the two selection gradients."""
    if not ranks or any(
        type(k) is not int or not 1 <= k < candidate_rank for k in ranks
    ):
        raise ValueError("each evaluation rank must be smaller than the candidate rank")
    if (
        gradient_a is not None
        and gradient_b is not None
        and (
            gradient_a.shape != gradient_b.shape
            or gradient_a.device != gradient_b.device
        )
    ):
        raise ValueError("selection gradients must share shape and device")

    a, status_a = _decompose(
        gradient_a, (candidate_rank, *ranks) if include_a_only else (candidate_rank,)
    )
    b, status_b = _decompose(gradient_b, (candidate_rank,))
    average = None
    both_finite = all(
        status not in ("unavailable", "nonfinite_gradient")
        for status in (status_a, status_b)
    )
    if both_finite:
        average = gradient_a * 0.5 + gradient_b * 0.5
    avg, status_avg = _decompose(average, ranks)
    if both_finite:
        pooled, status_pooled = _decompose(
            torch.cat((gradient_a, gradient_b), dim=1), ranks
        )
    else:
        pooled = {}
        status_pooled = (
            "nonfinite_gradient"
            if "nonfinite_gradient" in (status_a, status_b)
            else "unavailable"
        )
    candidate_a, candidate_b = a.get(candidate_rank), b.get(candidate_rank)
    alignment = directions_a = directions_b = None
    alignment_status = "selection_gradient_unavailable"
    if candidate_a is not None and candidate_b is not None:
        if min(candidate_a.effective_rank, candidate_b.effective_rank) == 0:
            alignment_status = "insufficient_candidate_rank"
        else:
            try:
                directions_a, directions_b, alignment = principal_pairs(
                    candidate_a.basis, candidate_b.basis
                )
                alignment_status = "ok"
            except FloatingPointError:
                alignment_status = "principal_angle_svd_failed"
    tied_candidate = any(
        s is not None and s.near_tied_cutoff for s in (candidate_a, candidate_b)
    )
    selections = {}
    for k in ranks:
        if tied_candidate and alignment is not None:
            reproducibility = BasisSelection(None, "candidate_cutoff_tie")
        elif alignment is not None:
            with torch.autocast(device_type=directions_a.device.type, enabled=False):
                reproducibility = _aligned_basis(
                    directions_a, directions_b, alignment.cosines, k
                )
        else:
            reproducibility = BasisSelection(None, alignment_status)

        selections[k] = {
            "reproducibility": reproducibility,
            "energy_average": _energy_basis(avg.get(k), status_avg, k),
            "energy_pooled": _energy_basis(pooled.get(k), status_pooled, k),
        }
        if include_a_only:
            selections[k]["energy_a"] = _energy_basis(a.get(k), status_a, k)
    return selections, {
        "a": _subspace_record(candidate_a, status_a),
        "b": _subspace_record(candidate_b, status_b),
        "average": {
            "status": status_avg,
            "numerical_rank": avg[ranks[0]].numerical_rank if avg else None,
        },
        "alignment_status": alignment_status,
        "alignment": asdict(alignment) if alignment is not None else None,
    }


@torch.no_grad()
def evaluate_bases(
    gradients: dict[str, Tensor | None],
    selections: dict[int, dict[str, BasisSelection]],
) -> tuple[dict[int, dict], dict]:
    """Score already selected bases on the three inputs, including held-out C."""
    diagnostics, normalized = {}, {}
    for role, gradient in gradients.items():
        status = gradient_status(gradient)
        norm = 0.0 if status == "zero_gradient" else None
        if status == "ok":
            matrix, energy, norm = _normalized_gradient(gradient)
            normalized[role] = (matrix, energy)
        diagnostics[role] = {"status": status, "frobenius_norm": norm}

    c, status_c = _decompose(gradients["c"], (1,))
    diagnostics["c"]["numerical_rank"] = c[1].numerical_rank if c else None
    diagnostics["c"]["numerical_rank_status"] = status_c
    rows = {}
    for rank, methods in selections.items():
        rows[rank] = {}
        for name, selection in methods.items():
            basis = selection.basis
            by_role = dict.fromkeys(gradients)
            draws_c = None
            if basis is not None:
                for role, (matrix, energy) in normalized.items():
                    with torch.autocast(device_type=basis.device.type, enabled=False):
                        scores = _capture(basis, matrix, energy)
                    by_role[role] = scores.mean().item()
                    if role == "c" and basis.ndim == 3:
                        draws_c = scores.tolist()
            rows[rank][name] = {
                "selection_status": selection.status,
                "selected_rank": basis.size(-1) if basis is not None else 0,
                "selection_numerical_rank": selection.numerical_rank,
                "energy": by_role,
            }
            if name == "random":
                rows[rank][name]["held_out_draw_scores"] = draws_c
    return rows, diagnostics
