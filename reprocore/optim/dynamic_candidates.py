"""Training-only basis fitting, scoring and exact-budget choice adapters."""

from collections.abc import Mapping
from dataclasses import asdict, dataclass
from hashlib import sha256
from time import perf_counter

import torch
from torch import Tensor

from reprocore.analysis.gradients import Batch, extract_gradients
from reprocore.analysis.predictive import _energy_basis, select_bases
from reprocore.analysis.subspace import decompose_gradient_ranks
from reprocore.training.checkpoint import capture_rng, restore_rng

from .checkpoint import CPU
from .dynamic_allocation import (
    MatrixChoices,
    MatrixSpec,
    RankChoice,
    account_state,
    allocate_ranks,
    own_basis,
    quantize_utility,
    sample_exact_allocation,
    validate_basis,
)

STREAM_SCHEME = "task022/v1"
CALIBRATION_SCHEME = "reprocore.training_triplet.fp64_capture.v1"
_SELECTOR_ERRORS = {
    "gradient_svd_failed",
    "principal_angle_svd_failed",
    "midpoint_qr_failed",
    "nonfinite_midpoint_basis",
}


@dataclass(frozen=True)
class CandidateProposal:
    ranks: dict[str, int]
    bases: dict[str, Tensor]
    diagnostics: dict


def extract_training_triplet(model, batches: tuple[Batch, Batch, Batch]):
    """Run three separate eval-mode autograd.grad calls on frozen train data."""
    if len(batches) != 3:
        raise ValueError("calibration requires exactly three training batches")
    modes = [(module, module.training) for module in model.modules()]
    rng = capture_rng(CPU)
    try:
        return tuple(extract_gradients(model, batch) for batch in batches)
    finally:
        for module, mode in modes:
            module.training = mode
        restore_rng(rng, CPU)


def _gradients(spec, triplet):
    gradients = tuple(bundle.get(spec.name) for bundle in triplet)
    for gradient in gradients:
        if (
            not isinstance(gradient, Tensor)
            or gradient.device.type != "cpu"
            or gradient.layout != torch.strided
            or gradient.dtype != torch.float32
            or gradient.shape != (spec.rows, spec.columns)
        ):
            raise ValueError(
                f"missing or malformed calibration gradient for {spec.name}"
            )
        if not torch.isfinite(gradient).all():
            raise FloatingPointError(f"nonfinite calibration gradient for {spec.name}")
    return tuple(g.detach() for g in gradients)


def _scoring_gradient(gradient):
    # Convert the detached FP32 values before normalization and scoring.
    matrix = gradient.double()
    scale = matrix.abs().max().item()
    if scale:
        matrix.div_(scale)
    return matrix, matrix.square().sum().item()


def _capture(basis, normalized, energy):
    ratio = (
        (basis.double().T @ normalized).square().sum().item() / energy
        if energy
        else 0.0
    )
    utility = quantize_utility(ratio)
    return {"capture": min(1.0, max(0.0, ratio)), "utility": utility}


def _fit(a, b, ranks, candidate_rank, method):
    if candidate_rank > min(a.shape) or max(ranks) >= candidate_rank:
        raise ValueError(
            "candidate SVD rank must exceed offered ranks and fit both dimensions"
        )
    if method == "pooled":
        pooled = decompose_gradient_ranks(torch.cat((a, b), dim=1), ranks)
        return {rank: _energy_basis(pooled[rank], "ok", rank) for rank in ranks}, {}
    selections, info = select_bases(a, b, ranks, candidate_rank, include_a_only=False)
    statuses = {info["a"]["status"], info["b"]["status"], info["alignment_status"]}
    if statuses & _SELECTOR_ERRORS:
        raise FloatingPointError(
            f"required basis fit failed: {sorted(statuses & _SELECTOR_ERRORS)}"
        )
    return {
        rank: methods["reproducibility"] for rank, methods in selections.items()
    }, info


def _seed(key):
    return int.from_bytes(sha256(key.encode("utf-8")).digest()[:8], "big")


def _random_basis(rows, rank, key):
    generator = torch.Generator(device=CPU).manual_seed(_seed(key))
    gaussian = torch.randn(
        rows, rank, generator=generator, dtype=torch.float64, device=CPU
    )
    q, r = torch.linalg.qr(gaussian, mode="reduced")
    return (q * torch.where(r.diag() < 0, -1, 1)).float().contiguous()


@torch.no_grad()
@torch.autocast(device_type="cpu", enabled=False)
def choose_training_bases(
    matrices: tuple[MatrixSpec, ...],
    gradients: tuple[Mapping[str, Tensor], Mapping[str, Tensor], Mapping[str, Tensor]],
    current_ranks: Mapping[str, int],
    *,
    current_bases: Mapping[str, Tensor] | None,
    common_elements: Mapping[str, int],
    budget_bytes: int,
    completed_step: int,
    method: str = "reproducibility",
    candidate_rank: int = 8,
    draw_seed: int | None = None,
    initialization_seed: int | None = None,
    timings: dict | None = None,
) -> CandidateProposal:
    """Fit and score provided A/B/C bundles with zero-C and degeneracy fallbacks.

    With current_bases=None, fit the specified initial ranks and require a valid
    reproducibility basis. A refit offers only the live rank. The random arm
    samples the full exact-feasible space independently of gradient values.
    """
    if method not in {"reproducibility", "pooled", "refit", "random"}:
        raise ValueError("unknown training-only selector")
    if type(candidate_rank) is not int or candidate_rank < 2:
        raise ValueError("candidate SVD rank must be an integer >= 2")
    if type(completed_step) is not int or completed_step < 0:
        raise ValueError("invalid candidate event step")
    initial = current_bases is None
    if initial != (completed_step == 0) or (initial and method != "reproducibility"):
        raise ValueError("step zero requires shared reproducibility initialization")
    matrices = tuple(sorted(matrices, key=lambda spec: spec.name))
    if not matrices or len(gradients) != 3:
        raise ValueError(
            "candidate production requires a matrix layout and A/B/C gradients"
        )
    ledger = account_state(matrices, current_ranks, common_elements=common_elements)
    if ledger.reserved_bytes != budget_bytes:
        raise ValueError("current allocation does not fill the exact reserved budget")
    if not initial and current_bases.keys() != current_ranks.keys():
        raise ValueError("current bases must cover the canonical selected names")

    local_times = dict.fromkeys(("fit", "score", "allocate"), 0.0)
    groups, candidates, records = [], {}, {}
    for spec in matrices:
        a, b, c = _gradients(spec, gradients)
        started = perf_counter()
        live_rank = current_ranks[spec.name]
        if not initial:
            validate_basis(current_bases[spec.name], rows=spec.rows, rank=live_rank)
        c_normalized, energy = _scoring_gradient(c)
        info = records[spec.name] = {
            "norms": {
                role: torch.linalg.vector_norm(g.double()).item()
                for role, g in zip("abc", (a, b, c), strict=True)
            },
            "options": {},
        }
        local_times["score"] += perf_counter() - started
        ranks = (
            (live_rank,)
            if initial or method == "refit"
            else tuple(range(spec.min_rank, spec.max_rank + 1))
        )
        bases = candidates[spec.name] = {}
        options = []
        if method == "random":
            options = [RankChoice(rank, 0) for rank in ranks]
        elif not initial and not energy:
            bases[live_rank] = own_basis(current_bases[spec.name])
            options = [RankChoice(live_rank, 0)]
            info["options"][str(live_rank)] = {
                "status": "zero_c_live_basis",
                **_capture(bases[live_rank], c_normalized, energy),
            }
        else:
            started = perf_counter()
            selections, fit_info = _fit(a, b, ranks, candidate_rank, method)
            local_times["fit"] += perf_counter() - started
            started = perf_counter()
            info["fit"] = fit_info
            for rank, selection in selections.items():
                basis, status = selection.basis, selection.status
                if status in _SELECTOR_ERRORS:
                    raise FloatingPointError(
                        f"required basis fit failed for {spec.name}: {status}"
                    )
                if basis is not None:
                    try:
                        basis = own_basis(basis, rows=spec.rows, rank=rank)
                    except ValueError:
                        basis, status = None, "basis_validation_failed"
                if basis is None and rank == live_rank:
                    if initial:
                        raise ValueError(
                            f"invalid initial basis for {spec.name}: {status}"
                        )
                    basis = own_basis(current_bases[spec.name])
                    status = f"live_basis_fallback:{status}"
                row = info["options"][str(rank)] = {"status": status}
                if basis is not None:
                    row.update(_capture(basis, c_normalized, energy))
                    bases[rank] = basis
                    options.append(RankChoice(rank, row["utility"]))
            local_times["score"] += perf_counter() - started
        groups.append(MatrixChoices(spec, live_rank, tuple(options)))

    kwargs = {
        "budget_bytes": budget_bytes,
        "common_reserved_bytes": ledger.common_reserved_bytes,
    }
    started = perf_counter()
    if method == "random":
        if type(draw_seed) is not int or type(initialization_seed) is not int:
            raise ValueError(
                "random control requires explicit draw and initialization seeds"
            )
        suffix = f"{draw_seed}|{initialization_seed}|{completed_step}"
        key = f"{STREAM_SCHEME}|random_rank|{suffix}"
        allocation = sample_exact_allocation(groups, seed=_seed(key), **kwargs)
    else:
        allocation = allocate_ranks(groups, **kwargs)
    local_times["allocate"] = perf_counter() - started
    output = {}
    for spec in matrices:
        name, rank = spec.name, allocation.ranks[spec.name]
        if method == "random":
            started = perf_counter()
            basis_key = f"{STREAM_SCHEME}|random_basis|{suffix}|{name}"
            basis = _random_basis(spec.rows, rank, basis_key)
            validate_basis(basis, rows=spec.rows, rank=rank, require_owned=True)
            local_times["fit"] += perf_counter() - started
            started = perf_counter()
            normalized, energy = _scoring_gradient(gradients[2][name].detach())
            records[name]["options"][str(rank)] = {
                "status": "random",
                "key": basis_key,
                **_capture(basis, normalized, energy),
            }
            local_times["score"] += perf_counter() - started
            output[name] = basis
        else:
            output[name] = candidates[name][rank]
    details = {
        "method": method,
        "allocation": asdict(allocation),
        "matrices": records,
        "owned_candidate_basis_bytes": (
            sum(t.untyped_storage().nbytes() for t in output.values())
            if method == "random"
            else sum(
                t.untyped_storage().nbytes()
                for bases in candidates.values()
                for t in bases.values()
            )
        ),
        "selected_calibration_gradient_bytes": 3
        * sum(4 * spec.rows * spec.columns for spec in matrices),
    }
    if method == "random":
        details["rank_key"] = key
    if timings is not None:
        timings.update(local_times)
    return CandidateProposal(allocation.ranks, output, details)
