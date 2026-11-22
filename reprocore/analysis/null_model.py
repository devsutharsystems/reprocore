"""Monte Carlo calibration against independent uniform random subspaces."""

import math
from bisect import bisect_left
from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass(frozen=True)
class RandomSubspaceNull:
    """Null scores and summary statistics on the squared-overlap scale."""

    sorted_overlaps: tuple[float, ...]
    mean: float
    standard_deviation: float
    quantiles: dict[str, float]
    expected_squared_overlap: float

    def upper_tail_probability(self, observed_overlap: float) -> float:
        """Return (1 + count(null >= observed)) / (draws + 1), including ties."""
        if not math.isfinite(observed_overlap):
            raise ValueError("observed overlap must be finite")
        n_draws = len(self.sorted_overlaps)
        count = n_draws - bisect_left(self.sorted_overlaps, observed_overlap)
        return (1 + count) / (n_draws + 1)


@torch.autocast(device_type="cpu", enabled=False)
def draw_random_bases(
    ambient: int, rank: int, draws: int, generator: torch.Generator
) -> Tensor:
    """Draw uniform FP32 CPU subspaces by reduced QR of isotropic Gaussians."""
    gaussian = torch.randn(
        draws, ambient, rank, dtype=torch.float32, device="cpu", generator=generator
    )
    return torch.linalg.qr(gaussian, mode="reduced").Q


@torch.autocast(device_type="cpu", enabled=False)
def estimate_null(
    ambient_dimension: int,
    rank_a: int,
    rank_b: int,
    *,
    draws: int,
    generator: torch.Generator,
) -> RandomSubspaceNull:
    """Draw independent Gaussian matrices and use their reduced QR column spans.

    Isotropy makes each span uniform on the corresponding Grassmannian.
    QR sign conventions leave the span invariant. If one basis spans the
    ambient space, every overlap is exactly the smaller rank.
    """
    if type(ambient_dimension) is not int or ambient_dimension < 1:
        raise ValueError("ambient dimension must be a positive integer")
    for rank in (rank_a, rank_b):
        if type(rank) is not int or not 1 <= rank <= ambient_dimension:
            raise ValueError("null ranks must be integers in [1, ambient dimension]")
    if type(draws) is not int or draws < 2:
        raise ValueError("null draws must be an integer of at least 2")
    if generator.device.type != "cpu":
        raise ValueError("the null model requires a seeded CPU generator")

    smaller_rank = min(rank_a, rank_b)
    if max(rank_a, rank_b) == ambient_dimension:
        overlaps = torch.full((draws,), smaller_rank, dtype=torch.float32, device="cpu")
    else:
        scores = []
        for start in range(0, draws, 64):
            batch_size = min(64, draws - start)
            basis_a, basis_b = (
                draw_random_bases(ambient_dimension, rank, batch_size, generator)
                for rank in (rank_a, rank_b)
            )
            cross = basis_a.transpose(-2, -1) @ basis_b
            scores.append(cross.square().sum(dim=(-2, -1)).clamp(0, smaller_rank))
        overlaps = torch.cat(scores)

    if not torch.isfinite(overlaps).all():
        raise FloatingPointError("random-subspace null produced nonfinite overlaps")
    probabilities = {"0.50": 0.50, "0.95": 0.95, "0.99": 0.99}
    quantiles = torch.quantile(
        overlaps, overlaps.new_tensor(list(probabilities.values()))
    )
    return RandomSubspaceNull(
        tuple(overlaps.sort().values.tolist()),
        overlaps.mean().item(),
        overlaps.std(correction=1).item(),
        dict(zip(probabilities, quantiles.tolist(), strict=True)),
        rank_a * rank_b / ambient_dimension,
    )
