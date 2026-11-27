"""Pure CPU primitives for the Task 022 column-isotropic state budget."""

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from enum import StrEnum
from itertools import pairwise
from random import Random

import torch
from torch import Tensor, nn

GRAM_TOLERANCE = 1e-5
UTILITY_SCALE = 1_000_000


def _integer(value: int, label: str, minimum: int = 0) -> None:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{label} must be an integer >= {minimum}")


def _name(value: str) -> None:
    if not isinstance(value, str) or not value:
        raise ValueError("expected a nonempty canonical parameter name")


def rank_byte_cost(rows: int, columns: int) -> int:
    """Bytes per active rank for the FP32 basis and projected first moment."""
    _integer(rows, "rows", 1)
    _integer(columns, "columns", 1)
    return 4 * (rows + columns)


def selected_fixed_bytes(columns: int) -> int:
    """Bytes for the FP32 column-isotropic second moment and int64 age."""
    _integer(columns, "columns", 1)
    return 4 * columns + 8


def common_parameter_bytes(elements: int) -> int:
    """Reserve bytes for two FP32 AdamW moments and one FP32 scalar step."""
    _integer(elements, "common parameter elements")
    return 8 * elements + 4


@dataclass(frozen=True)
class MatrixSpec:
    """A canonical selected parameter with inclusive left-basis rank bounds."""

    name: str
    rows: int
    columns: int
    min_rank: int = 1
    max_rank: int | None = None

    def __post_init__(self) -> None:
        _name(self.name)
        rank_byte_cost(self.rows, self.columns)
        upper = self.rows if self.max_rank is None else self.max_rank
        _integer(upper, "maximum rank", 1)
        _integer(self.min_rank, "minimum rank", 1)
        if not self.min_rank <= upper <= self.rows:
            raise ValueError(f"invalid rank bounds for {self.name}")
        object.__setattr__(self, "max_rank", upper)

    def validate_rank(self, rank: int) -> None:
        """Require an integer rank in this matrix's configured interval."""
        _integer(rank, "rank", 1)
        upper = self.rows if self.max_rank is None else self.max_rank
        if not self.min_rank <= rank <= upper:
            raise ValueError(f"rank {rank} outside configured bounds for {self.name}")


def selected_matrix_bytes(matrix: MatrixSpec, rank: int) -> int:
    """Persistent bytes for one selected matrix at the given rank."""
    matrix.validate_rank(rank)
    return (
        selected_fixed_bytes(matrix.columns)
        + rank_byte_cost(matrix.rows, matrix.columns) * rank
    )


def partition_trainable_parameters(
    model: nn.Module, selected_names: Iterable[str]
) -> tuple[dict[str, nn.Parameter], dict[str, nn.Parameter]]:
    """Resolve tied aliases to the first PyTorch name, returning sorted partitions.

    A trainable Parameter object is counted once. Selecting it under multiple
    names is an error, matching fixed-subspace selection.
    """
    parameters = {name: p for name, p in model.named_parameters() if p.requires_grad}
    canonical = {id(p): name for name, p in parameters.items()}
    aliases = dict(model.named_parameters(remove_duplicate=False))
    selected = set()
    for alias in selected_names:
        _name(alias)
        if alias not in aliases or id(aliases[alias]) not in canonical:
            raise ValueError(f"selected parameter {alias!r} is not trainable")
        name = canonical[id(aliases[alias])]
        if name in selected:
            raise ValueError(f"duplicate selection for shared parameter {name}")
        selected.add(name)
    for name, weight in parameters.items():
        if (
            weight.dtype != torch.float32
            or weight.device.type != "cpu"
            or weight.layout != torch.strided
        ):
            raise ValueError(f"{name} must be a dense FP32 CPU parameter")
        if name in selected and (weight.ndim != 2 or min(weight.shape) < 1):
            raise ValueError(f"{name} must be a nonempty matrix")
    return (
        {name: parameters[name] for name in sorted(selected)},
        {name: parameters[name] for name in sorted(parameters.keys() - selected)},
    )


@dataclass(frozen=True)
class StateBytes:
    """Integer ledger of live and reserved persistent optimizer tensor bytes."""

    common_reserved_bytes: int
    common_live_bytes: int
    selected_fixed_bytes: int
    rank_dependent_bytes: int

    @property
    def selected_bytes(self) -> int:
        return self.selected_fixed_bytes + self.rank_dependent_bytes

    @property
    def reserved_bytes(self) -> int:
        return self.common_reserved_bytes + self.selected_bytes

    @property
    def live_bytes(self) -> int:
        return self.common_live_bytes + self.selected_bytes


def _matrix_index(matrices: Iterable[MatrixSpec]) -> dict[str, MatrixSpec]:
    index = {}
    for matrix in matrices:
        if matrix.name in index:
            raise ValueError(f"duplicate selected parameter {matrix.name}")
        index[matrix.name] = matrix
    return dict(sorted(index.items()))


def account_state(
    matrices: Iterable[MatrixSpec],
    ranks: Mapping[str, int],
    *,
    common_elements: Mapping[str, int],
    initialized_common: Iterable[str] = (),
) -> StateBytes:
    """Account for canonical ranks and common parameters under lazy AdamW.

    Excludes model parameters, gradients, activations, refresh staging,
    calibration, SVD/QR workspace, serialized checkpoints, Python overhead
    and process RSS.
    """
    index = _matrix_index(matrices)
    if ranks.keys() != index.keys():
        raise ValueError("ranks must cover the canonical selected parameter set")
    if index.keys() & common_elements.keys():
        raise ValueError("selected and common parameter sets must be disjoint")
    common_costs = {}
    for name, elements in common_elements.items():
        _name(name)
        common_costs[name] = common_parameter_bytes(elements)
    live_names = set()
    for name in initialized_common:
        if name not in common_costs or name in live_names:
            raise ValueError("expected unique initialized common parameter names")
        live_names.add(name)

    fixed = sum(selected_fixed_bytes(matrix.columns) for matrix in index.values())
    selected = sum(
        selected_matrix_bytes(matrix, ranks[name]) for name, matrix in index.items()
    )
    return StateBytes(
        sum(common_costs.values()),
        sum(common_costs[name] for name in live_names),
        fixed,
        selected - fixed,
    )


@dataclass(frozen=True)
class RankChoice:
    """A priced matrix rank's integer utility and caller-validated eligibility."""

    rank: int
    utility: int
    eligible: bool = True

    def __post_init__(self) -> None:
        _integer(self.rank, "rank", 1)
        _integer(self.utility, "utility")
        if self.utility > UTILITY_SCALE:
            raise ValueError(f"utility must be <= {UTILITY_SCALE}")
        if type(self.eligible) is not bool:
            raise ValueError("eligible must be a bool")


@dataclass(frozen=True)
class MatrixChoices:
    """All supplied rank choices for one matrix, including an eligible incumbent."""

    matrix: MatrixSpec
    current_rank: int
    choices: tuple[RankChoice, ...]

    def __post_init__(self) -> None:
        self.matrix.validate_rank(self.current_rank)
        choices = tuple(sorted(self.choices, key=lambda choice: choice.rank))
        seen = set()
        for choice in choices:
            self.matrix.validate_rank(choice.rank)
            if choice.rank in seen:
                raise ValueError(f"duplicate candidate rank for {self.matrix.name}")
            seen.add(choice.rank)
        if not any(c.rank == self.current_rank and c.eligible for c in choices):
            raise ValueError(f"missing eligible current rank for {self.matrix.name}")
        object.__setattr__(self, "choices", choices)


def quantize_utility(capture: float) -> int:
    """Clamp a finite capture ratio and round half-up as specified in Task 022."""
    if not math.isfinite(capture):
        raise ValueError("capture must be finite")
    return math.floor(UTILITY_SCALE * min(1.0, max(0.0, capture)) + 0.5)


@dataclass(frozen=True)
class AllocationResult:
    """Auditable result with a canonical name-to-rank dictionary."""

    ranks: dict[str, int]
    reserved_bytes: int
    selected_bytes: int
    total_utility: int
    changed_ranks: int
    exact_fill: bool
    budget_bytes: int
    cost_unit_bytes: int


@dataclass(frozen=True)
class _RankBudget:
    groups: tuple[MatrixChoices, ...]
    unit_costs: tuple[int, ...]
    options: tuple[tuple[RankChoice, ...], ...]
    fixed_bytes: int
    unit_bytes: int
    available_bytes: int

    @property
    def capacity(self) -> int:
        return self.available_bytes // self.unit_bytes


def _rank_budget(
    matrices: Iterable[MatrixChoices], common_reserved_bytes: int, budget_bytes: int
) -> _RankBudget:
    _integer(common_reserved_bytes, "common reserved bytes")
    _integer(budget_bytes, "budget bytes")
    groups = tuple(sorted(matrices, key=lambda group: group.matrix.name))
    if not _matrix_index(group.matrix for group in groups):
        raise ValueError("at least one selected matrix is required")
    costs = tuple(rank_byte_cost(g.matrix.rows, g.matrix.columns) for g in groups)
    fixed = sum(selected_fixed_bytes(g.matrix.columns) for g in groups)
    unit = math.gcd(*costs)
    return _RankBudget(
        groups,
        tuple(cost // unit for cost in costs),
        tuple(tuple(c for c in g.choices if c.eligible) for g in groups),
        fixed,
        unit,
        budget_bytes - common_reserved_bytes - fixed,
    )


def allocate_ranks(
    matrices: Iterable[MatrixChoices],
    *,
    common_reserved_bytes: int,
    budget_bytes: int,
    exact: bool = True,
) -> AllocationResult:
    """Maximize utility, then minimize changes, then minimize the rank vector.

    Exact mode requires byte equality. Upper-bound mode compares feasible
    costs by the same priorities, with no preference for spending more.
    A canonical rank vector uniquely determines its cost.
    """
    if type(exact) is not bool:
        raise ValueError("exact must be a bool")
    budget = _rank_budget(matrices, common_reserved_bytes, budget_bytes)
    if exact and budget.available_bytes % budget.unit_bytes:
        raise ValueError("no feasible exact allocation for the reserved byte budget")

    # The ordering key captures all three priorities. For the same prefix
    # cost, a worse prefix stays worse after appending any identical suffix.
    states = {0: (0, 0, ())}
    for group, unit_cost, choices in zip(
        budget.groups, budget.unit_costs, budget.options, strict=True
    ):
        following = {}
        for spent, (negative_utility, changes, ranks) in states.items():
            for choice in choices:
                new_cost = spent + unit_cost * choice.rank
                if new_cost <= budget.capacity:
                    key = (
                        negative_utility - choice.utility,
                        changes + (choice.rank != group.current_rank),
                        (*ranks, choice.rank),
                    )
                    if new_cost not in following or key < following[new_cost]:
                        following[new_cost] = key
        states = following
    if not states or (exact and budget.capacity not in states):
        raise ValueError("no feasible allocation for the reserved byte budget")

    spent = budget.capacity if exact else min(states, key=states.__getitem__)
    negative_utility, changes, ranks = states[spent]
    selected = budget.fixed_bytes + spent * budget.unit_bytes
    reserved = common_reserved_bytes + selected
    return AllocationResult(
        dict(zip((g.matrix.name for g in budget.groups), ranks, strict=True)),
        reserved,
        selected,
        -negative_utility,
        changes,
        reserved == budget_bytes,
        budget_bytes,
        budget.unit_bytes,
    )


def _exact_suffix_counts(budget: _RankBudget) -> list[dict[int, int]]:
    """Count feasible suffixes by their exact cost in integer budget units."""
    counts: list[dict[int, int]] = [{} for _ in budget.groups]
    counts.append({0: 1})
    if budget.available_bytes < 0 or budget.available_bytes % budget.unit_bytes:
        return counts

    for index in reversed(range(len(budget.groups))):
        unit_cost = budget.unit_costs[index]
        for cost, completions in counts[index + 1].items():
            for choice in budget.options[index]:
                total = cost + unit_cost * choice.rank
                if total <= budget.capacity:
                    counts[index][total] = counts[index].get(total, 0) + completions
    return counts


def count_exact_allocations(
    matrices: Iterable[MatrixChoices],
    *,
    common_reserved_bytes: int,
    budget_bytes: int,
) -> int:
    """Return the exact feasible-vector count, or zero for an infeasible budget."""
    budget = _rank_budget(matrices, common_reserved_bytes, budget_bytes)
    return _exact_suffix_counts(budget)[0].get(budget.capacity, 0)


@dataclass(frozen=True)
class RankSample:
    """A canonical exact allocation, its feasible set size and sampled ticket."""

    ranks: dict[str, int]
    reserved_bytes: int
    feasible_count: int
    ticket: int


def sample_exact_allocation(
    matrices: Iterable[MatrixChoices],
    *,
    common_reserved_bytes: int,
    budget_bytes: int,
    seed: int | None = None,
    rng: Random | None = None,
) -> RankSample:
    """Draw a uniform exact rank vector without consulting utilities.

    Supply an integer seed to create a local stream, or an owned Random
    instance with unbiased randrange. Use an independently keyed stream for
    any later basis draws.
    """
    if (seed is None) == (rng is None):
        raise ValueError("provide exactly one of seed or a private Random")
    if rng is None:
        if type(seed) is not int:
            raise ValueError("seed must be an integer")
        rng = Random(seed)
    elif not isinstance(rng, Random):
        raise ValueError("rng must be a private Random")

    budget = _rank_budget(matrices, common_reserved_bytes, budget_bytes)
    counts = _exact_suffix_counts(budget)
    remaining = budget.capacity
    total = counts[0].get(remaining, 0)
    if total == 0:
        raise ValueError("no feasible exact allocation for the reserved byte budget")
    ticket = rng.randrange(total)
    if type(ticket) is not int or not 0 <= ticket < total:
        raise ValueError("random ticket is outside the feasible interval")
    offset = ticket
    ranks = {}
    for index, group in enumerate(budget.groups):
        for choice in budget.options[index]:
            rest = remaining - budget.unit_costs[index] * choice.rank
            completions = counts[index + 1].get(rest, 0)
            if offset < completions:
                ranks[group.matrix.name] = choice.rank
                remaining = rest
                break
            offset -= completions
        else:
            raise RuntimeError("inconsistent suffix completion counts")
    return RankSample(ranks, budget_bytes, total, ticket)


def _cpu_tensor(value: Tensor, label: str) -> None:
    if (
        not isinstance(value, Tensor)
        or value.device.type != "cpu"
        or value.layout != torch.strided
    ):
        raise ValueError(f"{label} must be a dense CPU tensor")


def _owned_storage(tensor: Tensor, label: str) -> None:
    if (
        not tensor.is_contiguous()
        or tensor.storage_offset() != 0
        or tensor._base is not None
        or tensor.is_neg()
        or tensor.untyped_storage().nbytes() != tensor.numel() * tensor.element_size()
        or tensor.requires_grad
    ):
        raise ValueError(f"{label} must own contiguous, exactly sized storage")


def _validated_basis(
    basis: Tensor, *, allow_fp64: bool = False
) -> tuple[Tensor, float]:
    _cpu_tensor(basis, "basis")
    if basis.dtype != torch.float32 and not (
        allow_fp64 and basis.dtype == torch.float64
    ):
        dtype = "FP32 or FP64" if allow_fp64 else "FP32"
        raise ValueError(f"basis must use {dtype}")
    if basis.ndim != 2 or not 1 <= basis.size(1) <= basis.size(0):
        raise ValueError("basis must have shape (rows, rank) with 1 <= rank <= rows")
    value = basis.detach().double()
    if not torch.isfinite(value).all():
        raise ValueError("basis must be finite")
    identity = torch.eye(value.size(1), dtype=torch.float64, device="cpu")
    error = (value.T @ value - identity).abs().max().item()
    if not math.isfinite(error) or error > GRAM_TOLERANCE:
        raise ValueError(f"basis columns must be orthonormal (Gram error {error})")
    return value, error


def validate_basis(
    basis: Tensor,
    *,
    rows: int | None = None,
    rank: int | None = None,
    require_owned: bool = False,
) -> float:
    """Validate a candidate CPU FP32 basis and return its FP64 max Gram error.

    Ordinary candidates may be views. Owned state must additionally be
    contiguous, detached, and have exactly sized backing storage.
    """
    _, error = _validated_basis(basis)
    if rows is not None:
        _integer(rows, "rows", 1)
        if basis.size(0) != rows:
            raise ValueError("basis row dimension differs from the matrix")
    if rank is not None:
        _integer(rank, "rank", 1)
        if basis.size(1) != rank:
            raise ValueError("basis rank differs from the proposed rank")
    if require_owned:
        _owned_storage(basis, "basis")
    return error


def own_basis(
    basis: Tensor, *, rows: int | None = None, rank: int | None = None
) -> Tensor:
    """Validate and copy a candidate into independently owned CPU FP32 storage."""
    validate_basis(basis, rows=rows, rank=rank)
    owned = basis.detach().clone(memory_format=torch.contiguous_format)
    _owned_storage(owned, "basis")
    return owned


def _basis_pair(
    old_basis: Tensor, new_basis: Tensor, *, allow_fp64: bool
) -> tuple[Tensor, Tensor, float, float]:
    old, old_error = _validated_basis(old_basis, allow_fp64=allow_fp64)
    new, new_error = _validated_basis(new_basis, allow_fp64=allow_fp64)
    if old.size(0) != new.size(0):
        raise ValueError("bases must share the row dimension")
    return old, new, old_error, new_error


def _moment64(moment: Tensor, rank: int) -> Tensor:
    _cpu_tensor(moment, "old first moment")
    if (
        moment.dtype not in (torch.float32, torch.float64)
        or moment.ndim != 2
        or moment.size(0) != rank
        or moment.size(1) < 1
    ):
        raise ValueError(
            "old first moment must be FP32 or FP64 with shape (rank, columns)"
        )
    value = moment.detach().double()
    if not torch.isfinite(value).all():
        raise ValueError("old first moment must be finite")
    return value


@torch.no_grad()
def transport_first_moment(
    old_basis: Tensor, new_basis: Tensor, old_moment: Tensor
) -> Tensor:
    """Project the lifted old history into the new coordinates in CPU FP64.

    Accepts CPU FP32 or FP64 inputs and returns a new FP64 moment. When the
    span changes, the result carries only the representable old history.
    """
    old, new, _, _ = _basis_pair(old_basis, new_basis, allow_fp64=True)
    moment = _moment64(old_moment, old.size(1))
    transported = (new.T @ old) @ moment
    if not torch.isfinite(transported).all():
        raise FloatingPointError("first-moment projection produced nonfinite values")
    return transported


@dataclass(frozen=True)
class BasisOverlap:
    """FP64 diagnostics of two validated bases in the same ambient space."""

    old_rank: int
    new_rank: int
    old_gram_error: float
    new_gram_error: float
    principal_cosines: tuple[float, ...]
    old_outside_new: float
    new_outside_old: float
    same_span: bool
    same_span_tolerance: float
    retained_first_moment_fraction: float | None


def _overlap(
    old: Tensor,
    new: Tensor,
    old_error: float,
    new_error: float,
    old_moment: Tensor | None,
) -> BasisOverlap:
    old_rank, new_rank = old.size(1), new.size(1)
    eps = torch.finfo(torch.float64).eps
    roundoff = 8 * eps * old.size(0)
    # QR isolates span geometry from the small Gram errors of stored bases.
    # Compute the residuals directly to resolve small angles near cosine one.
    old_q = torch.linalg.qr(old, mode="reduced").Q
    new_q = torch.linalg.qr(new, mode="reduced").Q
    cross = new_q.T @ old_q
    cosines = torch.linalg.svdvals(cross)
    if not torch.isfinite(cosines).all() or cosines.max().item() > 1 + roundoff:
        raise FloatingPointError("principal cosines exceeded the FP64 roundoff bound")
    old_residual = torch.linalg.vector_norm(old - new_q @ (new_q.T @ old)).item()
    new_residual = torch.linalg.vector_norm(new - old_q @ (old_q.T @ new)).item()
    span_tolerance = roundoff * math.sqrt(max(old_rank, new_rank))
    retained = None
    if old_moment is not None:
        moment = _moment64(old_moment, old_rank)
        scale = moment.abs().max().item()
        if scale:
            moment = moment / scale
            old_lift = old @ moment
            new_lift = new @ ((new.T @ old) @ moment)
            norm = torch.linalg.vector_norm
            retained = (norm(new_lift) / norm(old_lift)).item()
    return BasisOverlap(
        old_rank,
        new_rank,
        old_error,
        new_error,
        tuple(cosines.clamp_max(1).tolist()),
        old_residual,
        new_residual,
        old_rank == new_rank and max(old_residual, new_residual) <= span_tolerance,
        span_tolerance,
        retained,
    )


@torch.no_grad()
def basis_overlap(
    old_basis: Tensor, new_basis: Tensor, *, old_moment: Tensor | None = None
) -> BasisOverlap:
    """Measure principal cosines, directional containment and retained history.

    Accepts FP32 or FP64 CPU bases. QR gives orthogonal projectors onto the
    stored column spaces. The optional norm ratio uses the raw transport
    formula and is undefined for zero old history.
    """
    return _overlap(*_basis_pair(old_basis, new_basis, allow_fp64=True), old_moment)


class TransitionKind(StrEnum):
    UNCHANGED = "unchanged"
    SAME_SPAN = "same_span_representation_change"
    RANK_INCREASE = "rank_increase"
    RANK_DECREASE = "rank_decrease"
    SPAN_REPLACEMENT = "span_replacement"


class StateAction(StrEnum):
    PRESERVE = "preserve"
    RESET = "reset"


@dataclass(frozen=True)
class TransitionDecision:
    """A descriptive basis classification and the prototype's joint action."""

    kind: TransitionKind
    overlap: BasisOverlap

    @property
    def action(self) -> StateAction:
        """Apply this action to both selected moments and their shared age."""
        if self.kind is TransitionKind.UNCHANGED:
            return StateAction.PRESERVE
        return StateAction.RESET


@torch.no_grad()
def classify_transition(old_basis: Tensor, new_basis: Tensor) -> TransitionDecision:
    """Preserve state only when the rank and logical FP32 basis bytes match."""
    old, new, old_error, new_error = _basis_pair(old_basis, new_basis, allow_fp64=False)
    overlap = _overlap(old, new, old_error, new_error, None)
    if overlap.new_rank > overlap.old_rank:
        kind = TransitionKind.RANK_INCREASE
    elif overlap.new_rank < overlap.old_rank:
        kind = TransitionKind.RANK_DECREASE
    elif torch.equal(
        old_basis.detach().resolve_neg().contiguous().view(torch.int32),
        new_basis.detach().resolve_neg().contiguous().view(torch.int32),
    ):
        # Integer views distinguish +0.0 and -0.0.
        kind = TransitionKind.UNCHANGED
    elif overlap.same_span:
        kind = TransitionKind.SAME_SPAN
    else:
        kind = TransitionKind.SPAN_REPLACEMENT
    return TransitionDecision(kind, overlap)


def selected_update_required(gradient: Tensor | None) -> bool:
    """Gate ordinary moment, age and decay updates on gradient presence.

    A zero tensor follows the ordinary equations and advances age. Scheduled
    refresh classification is independent of this update gate.
    """
    return gradient is not None


@dataclass(frozen=True)
class SelectedState:
    """Staged basis, two FP32 moments and one int64 scalar Adam age."""

    basis: Tensor
    exp_avg: Tensor
    exp_avg_sq: Tensor
    step: Tensor


def new_reset_state(basis: Tensor, *, columns: int) -> SelectedState:
    """Copy the active basis and allocate independent zero moments and age."""
    _integer(columns, "columns", 1)
    owned = own_basis(basis)
    return SelectedState(
        owned,
        torch.zeros((owned.size(1), columns), dtype=torch.float32, device="cpu"),
        torch.zeros(columns, dtype=torch.float32, device="cpu"),
        torch.zeros((), dtype=torch.int64, device="cpu"),
    )


def _state_tensor(
    value: Tensor, shape: tuple[int, ...], dtype: torch.dtype, label: str
) -> None:
    _cpu_tensor(value, label)
    if value.shape != shape or value.dtype != dtype or not torch.isfinite(value).all():
        raise ValueError(f"invalid tensor shape, dtype or values for {label}")
    _owned_storage(value, label)


def validate_proposal(
    matrices: Iterable[MatrixSpec],
    ranks: Mapping[str, int],
    states: Mapping[str, SelectedState],
    *,
    common_elements: Mapping[str, int],
    budget_bytes: int,
    initialized_common: Iterable[str] = (),
    max_ages: Mapping[str, int] | None = None,
) -> StateBytes:
    """Validate a complete staged selected state at the exact reserved budget.

    Inspect backing storage across all selected tensors. The caller can
    supply age bounds from its update history. This check never mutates state.
    """
    _integer(budget_bytes, "budget bytes")
    index = _matrix_index(matrices)
    ledger = account_state(
        index.values(),
        ranks,
        common_elements=common_elements,
        initialized_common=initialized_common,
    )
    if states.keys() != index.keys():
        raise ValueError("states must cover the canonical selected parameter set")
    if ledger.reserved_bytes != budget_bytes:
        raise ValueError("proposal must fill the exact reserved byte budget")
    if max_ages is not None and max_ages.keys() != index.keys():
        raise ValueError("age bounds must cover the canonical selected parameter set")

    storage_ranges = []
    for name, matrix in index.items():
        rank = ranks[name]
        state = states[name]
        if not isinstance(state, SelectedState):
            raise TypeError(f"invalid selected state for {name}")
        validate_basis(state.basis, rows=matrix.rows, rank=rank, require_owned=True)
        _state_tensor(
            state.exp_avg, (rank, matrix.columns), torch.float32, f"{name}.exp_avg"
        )
        _state_tensor(
            state.exp_avg_sq, (matrix.columns,), torch.float32, f"{name}.exp_avg_sq"
        )
        _state_tensor(state.step, (), torch.int64, f"{name}.step")
        age = state.step.item()
        if age < 0 or (state.exp_avg_sq < 0).any():
            raise ValueError(f"invalid selected age or second moment for {name}")
        if max_ages is not None:
            _integer(max_ages[name], f"age bound for {name}")
            if age > max_ages[name]:
                raise ValueError(f"selected age exceeds its bound for {name}")
        if age == 0 and (
            state.exp_avg.count_nonzero() or state.exp_avg_sq.count_nonzero()
        ):
            raise ValueError(f"zero selected age requires zero moments for {name}")
        for tensor in (state.basis, state.exp_avg, state.exp_avg_sq, state.step):
            storage = tensor.untyped_storage()
            start = storage.data_ptr()
            storage_ranges.append((start, start + storage.nbytes()))

    storage_ranges.sort()
    for (_, end), (start, _) in pairwise(storage_ranges):
        if end > start:
            raise ValueError("unexpected shared selected-state storage")
    return ledger
