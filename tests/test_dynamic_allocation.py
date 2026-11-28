"""Exact integer and bounded CPU numerical fixtures for Task 023."""

import math
import random
from dataclasses import replace
from itertools import product

import numpy as np
import pytest
import torch
from torch import nn

from reprocore.optim.dynamic_allocation import (
    GRAM_TOLERANCE,
    MatrixChoices,
    MatrixSpec,
    RankChoice,
    StateAction,
    TransitionKind,
    account_state,
    allocate_ranks,
    basis_overlap,
    classify_transition,
    common_parameter_bytes,
    count_exact_allocations,
    new_reset_state,
    own_basis,
    partition_trainable_parameters,
    quantize_utility,
    rank_byte_cost,
    sample_exact_allocation,
    selected_fixed_bytes,
    selected_matrix_bytes,
    selected_update_required,
    transport_first_moment,
    validate_basis,
    validate_proposal,
)
from reprocore.optim.fixed_subspace import measure_state


@pytest.fixture
def historical_layout():
    matrices = []
    common = {
        "token_embedding.weight": 257 * 64,
        "position_embedding.weight": 64 * 64,
        "final_norm.weight": 64,
        "final_norm.bias": 64,
    }
    for block in range(2):
        prefix = f"blocks.{block}"
        shapes = {
            **dict.fromkeys(("q_proj", "k_proj", "v_proj", "out_proj"), (64, 64)),
            "up_proj": (128, 64),
            "down_proj": (64, 128),
        }
        for name, (rows, columns) in shapes.items():
            matrices.append(MatrixSpec(f"{prefix}.{name}.weight", rows, columns, 2, 7))
            common[f"{prefix}.{name}.bias"] = rows
        for norm, field in product(("attn_norm", "mlp_norm"), ("weight", "bias")):
            common[f"{prefix}.{norm}.{field}"] = 64
    return matrices, common


def test_historical_exact_state_and_budget(historical_layout):
    matrices, common = historical_layout
    ranks = {m.name: 4 for m in matrices}
    ledger = account_state(matrices, ranks, common_elements=common)
    assert len(matrices) == 12 and len(common) == 24
    assert rank_byte_cost(64, 64) == 512
    assert rank_byte_cost(128, 64) == rank_byte_cost(64, 128) == 768
    assert ledger.common_reserved_bytes == 176_736
    assert ledger.common_live_bytes == 0
    assert ledger.selected_fixed_bytes == 3_680
    assert ledger.rank_dependent_bytes == 28_672
    assert ledger.selected_bytes == ledger.live_bytes == 32_352
    assert ledger.reserved_bytes == 209_088
    full = account_state(
        matrices, ranks, common_elements=common, initialized_common=common
    )
    assert full.live_bytes == full.reserved_bytes == 209_088

    choices = tuple(
        MatrixChoices(m, 4, tuple(RankChoice(rank, 42) for rank in range(2, 8)))
        for m in matrices
    )
    budget = {
        "common_reserved_bytes": ledger.common_reserved_bytes,
        "budget_bytes": 209_088,
    }
    allocation = allocate_ranks(choices, **budget)
    assert allocation.ranks == ranks
    assert allocation.selected_bytes == ledger.selected_bytes
    assert allocation.cost_unit_bytes == 256
    assert ledger.rank_dependent_bytes // allocation.cost_unit_bytes == 112
    assert allocation.total_utility == 12 * 42
    assert allocation.changed_ranks == 0 and allocation.exact_fill
    assert allocation.reserved_bytes == allocation.budget_bytes == 209_088
    sample = sample_exact_allocation(choices, **budget, seed=272)
    assert sample.feasible_count > 1
    assert (
        account_state(matrices, sample.ranks, common_elements=common).reserved_bytes
        == 209_088
    )
    with pytest.raises(ValueError, match="feasible"):
        allocate_ranks(choices, **(budget | {"budget_bytes": ledger.live_bytes}))


def test_tied_model_accounting_and_partially_initialized_common():
    model = nn.Module()
    model.selected = nn.Parameter(torch.ones(3, 2))
    model.tied_selected = model.selected
    model.common = nn.Parameter(torch.ones(5))
    model.tied_common = model.common
    model.scalar = nn.Parameter(torch.ones(()))
    model.frozen = nn.Parameter(torch.ones(1, dtype=torch.float64), requires_grad=False)

    selected, common = partition_trainable_parameters(model, ("tied_selected",))
    assert list(selected) == ["selected"] and list(common) == ["common", "scalar"]
    assert selected["selected"] is model.selected
    matrix = MatrixSpec("selected", *selected["selected"].shape)
    assert selected_fixed_bytes(2) == 16
    assert selected_matrix_bytes(matrix, 2) == 56
    assert common_parameter_bytes(5) == 44
    ledger = account_state(
        [matrix],
        {"selected": 2},
        common_elements={name: p.numel() for name, p in common.items()},
        initialized_common=("scalar",),
    )
    assert ledger.selected_bytes == 56
    assert ledger.common_reserved_bytes == 56
    assert ledger.common_live_bytes == 12
    assert ledger.live_bytes == 68 and ledger.reserved_bytes == 112

    with pytest.raises(ValueError, match="duplicate selection"):
        partition_trainable_parameters(model, ("tied_selected", "selected"))
    with pytest.raises(ValueError, match="not trainable"):
        partition_trainable_parameters(model, ("frozen",))
    with pytest.raises(ValueError, match="nonempty matrix"):
        partition_trainable_parameters(model, ("scalar",))
    with pytest.raises(ValueError, match="initialized common"):
        account_state(
            [matrix],
            {"selected": 2},
            common_elements={"common": 5},
            initialized_common=("tied_common",),
        )


@pytest.mark.parametrize(
    "rows, columns, lo, hi",
    [
        (0, 4, 1, 3),
        (4, -2, 1, 3),
        (4.0, 4, 1, 3),
        (True, 4, 1, 3),
        (4, 4, 0, 3),
        (4, 4, 3, 2),
        (4, 4, 1, 5),
        (4, 4, 1, 3.0),
    ],
)
def test_invalid_dimensions_and_rank_bounds(rows, columns, lo, hi):
    with pytest.raises(ValueError):
        MatrixSpec("matrix", rows, columns, lo, hi)


def test_ledger_rejects_duplicate_and_incomplete_canonical_inputs():
    matrix = MatrixSpec("weight", 4, 2)
    with pytest.raises(ValueError, match="duplicate selected"):
        account_state([matrix, matrix], {"weight": 1}, common_elements={})
    with pytest.raises(ValueError, match="canonical selected"):
        account_state([matrix], {"alias": 1}, common_elements={})
    with pytest.raises(ValueError, match="disjoint"):
        account_state([matrix], {"weight": 1}, common_elements={"weight": 8})
    with pytest.raises(ValueError, match="initialized common"):
        account_state(
            [matrix],
            {"weight": 1},
            common_elements={"common": 8},
            initialized_common=("common", "common"),
        )
    for elements in (-1, False, 2.0):
        with pytest.raises(ValueError, match="elements"):
            common_parameter_bytes(elements)


def _group(name, rows, columns, current, *choices):
    return MatrixChoices(
        MatrixSpec(name, rows, columns), current, tuple(RankChoice(*c) for c in choices)
    )


def _exhaustive(groups, common_reserve):
    groups = sorted(groups, key=lambda g: g.matrix.name)
    for choices in product(
        *(tuple(c for c in g.choices if c.eligible) for g in groups)
    ):
        ranks = tuple(c.rank for c in choices)
        pairs = tuple(zip(groups, choices, strict=True))
        # Price independently of the production accounting routines.
        cost = common_reserve + sum(
            4 * g.matrix.columns + 8 + 4 * (g.matrix.rows + g.matrix.columns) * c.rank
            for g, c in pairs
        )
        key = (
            -sum(c.utility for c in choices),
            sum(g.current_rank != c.rank for g, c in pairs),
            ranks,
        )
        yield cost, key


@pytest.mark.parametrize("exact", (True, False))
@pytest.mark.parametrize("utilities", [(1, 1, 1, 1), (0, 2, 3, 6), (9, 0, 3, 2)])
def test_integer_dp_matches_exhaustive_mixed_cost_grids(exact, utilities):
    groups = [
        _group("z", 3, 1, 2, (2, utilities[0]), (1, utilities[1]), (3, 100, False)),
        _group("a", 3, 2, 1, (3, 2), (2, utilities[2]), (1, utilities[3])),
        _group("m", 2, 1, 1, (2, 1), (1, 0)),
    ]
    common = 2**59 + 17
    records = list(_exhaustive(groups, common))
    minimum = min(cost for cost, _ in records)
    maximum = max(cost for cost, _ in records)
    for budget in range(minimum - 1, maximum + 3):
        admissible = [
            (key, cost)
            for cost, key in records
            if cost == budget or (not exact and cost <= budget)
        ]
        kwargs = {
            "common_reserved_bytes": common,
            "budget_bytes": budget,
            "exact": exact,
        }
        if not admissible:
            with pytest.raises(ValueError, match="allocation"):
                allocate_ranks(groups, **kwargs)
            continue
        (negative_utility, changes, ranks), cost = min(admissible)
        result = allocate_ranks(groups, **kwargs)
        reordered = [replace(g, choices=g.choices[::-1]) for g in reversed(groups)]
        assert result == allocate_ranks(reordered, **kwargs)
        assert result == allocate_ranks(groups, **kwargs)
        assert list(result.ranks) == ["a", "m", "z"]
        assert tuple(result.ranks.values()) == ranks
        assert result.reserved_bytes == cost
        assert result.selected_bytes == cost - common
        assert result.total_utility == -negative_utility
        assert result.changed_ranks == changes
        assert result.exact_fill is (cost == budget)


def test_ties_prefer_changes_then_lexicographic_vector_even_at_different_costs():
    choices = ((2, 10), (1, 10))
    a = _group("a", 2, 1, 2, *choices)
    b = _group("b", 2, 1, 1, *choices)
    budget = {"common_reserved_bytes": 0, "budget_bytes": 60}
    assert allocate_ranks([b, a], **budget).ranks == {"a": 2, "b": 1}
    assert allocate_ranks([b, replace(a, current_rank=1)], **budget).ranks == {
        "a": 1,
        "b": 2,
    }

    # Both best alternatives change one rank, and the lexicographically first
    # one spends fewer bytes. The incumbent exceeds the upper bound here.
    a = _group("a", 2, 2, 2, *choices)
    b = _group("b", 2, 1, 2, *choices)
    result = allocate_ranks(
        [b, a], common_reserved_bytes=0, budget_bytes=72, exact=False
    )
    assert result.ranks == {"a": 1, "b": 2}
    assert result.reserved_bytes == 68 and not result.exact_fill


def test_rejects_missing_duplicate_and_out_of_bounds_choices():
    matrix = MatrixSpec("a", 4, 2, 1, 3)
    with pytest.raises(ValueError, match="missing eligible current"):
        MatrixChoices(matrix, 1, (RankChoice(2, 1),))
    with pytest.raises(ValueError, match="missing eligible current"):
        MatrixChoices(matrix, 1, (RankChoice(1, 0, False),))
    with pytest.raises(ValueError, match="duplicate candidate"):
        MatrixChoices(matrix, 1, (RankChoice(1, 0), RankChoice(1, 1, False)))
    with pytest.raises(ValueError, match="outside configured bounds"):
        MatrixChoices(matrix, 1, (RankChoice(1, 0), RankChoice(4, 0, False)))
    for rank, utility in ((True, 0), (1.0, 0), (1, -1), (1, 1_000_001), (1, 1.0)):
        with pytest.raises(ValueError):
            RankChoice(rank, utility)
    zero_scoring_fallback = MatrixChoices(matrix, 2, (RankChoice(2, 0),))
    cost = selected_matrix_bytes(matrix, 2)
    result = allocate_ranks(
        [zero_scoring_fallback], common_reserved_bytes=0, budget_bytes=cost
    )
    assert (
        result.ranks == {"a": 2} and result.total_utility == result.changed_ranks == 0
    )
    with pytest.raises(ValueError, match="feasible"):
        allocate_ranks(
            [zero_scoring_fallback],
            common_reserved_bytes=0,
            budget_bytes=selected_matrix_bytes(matrix, 3),
        )
    with pytest.raises(ValueError, match="duplicate selected"):
        allocate_ranks(
            [zero_scoring_fallback] * 2, common_reserved_bytes=0, budget_bytes=cost
        )


@pytest.mark.parametrize("budget", (-1, 50.0, True))
def test_budgets_are_nonnegative_integers(budget):
    group = _group("matrix", 3, 1, 1, (1, 0))
    with pytest.raises(ValueError, match="budget bytes"):
        allocate_ranks([group], common_reserved_bytes=0, budget_bytes=budget)
    with pytest.raises(ValueError, match="common reserved"):
        count_exact_allocations([group], common_reserved_bytes=budget, budget_bytes=50)


def test_quantization_half_up_clamping_and_finiteness():
    assert quantize_utility(-0.125) == 0
    assert quantize_utility(0.00000049) == 0
    assert quantize_utility(0.0000005) == 1
    assert quantize_utility(0.1234565) == 123_457
    assert quantize_utility(1.125) == 1_000_000
    for capture in (math.nan, math.inf, -math.inf):
        with pytest.raises(ValueError, match="finite"):
            quantize_utility(capture)


class TicketRandom(random.Random):
    """Supply exactly one chosen ticket to exhaustively test unranking."""

    def __init__(self, ticket, count):
        super().__init__(0)
        self.ticket = ticket
        self.count = count
        self.draws = 0

    def randrange(self, stop):
        assert stop == self.count and self.draws == 0
        self.draws += 1
        return self.ticket


def test_suffix_counts_and_every_uniform_ticket_match_exhaustive_vectors():
    groups = [
        _group("z", 3, 1, 1, (1, 0), (2, 0), (3, 0)),
        _group("a", 2, 2, 1, (2, 1), (1, 90)),
        _group("m", 4, 4, 2, (1, 4), (3, 3, False), (2, 2)),
    ]
    common = 17
    reference = list(_exhaustive(groups, common))
    assert (
        max(
            sum(cost == candidate_cost for cost, _ in reference)
            for candidate_cost, _ in reference
        )
        >= 3
    )
    minimum = min(cost for cost, _ in reference)
    maximum = max(cost for cost, _ in reference)
    for budget in range(minimum - 1, maximum + 2):
        vectors = sorted(key[2] for cost, key in reference if cost == budget)
        kwargs = {"common_reserved_bytes": common, "budget_bytes": budget}
        assert count_exact_allocations(groups, **kwargs) == len(vectors)
        if not vectors:
            with pytest.raises(ValueError, match="no feasible exact"):
                sample_exact_allocation(groups, **kwargs, seed=0)
        for ticket, vector in enumerate(vectors):
            rng = TicketRandom(ticket, len(vectors))
            sample = sample_exact_allocation(groups, **kwargs, rng=rng)
            assert rng.draws == 1
            assert tuple(sample.ranks) == ("a", "m", "z")
            assert tuple(sample.ranks.values()) == vector
            assert sample.reserved_bytes == budget
            assert (sample.ticket, sample.feasible_count) == (ticket, len(vectors))


def test_random_counts_and_tickets_use_arbitrary_precision():
    groups = [_group(f"m{index:02}", 2, 1, 1, (1, 0), (2, 0)) for index in range(70)]
    kwargs = {"common_reserved_bytes": 0, "budget_bytes": 70 * 12 + 105 * 12}
    expected = math.comb(70, 35)
    assert expected > 2**64
    assert count_exact_allocations(groups, **kwargs) == expected
    sample = sample_exact_allocation(
        groups, **kwargs, rng=TicketRandom(expected - 1, expected)
    )
    assert tuple(sample.ranks.values()) == (2,) * 35 + (1,) * 35


def test_random_replay_has_no_global_rng_or_gradient_utility_dependency():
    groups = [_group(f"m{i}", 4, 4, 2, (1, 0), (2, i), (3, 50)) for i in range(5)]
    permuted = [
        replace(
            g,
            choices=tuple(
                replace(c, utility=1_000_000 - c.utility) for c in g.choices[::-1]
            ),
        )
        for g in groups[::-1]
    ]
    kwargs = {"common_reserved_bytes": 0, "budget_bytes": 5 * 24 + 10 * 32}
    python_state = random.getstate()
    numpy_state = np.random.get_state()
    torch_state = torch.get_rng_state()
    first = [sample_exact_allocation(groups, **kwargs, seed=seed) for seed in range(5)]
    reordered = [
        sample_exact_allocation(permuted, **kwargs, seed=seed) for seed in range(5)
    ]
    assert first == reordered
    assert len({tuple(s.ranks.values()) for s in first}) > 1
    assert all(
        sum(s.ranks.values()) == 10 and s.reserved_bytes == kwargs["budget_bytes"]
        for s in first
    )
    assert random.getstate() == python_state
    after = np.random.get_state()
    assert after[0] == numpy_state[0] and after[2:] == numpy_state[2:]
    np.testing.assert_array_equal(after[1], numpy_state[1])
    assert torch.equal(torch.get_rng_state(), torch_state)
    with pytest.raises(ValueError, match="exactly one"):
        sample_exact_allocation(groups, **kwargs)
    with pytest.raises(ValueError, match="exactly one"):
        sample_exact_allocation(groups, **kwargs, seed=0, rng=random.Random(0))
    with pytest.raises(ValueError, match="outside the feasible interval"):
        sample_exact_allocation(
            groups,
            **kwargs,
            rng=TicketRandom(first[0].feasible_count, first[0].feasible_count),
        )


def test_fp64_gram_diagnostic_and_tolerance():
    basis = torch.tensor([[1 + 2**-20]], dtype=torch.float32)
    error = (1 + 2**-20) ** 2 - 1
    assert validate_basis(basis) == error
    assert error != (basis.T @ basis - torch.eye(1)).item()
    assert error < GRAM_TOLERANCE
    with pytest.raises(ValueError, match="orthonormal"):
        validate_basis(torch.tensor([[1 + 1e-5]], dtype=torch.float32))


def test_owned_basis_copies_rank_slices_views_and_aliases():
    parent = torch.eye(4)
    source = parent[:, :2].detach().requires_grad_()
    assert not source.is_contiguous()
    contiguous_parent = torch.cat((torch.eye(2), torch.eye(2)))
    oversized = contiguous_parent[:2].detach()
    assert oversized.is_contiguous()
    assert oversized.untyped_storage().nbytes() == 32
    for candidate in (source, oversized, parent.view(4, 4)):
        assert validate_basis(candidate) == 0
        with pytest.raises(ValueError, match="own contiguous"):
            validate_basis(candidate, require_owned=True)
        copied = own_basis(candidate, rows=candidate.size(0), rank=candidate.size(1))
        assert validate_basis(copied, require_owned=True) == 0
        assert copied.untyped_storage().nbytes() == 4 * candidate.numel()
        assert (
            copied.untyped_storage().data_ptr()
            != candidate.untyped_storage().data_ptr()
        )
        assert copied.is_contiguous() and not copied.requires_grad
        assert torch.equal(copied, candidate)
    clone = own_basis(parent)
    second = own_basis(clone.detach())
    second.zero_()
    assert torch.equal(clone, parent)
    assert torch.equal(parent, torch.eye(4))


@pytest.mark.parametrize(
    "candidate, error",
    [
        (torch.eye(2, dtype=torch.float64), "FP32"),
        (torch.empty(2, 1, device="meta"), "CPU"),
        (torch.eye(2).to_sparse(), "dense"),
        (torch.ones(3), "shape"),
        (torch.empty(3, 0), "shape"),
        (torch.ones(2, 3), "shape"),
        (torch.ones(3, 2), "orthonormal"),
        (torch.tensor([[math.nan], [1.0]]), "finite"),
        (torch.tensor([[math.inf], [1.0]]), "finite"),
    ],
)
def test_invalid_active_basis(candidate, error):
    with pytest.raises(ValueError, match=error):
        own_basis(candidate)


def test_validate_basis_checks_expected_rows_and_rank():
    with pytest.raises(ValueError, match="row dimension"):
        validate_basis(torch.eye(3), rows=4)
    with pytest.raises(ValueError, match="proposed rank"):
        validate_basis(torch.eye(3), rank=2)


def _rotation(dtype):
    return torch.tensor([[0.6, -0.8], [0.8, 0.6]], dtype=dtype)


def test_fp64_overlap_reports_containment_in_both_directions():
    axes = torch.eye(5, dtype=torch.float64)
    old = axes[:, :2]
    larger = axes[:, :3]
    history = torch.tensor([[3.0], [4.0]], dtype=torch.float64)
    growth = basis_overlap(old, larger, old_moment=history)
    shrink = basis_overlap(larger, old)
    assert (growth.old_rank, growth.new_rank) == (2, 3)
    assert growth.principal_cosines == shrink.principal_cosines == (1, 1)
    assert growth.old_gram_error == growth.new_gram_error == 0
    assert growth.old_outside_new == shrink.new_outside_old == 0
    assert growth.new_outside_old == shrink.old_outside_new == 1
    assert not growth.same_span and not shrink.same_span
    assert growth.retained_first_moment_fraction == 1
    singleton = basis_overlap(old, axes[:, :1], old_moment=history)
    assert singleton.retained_first_moment_fraction == pytest.approx(0.6, abs=1e-12)
    empty_history = basis_overlap(old, larger, old_moment=torch.zeros(2, 1))
    assert empty_history.retained_first_moment_fraction is None
    disjoint = basis_overlap(old, axes[:, 2:4], old_moment=history)
    assert disjoint.principal_cosines == (0, 0)
    assert disjoint.old_outside_new == pytest.approx(math.sqrt(2), abs=1e-12)
    assert disjoint.new_outside_old == disjoint.old_outside_new
    assert disjoint.retained_first_moment_fraction == 0


def test_near_overlap_is_visible_even_when_cosine_rounds_to_one():
    old = torch.tensor([[1.0], [0.0]], dtype=torch.float64)
    new = torch.tensor([[1.0], [1e-9]], dtype=torch.float64)
    result = basis_overlap(old, new)
    assert result.principal_cosines == (1.0,)
    assert result.old_outside_new == pytest.approx(1e-9, abs=1e-15)
    assert result.new_outside_old == pytest.approx(1e-9, abs=1e-15)
    assert result.old_outside_new > result.same_span_tolerance
    assert not result.same_span


def test_overlap_uses_orthogonal_projectors_for_accepted_gram_error():
    old = torch.eye(2, dtype=torch.float32)
    new = old * (1 + 2**-20)
    result = basis_overlap(old, new, old_moment=torch.ones(2, 1))
    assert result.new_gram_error == validate_basis(new) > 0
    assert result.principal_cosines == (1.0, 1.0)
    assert result.same_span
    assert result.old_outside_new == result.new_outside_old == 0
    # The raw lift follows the transport formula using the stored input.
    expected = (1 + 2**-20) ** 2
    assert result.retained_first_moment_fraction == pytest.approx(expected, abs=1e-12)


@pytest.mark.parametrize("dtype", (torch.float32, torch.float64))
@pytest.mark.parametrize(
    "case",
    [
        "identity",
        "rotation",
        "sign",
        "grow",
        "shrink",
        "orthogonal",
        "partial",
        "near",
        "zero",
    ],
)
def test_transport_projection_identity_residual_and_nonexpansion(dtype, case):
    axes = torch.eye(4, dtype=dtype)
    old = axes[:, :2]
    moment = torch.tensor([[0.5, -1.0, 0.4], [0.25, 0.5, -0.8]], dtype=dtype)
    expected = None
    if case == "rotation":
        rotation = _rotation(dtype)
        new = old @ rotation
        expected = rotation.double().T @ moment.double()
    elif case == "sign":
        new = old * torch.tensor([-1, 1])
        expected = moment.double() * torch.tensor([[-1], [1]])
    elif case == "grow":
        new = axes[:, :3]
        expected = torch.cat((moment.double(), torch.zeros(1, 3, dtype=torch.float64)))
    elif case == "shrink":
        new = axes[:, 1:2]
        expected = moment[1:].double()
    elif case == "orthogonal":
        new = axes[:, 2:]
        expected = torch.zeros_like(moment, dtype=torch.float64)
    elif case in {"partial", "near"}:
        angle = 0.4 if case == "partial" else 2e-6
        new = torch.stack(
            (axes[:, 0], axes[:, 1] * math.cos(angle) + axes[:, 2] * math.sin(angle)),
            dim=1,
        )
    else:
        new = old
        if case == "zero":
            moment.zero_()
        expected = moment.double()

    snapshots = [value.clone() for value in (old, new, moment)]
    atol = 1e-12 if dtype == torch.float64 else 1e-5
    transported = transport_first_moment(old, new, moment)
    assert transported.dtype == torch.float64 and not transported.requires_grad
    new64, old64 = new.double(), old.double()
    old_lift = old64 @ moment.double()
    new_lift = new64 @ transported
    reference = (new64 @ new64.T) @ old_lift
    torch.testing.assert_close(new_lift, reference, atol=atol, rtol=atol)
    discarded = new64.T @ (old_lift - new_lift)
    torch.testing.assert_close(
        discarded, torch.zeros_like(discarded), atol=atol, rtol=0
    )
    assert (
        torch.linalg.vector_norm(new_lift) <= torch.linalg.vector_norm(old_lift) + atol
    )
    if expected is not None:
        torch.testing.assert_close(transported, expected, atol=atol, rtol=atol)
    if case in ("identity", "rotation", "sign", "grow"):
        torch.testing.assert_close(new_lift, old_lift, atol=atol, rtol=atol)
    for value, snapshot in zip((old, new, moment), snapshots, strict=True):
        assert torch.equal(value, snapshot)


@pytest.mark.parametrize(
    "moment",
    [
        torch.zeros(1, 2),
        torch.zeros(2),
        torch.zeros(2, 0),
        torch.ones(2, 1, dtype=torch.int64),
        torch.tensor([[math.nan], [0]]),
        torch.tensor([[0], [math.inf]]),
    ],
)
def test_transport_and_overlap_reject_invalid_moments(moment):
    with pytest.raises(ValueError, match="old first moment"):
        transport_first_moment(torch.eye(2), torch.eye(2), moment)
    with pytest.raises(ValueError, match="old first moment"):
        basis_overlap(torch.eye(2), torch.eye(2), old_moment=moment)


def test_rejects_incompatible_and_degenerate_basis_pairs():
    with pytest.raises(ValueError, match="row dimension"):
        transport_first_moment(torch.eye(2), torch.eye(3), torch.ones(2, 1))
    with pytest.raises(ValueError, match="orthonormal"):
        basis_overlap(torch.eye(2), torch.ones(2, 2))
    with pytest.raises(ValueError, match="finite"):
        transport_first_moment(
            torch.eye(2), torch.tensor([[math.inf], [1]]), torch.ones(2, 1)
        )


def test_isotropic_second_moment_same_span_invariance_and_rank_normalization():
    full = torch.eye(3, dtype=torch.float64)[:, :2]
    gradient = torch.tensor([[0.5, 2], [0, 0], [-1.1, 0.2]], dtype=torch.float64)

    def statistic(basis):
        return (basis.T @ gradient).square().mean(dim=0)

    torch.testing.assert_close(
        statistic(full @ _rotation(torch.float64)),
        statistic(full),
        atol=1e-12,
        rtol=1e-12,
    )
    assert torch.equal(statistic(full[:, :1]), 2 * statistic(full))


def test_same_isotropic_history_cannot_reconstruct_statistics_after_span_change():
    u = torch.eye(3, dtype=torch.float64)
    old = u[:, :2]
    new = u[:, 1:]
    first_history = u[:, :1]
    second_history = u[:, 1:2]
    # For a one-gradient history, both old mean squares (and their EMAs) match.
    assert torch.equal(
        (old.T @ first_history).square().mean(0),
        (old.T @ second_history).square().mean(0),
    )
    assert (new.T @ first_history).square().mean().item() == 0
    assert (new.T @ second_history).square().mean().item() == 0.5


def test_diagonal_second_moment_is_missing_rotation_cross_terms():
    a = torch.tensor([1.0, 1.0], dtype=torch.float64)
    b = torch.tensor([1.0, -1.0], dtype=torch.float64)
    assert torch.equal(a.square(), b.square())
    rotation = _rotation(a.dtype)
    rotated_a = (rotation.T @ a).square()
    rotated_b = (rotation.T @ b).square()
    torch.testing.assert_close(
        rotated_a, torch.tensor([1.96, 0.04], dtype=a.dtype), atol=1e-12, rtol=1e-12
    )
    torch.testing.assert_close(rotated_a, rotated_b.flip(0), atol=1e-12, rtol=1e-12)
    assert not torch.equal(rotated_a, rotated_b)


@pytest.mark.parametrize(
    "change, expected",
    [
        ("identical", TransitionKind.UNCHANGED),
        ("negative_zero", TransitionKind.SAME_SPAN),
        ("permutation", TransitionKind.SAME_SPAN),
        ("sign", TransitionKind.SAME_SPAN),
        ("rotation", TransitionKind.SAME_SPAN),
        ("growth", TransitionKind.RANK_INCREASE),
        ("shrink", TransitionKind.RANK_DECREASE),
        ("replacement", TransitionKind.SPAN_REPLACEMENT),
        ("near", TransitionKind.SPAN_REPLACEMENT),
    ],
)
def test_transition_policy_uses_logical_fp32_bytes(change, expected):
    axes = torch.eye(4)
    old = own_basis(axes[:, :2])
    new = {
        "identical": old.clone(),
        "negative_zero": old.clone(),
        "permutation": old.flip(1),
        "sign": -old,
        "rotation": old @ _rotation(torch.float32),
        "growth": axes[:, :3],
        "shrink": axes[:, :1],
        "replacement": axes[:, 2:],
        "near": old + 1e-8 * axes[:, 2:],
    }[change]
    if change == "negative_zero":
        new[2, 0] = -0.0
        assert torch.equal(old, new)
    before = (old.clone().view(torch.int32), new.contiguous().clone().view(torch.int32))
    decision = classify_transition(old, new)
    assert decision.kind is expected
    action = StateAction.PRESERVE if change == "identical" else StateAction.RESET
    assert decision.action is action
    if expected is TransitionKind.SAME_SPAN:
        assert decision.overlap.same_span
    assert torch.equal(old.view(torch.int32), before[0])
    assert torch.equal(new.contiguous().view(torch.int32), before[1])


def test_reset_state_and_update_gate_are_independent():
    basis = torch.eye(4)[:, :2]
    state = new_reset_state(basis, columns=3)
    assert state.basis.shape == (4, 2) and state.basis.dtype == torch.float32
    assert state.exp_avg.shape == (2, 3) and state.exp_avg.dtype == torch.float32
    assert state.exp_avg_sq.shape == (3,) and state.exp_avg_sq.dtype == torch.float32
    assert state.step.shape == () and state.step.dtype == torch.int64
    assert state.step.item() == 0
    assert state.exp_avg.count_nonzero() == state.exp_avg_sq.count_nonzero() == 0
    tensors = (state.basis, state.exp_avg, state.exp_avg_sq, state.step)
    pointers = set()
    for tensor in tensors:
        storage = tensor.untyped_storage()
        assert tensor.device.type == "cpu" and tensor.is_contiguous()
        assert storage.nbytes() == tensor.numel() * tensor.element_size()
        pointers.add(storage.data_ptr())
    assert len(pointers) == 4 and basis.untyped_storage().data_ptr() not in pointers
    assert not selected_update_required(None)
    assert selected_update_required(torch.zeros(4, 3))
    for preceding_gradient in (None, torch.zeros(4, 3)):
        # Eligibility to update does not control the scheduled refresh decision.
        assert selected_update_required(preceding_gradient) is (
            preceding_gradient is not None
        )
        assert (
            classify_transition(state.basis, -state.basis).action is StateAction.RESET
        )


@pytest.fixture
def proposal():
    matrices = {name: MatrixSpec(name, 3, 2, 1, 2) for name in ("a", "b")}
    ranks = dict.fromkeys(matrices, 2)
    basis = torch.eye(3)[:, :2]
    states = {name: new_reset_state(basis, columns=2) for name in matrices}
    common = {"bias": 2, "embedding": 3}
    kwargs = {
        "common_elements": common,
        "budget_bytes": 112 + 48,
        "initialized_common": ("bias",),
        "max_ages": {"a": 4, "b": 0},
    }
    return matrices, ranks, states, kwargs


def test_complete_proposal_reconciles_measured_and_reserved_bytes(proposal):
    matrices, ranks, states, kwargs = proposal
    states["a"].step.fill_(4)
    states["a"].exp_avg.fill_(0.25)
    states["a"].exp_avg_sq.fill_(0.5)
    ledger = validate_proposal(matrices.values(), ranks, states, **kwargs)
    selected = {name: vars(state) for name, state in states.items()}
    common = {
        "bias": {
            "step": torch.ones(()),
            "exp_avg": torch.zeros(2),
            "exp_avg_sq": torch.zeros(2),
        }
    }
    measured = measure_state(selected, common)
    assert ledger.reserved_bytes == 160
    assert ledger.live_bytes == measured["total_state_bytes"] == 132
    assert states["a"].step.item() == 4 and states["a"].exp_avg[0, 0].item() == 0.25


@pytest.mark.parametrize(
    "change, error",
    [
        ("rank_extra", "ranks must cover"),
        ("rank_bounds", "configured bounds"),
        ("state_missing", "states must cover"),
        ("basis_shape", "row dimension"),
        ("basis_rank", "proposed rank"),
        ("basis_alias", "shared selected-state"),
        ("parent_storage", "exactly sized"),
        ("first_shape", "exp_avg"),
        ("first_nonfinite", "exp_avg"),
        ("moment_alias", "shared selected-state"),
        ("negative_second", "second moment"),
        ("float_age", "step"),
        ("negative_age", "invalid selected age"),
        ("age_bound", "exceeds its bound"),
        ("zero_age_nonzero_state", "requires zero moments"),
        ("budget_short", "exact reserved"),
        ("budget_slack", "exact reserved"),
    ],
)
def test_proposal_rejects_bad_complete_states_without_mutation(proposal, change, error):
    matrices, ranks, states, kwargs = proposal
    a = states["a"]
    if change == "rank_extra":
        ranks["alias"] = 2
    elif change == "rank_bounds":
        ranks["a"] = 3
    elif change == "state_missing":
        states.pop("b")
    elif change == "basis_shape":
        states["a"] = replace(a, basis=torch.eye(2))
    elif change == "basis_rank":
        states["a"] = replace(a, basis=own_basis(torch.eye(3)[:, :1]))
    elif change == "basis_alias":
        states["b"] = replace(states["b"], basis=a.basis.detach())
    elif change == "parent_storage":
        bigger = torch.cat((a.basis, a.basis))
        states["a"] = replace(a, basis=bigger[:3].detach())
    elif change == "first_shape":
        states["a"] = replace(a, exp_avg=torch.zeros(2, 3))
    elif change == "first_nonfinite":
        states["a"] = replace(a, exp_avg=torch.full((2, 2), math.inf))
    elif change == "moment_alias":
        states["b"] = replace(states["b"], exp_avg=a.exp_avg)
    elif change == "negative_second":
        states["a"] = replace(a, exp_avg_sq=-torch.ones(2))
    elif change == "float_age":
        states["a"] = replace(a, step=torch.zeros(()))
    elif change == "negative_age":
        a.step.fill_(-1)
    elif change == "age_bound":
        a.step.fill_(5)
    elif change == "zero_age_nonzero_state":
        a.exp_avg.fill_(1)
    else:
        kwargs["budget_bytes"] += -1 if change == "budget_short" else 1
    before = [
        (tensor, tensor.clone())
        for state in states.values()
        for tensor in vars(state).values()
    ]
    with pytest.raises(ValueError, match=error):
        validate_proposal(matrices.values(), ranks, states, **kwargs)
    for tensor, snapshot in before:
        torch.testing.assert_close(tensor, snapshot, atol=0, rtol=0)
