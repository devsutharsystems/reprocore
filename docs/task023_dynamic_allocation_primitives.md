# Task 023 · Dynamic allocation primitives

The research module implements the byte ledger, rank search, and selected-state
boundary checks from the frozen Task 022 design. It uses CPU tensors for basis
and moment operations and Python integers for all byte, utility, and count
arithmetic. [Module](../reprocore/optim/dynamic_allocation.py) ·
[Task 022 design](task022_dynamic_allocation_design.md) ·
[Evaluation protocol](task022_dynamic_evaluation_protocol.md)

## Public interfaces

| Interface | Contract |
| --- | --- |
| `MatrixSpec`, `rank_byte_cost`, `selected_fixed_bytes`, `selected_matrix_bytes`, `common_parameter_bytes` | Specify canonical dimensions and inclusive rank bounds and price each state category. The general left-basis rank bound is the row dimension. The caller sets any tighter limit imposed by its candidate SVD. |
| `partition_trainable_parameters`, `account_state`, `StateBytes` | Resolve tied model names against the canonical PyTorch enumeration, then price a complete rank map and common element counts. Supply initialized common names to report live common bytes. The accounting inputs use canonical names. |
| `RankChoice`, `MatrixChoices`, `quantize_utility` | Supply finite sets of distinct rank choices and integer utilities in 0–1,000,000. Explicitly mark failed in-range choices ineligible or omit them. Malformed ranks are errors. The caller supplies an eligible current rank, using the approved live-basis fallback as needed. For a zero scoring gradient, explicitly offer that rank alone with utility zero. The quantizer accepts an already computed finite ratio. |
| `allocate_ranks`, `AllocationResult` | Return an ordered name-to-rank dictionary, reserved and selected byte totals, utility sum, changed-rank count, exact-fill flag, budget, and GCD cost unit. Exact fill is the default. |
| `count_exact_allocations`, `sample_exact_allocation`, `RankSample` | Count exact vectors or draw one using a local integer seed or a caller-owned `random.Random` instance. The sample reports the ordered ranks, reserved bytes, feasible count, and ticket. An unreachable budget has count zero and raises on sampling. |
| `validate_basis`, `own_basis` | Check the CPU FP32 basis contract and return the maximum FP64 Gram error. The copier returns fresh detached contiguous storage containing only the active values. |
| `basis_overlap`, `BasisOverlap`, `transport_first_moment` | Diagnose two CPU FP32 or FP64 bases and project the lifted first moment into new coordinates in FP64. |
| `classify_transition`, `TransitionKind`, `StateAction`, `TransitionDecision` | Classify unchanged, same-span representation change, rank growth, rank shrinkage, or span replacement. Compare the FP32 basis bits, including signed zeros, for the preserve decision. |
| `selected_update_required`, `new_reset_state`, `SelectedState`, `validate_proposal` | Gate ordinary updates on gradient presence, create reset state, and validate the complete proposed state at an exact reserved budget. |

## Byte ledger and rank search

For a selected matrix with shape `(m, n)` and rank `r`, the basis and first
moment cost `4(m+n)r`; the isotropic second moment and int64 age cost
`4n+8`. Each unique common parameter with `p` elements reserves `8p+4`
bytes. `StateBytes.reserved_bytes` adds the full common reserve to selected
state. `live_bytes` adds only initialized common state. Both allocators take
the full common reserve. The ledger excludes model parameters, gradients,
activations, refresh staging, calibration gradients, SVD/QR workspace,
serialized checkpoints, Python overhead, and process RSS.

For the historical layout, the 24 common parameters contain 22,080
elements and reserve **176,736 B**. The 12 selected matrices contribute
**3,680 B** fixed and **28,672 B** at rank 4, for **32,352 B** selected and
**209,088 B** reserved. The per-rank costs are 512 and 768 B, which give a
256 B cost unit and 112 available rank-dependent units.

The learned search keeps the best prefix at each reachable incremental
cost. The comparison key is `(-total_utility, changed_ranks, rank_vector)`
in canonical parameter-name order. Appending the same suffix preserves that
ordering. Exact mode reads the state at the required cost. Upper-bound mode
compares all feasible final costs using the same key. There is no remaining
spend tie because a given rank vector determines its cost.

The random search counts exact suffix completions by remaining cost.
A single unbiased `randrange(total)` draw picks an integer ticket. At
each matrix, ascending ranks partition the ticket interval according to
the suffix counts. This assigns one ticket to each feasible vector with
probability `1/total`. Utilities have no role in counting or traversal.
For the study, the caller supplies the seed derived from the first eight
SHA-256 bytes of the frozen UTF-8 `random_rank` key in unsigned big-endian
order. The `random_basis` key belongs to a distinct stream.

For `N` matrices, at most `A` eligible ranks per matrix, and `W`
incremental budget units, both programs visit at most `N(W+1)A` transitions.
The learned search stores two sparse cost layers. It uses at most
`O(N(W+1))` rank entries and up to `O(N²(W+1)A)` time including prefix
tuple copies and comparisons. The random search stores `O(N(W+1))` counts
and uses `O(N(W+1)A)` integer operations, with count arithmetic cost growing
with the number of bits. Unranking uses at most `NA` count lookups.

## Basis geometry and transition state

The FP32 active gate tests `max_abs(UᵀU-I) ≤ 1e-5` in FP64. Diagnostics
use FP64 QR representatives for the orthogonal projectors and principal
cosines so accepted Gram error does not distort span geometry. The two
directional residuals measure the original columns outside the other span.
Cosines above one are clipped only inside a dimension-scaled FP64 roundoff
bound. The same-span flag requires equal ranks and both residuals inside
a corresponding Frobenius roundoff bound. Rounding a same-span rotation to
FP32 can perturb its stored span sufficiently to fail that diagnostic.

Transport uses the stored coordinates directly. With `Q = U_newᵀ U_old`,
`M_new = Q M_old`, so lifting gives
`U_new M_new = U_new U_newᵀ (U_old M_old)`. For orthonormal columns this is
the orthogonal projection, the residual is perpendicular to the new span,
and the lifted norm cannot grow. The retained fraction is the ratio of
these lifted norms, with no value for zero old history. Accepted basis
roundoff can produce a ratio slightly above one. Bounded fixtures use
approximately `1e-12` for FP64 and `1e-5` for well-scaled FP32 inputs.
The Gram gate alone does not give a dimension-independent projection
error bound. Directions outside the old span have no recorded first-moment
history. A scalar column second moment also lacks the information needed
to reconstruct a changed-span or changed-rank history. A general rotation
of coordinatewise second moments additionally needs cross terms.

The preserve action reuses the existing basis, moments, and age when
the active rank and bytes match. Every change resets both moments and
the one int64 scalar age. A missing preceding gradient skips the usual
moment, age, and decay updates. A present zero gradient follows the usual
update and advances age. Refresh classification depends on the basis pair.
A reset leaves model weights and common state outside the selected-state
operation.

The proposal check verifies canonical coverage, data shapes and finiteness,
nonnegative second moments, nonnegative int64 ages and optional per-matrix
age bounds. Age zero requires zero moments. It rejects views, oversized
storage, and overlapping storage ranges across the supplied selected state.
Only copying can guarantee independence from aliases held outside the
proposal. Task 024 owns the live model partition, validated common AdamW
state, eligibility and fallback provenance, transactional installation,
cursor, checkpoint recovery, and exact locked-CPU replay.
