# Task 024 · Dynamic optimizer and checkpoint recovery

Task 024 integrates the Task 023 byte ledger, allocator and transition
primitives with the fixed column-isotropic AdamW update. The exercised
training data are generated next-token batches. The scientific procedure
and analysis requirements remain those of Task 022.
[Design](task022_dynamic_allocation_design.md) ·
[Evaluation protocol](task022_dynamic_evaluation_protocol.md) ·
[Allocation primitives](task023_dynamic_allocation_primitives.md)

## Optimizer API

Construct `DynamicColumnIsotropicProjectedAdamW(model, matrices, bases,
settings, budget_bytes=..., tail_scale=..., refresh_steps=...)` from a
model, one canonical `MatrixSpec` per selected matrix, and a complete
initial basis mapping. Each specification contains the matrix dimensions
and inclusive rank bounds. Initial basis shapes determine the ranks. The
constructor copies basis slices into detached, contiguous, exactly sized
storage. The Task 023 partition counts each tied parameter once, rejects
duplicate selections and requires canonical names in the dynamic specs.
Distinct trainable parameters with overlapping backing storage are
rejected. The allocation and its diagnostics use lexicographic selected
names. Selected updates and the common AdamW group follow the model's
parameter enumeration, matching the fixed optimizer.

| Interface | Behavior |
| --- | --- |
| `step()`, `zero_grad(set_to_none=True)` | Update using the gradients supplied by the caller. Clear gradients explicitly at the refresh boundary. |
| `ranks`, `bases`, `matrices` | Inspect current ranks, independent active-basis copies and the configured matrix specs. |
| `completed_updates`, `refresh_steps`, `refresh_cursor`, `next_refresh_step`, `refresh_history` | Inspect the mirrored update count and scheduled-event prefix. The history contains scalar diagnostics and hashes. |
| `refresh(completed_step, ranks, bases, diagnostics=None)` | Install a complete canonical rank and owned-basis proposal at the pending boundary. Return a copy of the committed event record. |
| `memory()` | Reconcile formula and actual backing storage by parameter, dtype and purpose. |
| `state_dict()`, `load_state_dict(state)` | Export an independent optimizer snapshot or stage and install a compatible one, including changed current ranks. Use the dynamic checkpoint layer for model, metrics, input identity and RNG recovery. |

[Dynamic optimizer](../reprocore/optim/dynamic_subspace.py)

## Numerical update and byte ledger

The optimizer consumes dense finite CPU FP32 gradients. The runner
checks gradient presence and applies the existing global norm clipping
before the update. The optimizer validates gradients for both partitions
before stepping either. It reuses the fixed direction routine: project
with `H = U.T @ G`, update the first EMA with `lerp_`, update the column
second EMA with the mean of `H.square()` over the rank dimension, then
increment the selected int64 age. The denominator is
`sqrt(s) / sqrt(1 - beta2**t) + eps`. The lifted bias-corrected first
moment is combined with the scaled `addmm` residual `G - U @ H`. Weight
decay multiplies the entire selected weight before the direction is added.
Common weights use the existing settings and a lazy CPU AdamW group with
`foreach=False`. A missing gradient skips weight decay, both EMAs and
age. A present zero gradient advances age and follows ordinary decay and
EMA behavior.

| Persistent storage | Per parameter | Canonical rank-4 bytes |
| --- | --- | ---: |
| Selected fixed | FP32 second moment `4n` and int64 age `8` | 3,680 |
| Selected rank-dependent | FP32 basis and first moment `4(m+n)r` | 28,672 |
| Selected total | Fixed and rank-dependent | 32,352 |
| Common reserved | `8p + 4` per unique common parameter with `p` elements | 176,736 |
| Total reserved | Selected total and common reserve | 209,088 |

The canonical model starts with 32,352 live optimizer tensor bytes and
reaches 209,088 after all common parameters initialize. Other layouts
supply their own exact budget. The report distinguishes selected storage,
common live and reserve, total live and total reserve. The budget covers
persistent optimizer tensors. Refresh records include additional selected
bytes allocated during staging. Add these to the old selected bytes for
the old/staged overlap. Candidate diagnostics include selected calibration
gradient bytes and owned candidate basis bytes. Graphs, calibration
matrices, SVD/QR scratch, serialization, model state, training gradients
and Python overhead contribute separately to peak process memory. The
persistent byte ledger establishes optimizer storage, and total training
memory depends on those other costs.

## Refresh and calibration

On the canonical schedule, fit shared startup bases at step 0, refresh
after updates 20, 40 and 60, and evaluate at 0, 20, 40, 60 and 80.
`DynamicRunner` indexes the frozen training list by completed update
count. It runs forward/backward, validates and clips gradients, updates
weights, clears gradients, refreshes if scheduled, evaluates if scheduled,
and seals any requested checkpoint. The optimizer mirrors the completed
update count and blocks another update while a refresh is pending.

A refresh validates coverage, bounds, Gram error, dtype and ownership,
then prepares the complete replacement mapping. Rank and logical FP32
basis bytes determine the action. Matching bytes, including signed zeros,
preserve the existing tensor objects and age. Every changed representation
or rank resets both moments and the one shared age, including a same-span
rotation. The next present gradient uses age 1. Model weights and common
AdamW are outside the replacement. Checks before the swap cover every
proposed tensor and the exact reserve. The history records old/new rank,
basis SHA-256, Gram errors, principal cosines, both directional span
residuals, the hypothetical retained history norm, ages, action and
storage. Old or unchosen tensors have no persistent optimizer references.

The transaction assumes a single thread operating on the model, optimizer
and runner. The activity guard rejects reentrant steps and refreshes.
Caller-supplied selectors and evaluation callbacks are trusted code.
A failed staging operation leaves the selected mapping and refresh
cursor intact. A failure after a model update, or an arithmetic failure
during an update, invalidates that attempt. Recover from a preceding
sealed snapshot into fresh objects. Switching selected moments cannot
roll back model updates or common AdamW.

`FrozenBatches` owns the ordered training, calibration and validation
inputs and verifies their tensor hashes against `RunSpec`. The built-in
selector receives just that step's A/B/C training triplet.
`extract_training_triplet` uses the existing eval-mode extraction,
private buffer copies and sequential `autograd.grad` graphs. The caller's
Python, NumPy and Torch CPU RNGs and each module's mode are restored on
success or exception. Detached calibration gradients leave existing
`.grad` objects alone and use their unclipped values.

`fit_initial_bases` and `choose_training_bases` reuse the
principal-midpoint and pooled-gradient SVD selectors. A/B fit directions.
C is converted from detached FP32 to FP64 and scaled by its maximum
absolute entry. Capture is `||U.T @ C||² / ||C||²` in FP64. Task 023
clamps this ratio, quantizes with half-up rounding at 1,000,000 and
allocates the exact byte budget with the frozen tie policy. A degenerate
alternative is ineligible. A failing current-rank fit falls back to the
live basis, and zero C offers just that identical live basis with utility
zero at a learned refresh. An invalid initial required basis, malformed
gradient or required linalg failure ends the attempt. The refit selector
offers only the incumbent rank. Random arms use Task 023's exact
uniform draw and CPU FP64 Gaussian QR with canonical signs, independent
rank and basis keys under `task022/v1`, and A/B/C parity diagnostics.
[Candidate adapter](../reprocore/optim/dynamic_candidates.py) ·
[Runner](../reprocore/optim/dynamic_runner.py)

## Checkpoint, restore and failure handling

The envelope is `reprocore.dynamic_allocation.v1`. Its optimizer payload
uses `reprocore.dynamic_column_isotropic.v1` and records the common state
layout as `reprocore.cpu_adamw.fp32.v1`. The envelope contains strict
named model values, persistent and nonpersistent buffers, tied
parameter/buffer aliases and module modes. It includes the current
selected basis, rank, moments and age, canonical AdamW groups and
initialized moments/steps, configuration and budget. It captures the
global CPU RNG state with the repository codec and the private validation
generator when configured. The provenance carries actual input and
protocol hashes, model/training configuration, stream/policy IDs, code
fingerprint and CPU runtime identity.

The next frozen batch index equals the completed update count. The
next refresh cursor counts committed refreshes, with the ordered prefix
validated against the schedule, initial basis hashes, chained outcome
hashes, actions and ages. The snapshot also seals the last evaluated
step and canonical SHA-256 of the complete deterministic metric prefix.
Timing and RSS are outside that prefix.

`publish_checkpoint` serializes into a same-directory temporary file,
flushes and fsyncs, computes SHA-256, atomically links the snapshot to
its final name, verifies the digest and syncs the directory where
supported. A separate immutable `reprocore.dynamic_boundary.v1` manifest
entry links the checkpoint digest to its metric-prefix digest and step.
Only a manifest-backed checkpoint is a recovery point.
`latest_manifest` finds the newest committed entry and ignores bare
snapshots. A corrupt manifest or committed snapshot is an explicit
restore error. Publication retains orphaned files and failed temporaries.
Use a new output directory for a recovery branch. If termination occurs
after a manifest link, the observed manifest and its verified contents
determine whether the boundary is published.

`restore_checkpoint(manifest, spec, model_factory)` checks SHA-256
before and after restricted `torch.load(..., map_location="cpu",
weights_only=True)`. It validates provenance and runtime, model tensor
schema, finite values and tied values, parameter order, group options,
state ownership, ranks, Gram error, moments, bounds on ages and steps,
refresh history, RNG encodings and metrics/cursor consistency. Dense
runner snapshots require exact ages since each reset and a common step
matching the completed count. A factory must allocate a fresh model.
The optimizer is constructed using saved active bases and accepts their
current ranks with the saved moments after validation. The fresh objects
are returned with cleared gradients. Global RNG is restored at the end
of successful recovery and restored to its pre-call state on rejection.
The manifest digest is an integrity check against the recorded entry.
Run directories and expected provenance are trusted inputs.

Fault injection covers invalid/nonorthogonal proposals, rank and budget
errors, shared/oversized storage, nonfinite staged moments, staging and
pre-commit exceptions, candidate failure, failed serialization and
manifest publication. A failed runner writes a separate audit record
with phase, update/refresh cursors and pending or unsealed metrics.
Recovery from step 19 repeated the pending step-20 boundary once and
matched continuous execution through step 41. Checkpoint corruption
tests include truncation, file and metric digest mismatch, cross-schema
load, model/partition/tie mismatch, invalid optimizer state and AdamW
options, corrupted RNG state and invalid batch/refresh cursors. The fixed
checkpoint fixture still restores.
[Checkpoint implementation](../reprocore/optim/dynamic_checkpoint.py) ·
[Checkpoint tests](../tests/test_dynamic_checkpoint.py)

## Synthetic CPU evidence

The synthetic Transformer uses dropout and a separate validation
generator to exercise RNG replay. Step 20 changes the six-matrix rank
vector from `(2,2,2,2,2,2)` to `(2,3,1,2,1,3)` in canonical order.
Step 40 keeps those ranks and refits all six bases. Step 60 supplies a
true zero C gradient on a marked training-only synthetic batch and
preserves all six states. The exact reserve is 4,424 B throughout, with
1,168 B of selected storage. An all-reset event stages 1,168 additional
selected bytes and the preserve event stages zero. Evaluation occurs
after installation and before each scheduled checkpoint.

Separate processes reproduced the final checkpoint's logical values
from steps 0, 19, 20, 21, 39, 40, 41, 60 and 80. Step 19 exercises the
update and pending refresh. The sealed step-20 checkpoint exercises
recovery immediately before update 21 and skips refresh 20. Tests
compare logical tensor bytes, model buffers and aliases, current bases,
optimizer tensors and ages, refresh history, RNG and validation stream,
cursor and the entire deterministic metric prefix. The fixture uses
two intra-op threads, one inter-op thread and deterministic algorithms.
Replay claims apply to the verified macOS arm64 CPU stack with identical
inputs, algorithms, runtime settings and code. FP32 linalg decisions
near cutoffs and different numerical libraries or runtime settings can
change exact results.

The no-refresh test exactly matches the fixed implementation across
seven updates at each of tail scales 0, 0.37 and 1, with externally clipped
gradients, absent and present-zero gradients, bias correction, decoupled
weight decay, both optimizer paths and a dynamic optimizer state
round-trip. It compares model weights, both moments and ages.

Run the workload and restart audit without downloads.

```sh
smoke_dir=$(mktemp -d /tmp/reprocore-task024-smoke.XXXXXX)
PYTHONPATH="$PWD" .venv/bin/python tests/dynamic_fixture.py "$smoke_dir/continuous"
PYTHONPATH="$PWD" .venv/bin/python tests/dynamic_fixture.py "$smoke_dir/recovered" --replay-from "$smoke_dir/continuous"
```

[Smoke fixture](../tests/dynamic_fixture.py) ·
[Replay tests](../tests/test_dynamic_runner.py) ·
[Optimizer tests](../tests/test_dynamic_subspace.py)

## Verification

The starting worktree was clean on `research/dynamic-allocation-v0.2`
at `6e6cda3`. HEAD stayed at that commit. Verification used macOS
27.2.1 arm64, Python 3.12.16, PyTorch 2.15.0 and NumPy 2.5.5.

| Command | Observed result |
| --- | --- |
| `PYTHONPATH="$PWD" .venv/bin/python -m pytest -q` | 542 passed, 1 sandbox skip in 94.56 s. |
| `PYTHONPATH="$PWD" .venv/bin/python -m pytest -q -rs 'tests/test_checkpoint.py::test_sampler_restores_across_epochs_without_advancing_model_rng[1]'` | 1 passed in 8.63 s with access to PyTorch's worker shared-memory helper. |
| `PYTHONPATH="$PWD" .venv/bin/python -m pytest -q tests/test_dynamic_subspace.py` | 29 passed in 2.24 s. |
| `PYTHONPATH="$PWD" .venv/bin/python -m pytest -q tests/test_dynamic_checkpoint.py` | 30 passed in 4.83 s. |
| `PYTHONPATH="$PWD" .venv/bin/python -m pytest -q tests/test_dynamic_runner.py` | 10 passed in 8.38 s. |
| `.venv/bin/python -m ruff check .` | Passed. |
| `.venv/bin/python -m ruff format --check .` | Passed for all 139 checked files. |
| `git diff --check`, `git status --short`, `git log -1 --oneline` | The diff check passed. The worktree contains only new Task 024 files, and HEAD is `6e6cda3`. |

All 474 baseline tests and 69 new tests passed across those invocations.
The smoke commands above measured 1.50 s and 229,130,240 bytes of peak
process RSS for the continuous run, including startup, training, refresh,
evaluation and publication. The separate restart process verified nine
endpoints in 2.64 s. The output directory used 1,340 KiB on disk. These
are fixture observations. The per-phase linalg workspace and the
isolated peak RSS for each scientific arm remain unmeasured.

## Task 025 handoff

The integration exposes frozen batches, independent calibration triplets,
shared startup fitting, training-only learned/refit and keyed random
proposals, the fixed evaluation callback boundary, explicit provenance,
resume from sealed snapshots, phase timings and memory samples. The nine
arms still require their frozen run matrix, verified train/validation
manifests, recorded disjoint sampling plans, shared warm starts,
seed-specific RNG states, matched comparator setup and evaluation,
resource preflight, isolated per-arm measurement, structured outcome
export and the designated real-data replay. Task 025 owns cohort execution
and quality comparisons. Task 024 establishes engineering behavior on
synthetic data. It provides no measured validation-loss advantage from
rank adaptation.
