# Task 022 · Dynamic optimizer-state allocation design

**Status** · Design for independent review. The first prototype would use
column-isotropic projected AdamW with the existing first-order residual and
common AdamW. It would reallocate ranks and refit left bases at fixed
training boundaries. Every changed basis would start fresh selected moments.
The source, package and v0.1.0 release remain at the inspected baseline.
The companion protocol specifies the experiment and advancement gates.
[Evaluation protocol](task022_dynamic_evaluation_protocol.md)

## Source architecture

| Existing component | Extension point and constraint |
| --- | --- |
| [Fixed optimizers](../reprocore/optim/fixed_subspace.py) | The wrappers clone the supplied bases, identify canonical trainable names and reject duplicate tied aliases. They allocate selected state eagerly and use one lazy CPU AdamW group with `foreach=False` for common parameters. Reuse AdamW options, state validation and storage accounting. Keep the fixed constructors, state versions 1 and 2, and exact saved-basis requirement intact. |
| [Gradient extraction](../reprocore/analysis/gradients.py), [selectors](../reprocore/analysis/predictive.py), [SVD](../reprocore/analysis/subspace.py) | Use `projection_weights` and `extract_gradients`. The latter uses eval mode, private buffer copies and `autograd.grad`. Each call produces a detached, unclipped minibatch gradient without writing `.grad`. Reuse the reduced-SVD, principal-midpoint and pooled-energy routines, including their rank and cutoff status checks. Keep the new scoring inputs separate from historical predictive-study runners. |
| [Study runner](../reprocore/optim/strong_baselines_study.py), [trainer](../reprocore/training/trainer.py), [settings](../reprocore/training/config.py) | Task 018 indexes a presampled batch list by continuation step and explicitly calls the trainer's batch loss, gradient checks and clipping, and token-weighted evaluation. Follow that runner pattern in a separate dynamic study. Generic `train` reads `optimizer.param_groups` and invokes its callback after validation. The projected wrappers lack `param_groups`, and their refresh belongs after the update and before validation/checkpoint. Reuse `TrainingConfig` for existing settings and keep dynamic settings separately versioned. |
| [Study inputs](../reprocore/optim/strong_baselines_inputs.py), [document sampling](../reprocore/analysis/document_sampling.py), [corpus loader](../reprocore/data/wikitext.py) | Reuse immutable window indices, example hashes, the train/validation-only loader and the train-only draw pattern. Exclude all calibration indices before generating continuation batches. Lock new plans and warm starts independently of the historical Task 018 archive. |
| [Strong controls](../reprocore/optim/strong_baselines_optim.py) | Reuse `ResidualTailOnly` and `FullGradientFirstOrder` unchanged. For random refreshes use the same Gaussian CPU FP64 QR and sign convention as the frozen random baseline, with a separate key that includes the refresh index. |
| [Study snapshots](../reprocore/optim/checkpoint.py), [training checkpoints](../reprocore/training/checkpoint.py) | The fixed pilot uses `reprocore.fixed_subspace_pilot.v1`, SHA-256, atomic no-overwrite publication and matching frozen basis values. The separate general training format v1 stores sampler state and a validation generator. Reuse the global RNG codec and hash/checkpoint patterns. Use a new dynamic envelope with explicit schedule position and load its bases from the snapshot. |

Existing tests cover reference updates, tied weights, exact storage,
absent versus zero gradients, schema boundaries, gradient isolation,
SVD degeneracy, prescheduled batch replay and checkpoint rejection. Task 018
also verified exact local replay for six fixed/control variants. Its
diagnostics assume fixed ranks and equate optimizer age with completed
updates for dense gradients. A dynamic runner needs separate age and
schedule checks. [Optimizer tests](../tests/test_fixed_subspace.py)
[Column-isotropic tests](../tests/test_column_isotropic_optimizer.py)
[Gradient and selector tests](../tests/test_predictive.py)
[Strong-baseline tests](../tests/test_strong_baselines.py)
[Training checkpoint tests](../tests/test_checkpoint.py)
[Historical release audit](task021_release_candidate.md)

## State and global byte budget

Let `S` be the same 12 canonical Q, K, V, attention output, MLP up and MLP
down projection weights across the two blocks. For each matrix `i`, let
`W_i` be `m_i × n_i`, `r_i` be its current rank, `U_i` its orthonormal
left basis and `u_i(k)` its training-derived utility for rank `k`.
Initially `r_i=4`, with `2 ≤ r_i ≤ 7` and candidate SVD rank 8. General
configuration validation requires the upper rank to fit the candidate SVD
and the lower rank to be positive. The tied output embedding stays common
and is counted once. Selection, state precision and the within-rank update
equations follow the fixed column-isotropic study. [Historical optimizer API](optimizer_api.md)

Each ordinary update projects the clipped gradient as `H = U_i^T G_i`.
The first EMA uses `H` and the column-isotropic second EMA uses the mean
of `H²` over its rank dimension. Lift the bias-corrected, column-scaled
first moment through `U_i`, add `tail_scale * (G_i - U_i H)` and apply
decoupled decay to the entire weight. The projected path with a nonzero
tail uses three rank-dependent matrix multiplies, each with leading work
on the order of `m_i n_i r_i`. Equal byte sums can therefore yield
different update costs.

| Category | Persistent bytes | Scope |
| --- | ---: | --- |
| Current contiguous FP32 basis `U_i` | `4 m_i r_i` | Count backing storage. Copy rank slices so they own only their active storage. |
| FP32 projected first moment `M_i` | `4 n_i r_i` | Shape `(r_i,n_i)`. |
| FP32 column-isotropic second moment `s_i` | `4 n_i` | Shape `(n_i,)`. Coordinatewise would cost `4 n_i r_i` and is outside the prototype. |
| Selected Adam age `t_i`, scalar int64 | 8 | One counter for the two moments under the default reset policy. |
| Common AdamW | `C_live = Σ_{initialized j} (8 p_j + 4)` | `p_j` is the number of elements in each unique common FP32 parameter. Reserve `C_full` over all common parameters under the validated scalar-FP32 CPU AdamW schema. |
| Refresh staging and overlap diagnostics | 0 in steady state | Count old and staged storage concurrently at refresh. Include transport/diagnostic work tensors in the temporary inventory. |
| Calibration and scoring workspace | 0 in steady state | Detached A/B/C gradients, one active graph, SVD/QR, candidate bases and rank-search tables. Release references after the event. |
| Run metadata, RNG encoding and logs | Measured separately | The budget covers persistent optimizer tensors. Store the cursor and keys as scalar metadata, with no retained gradient, score tensor or candidate cache. Account for checkpoint size and Python overhead separately. |

With per-rank cost `c_i = 4(m_i+n_i)`, require

```text
P_reserved(r) = C_full + Σ_i (4 n_i + 8 + c_i r_i) ≤ B
P_live(r)     = C_live + Σ_i (4 n_i + 8 + c_i r_i) ≤ P_reserved(r)
```

For the historical tiny Transformer, there are eight 64×64 matrices and
four MLP matrices split between 128×64 and 64×128. The incremental costs
are 512 and 768 bytes, respectively. Here `C_full=176,736`, the sum of
selected second moments and ages is 3,680 bytes, and the rank-4 variable
part is 28,672 bytes. Set `B=209,088` bytes. The matched adaptive arms
must fill this exact budget when accounting for the common reserve.
They own 32,352 live selected bytes at step zero and reach 209,088 bytes
when all common parameters have received gradients. A parameter that has
never received a gradient leaves unused live bytes in the reserved common
allocation. This reserve keeps the selected allocation independent of
lazy common initialization. Full AdamW's historical storage was 701,072
bytes. The proposed budget is a calculation from the tensor layout.
[Historical storage records](evidence/optimizer_memory_comparison.csv)

Measure actual storage by name, purpose and dtype at construction, after
the first update, on both sides of every refresh and at the endpoint.
Independent ownership for basis and moments is an invariant. Reconcile
formula, live ledger and common reserve. The budget excludes weights,
training gradients, activations, scratch buffers, RSS and checkpoint
serialization. Report those costs separately.

## Allocation designs and first implementation

| Design | What changes at scheduled boundaries | Rationale and limitation |
| --- | --- | --- |
| A. Static ranks and bases | Fit rank-4 bases once at the initial model, then freeze. | Existing scientific anchor and the fallback if refresh adds cost without a loss benefit. |
| B. Rank changes with a fixed direction catalog | Score prefixes of a fixed per-matrix catalog at the same prescheduled boundaries. Enable rank growth by retaining or reconstructing inactive directions. | Isolates rank changes with an unchanged ordered catalog. A resident rank-7 catalog costs 25,088 bytes, and even rank-2 moments yield 212,672 total bytes under the proposed layout. A catalog variant needs an explicitly priced budget or reconstruction with measured fetch/recompute cost. |
| C. Rank changes and basis refits | Fit new candidate bases at each prescheduled boundary, score them, allocate the exact byte budget and transactionally install the chosen states. | Uses only active bases between events. A separate rank-4 refit arm controls for periodic replacement and reset under a fixed allocation. |

Implement C with A and the rank-4 refit control. All changes share one
boundary transaction, and the study can compare reallocating with refreshing
at fixed ranks. Defer the catalog variant and alternative transport until
the cost or attribution warrants them. Related gradient-projection research
motivates measuring memory and update quality separately. Its results
cover a different optimizer and training setting. [GaLore, Zhao et al.](https://proceedings.mlr.press/v235/zhao24s.html)

### Training-derived utility

At each event, fit candidates on official-training minibatches A and B.
For reproducibility, use the existing top-eight left subspaces and
principal midpoints at each supported rank. For pooled energy, use the
top left directions of the columnwise concatenation `[G_A, G_B]`. Both
learned selectors score each offered rank on a separate official-training
minibatch C from the same model state. Let

```text
u_i(k) = ||U_i(k)^T G_i,C||_F² / ||G_i,C||_F²
q_i(k) = floor(1,000,000 * clamp(u_i(k), 0, 1) + 0.5)
```

Compute the ratio in FP64 after converting the detached FP32 values and
scaling each scoring gradient by its maximum absolute entry. Each matrix
has equal utility weight and each alternative is priced by its bytes.
This adapts the repository's held-out projected-energy measure and
reproducibility-based fitting. Three minibatches give a noisy proxy.
Per-matrix normalization can overvalue matrices with small gradient norms.
Since C chooses ranks, its reported capture is an in-sample allocation
diagnostic. Candidate principal cosines, per-matrix norms and rank
changes are recorded for interpretation. Optimize each offered rank
directly, since validity gaps and independent basis construction can
make marginal utility unsuitable for greedy allocation.
[Historical predictive methods](../reprocore/analysis/predictive.py)
[Prior evidence and limitations](task017_research_assessment.md)

At step zero, all projected arms and the residual control share the
reproducibility rank-4 bases fit on A/B. Extract C at the shared event
for capture diagnostics without changing rank. An invalid initial basis
blocks the affected seed's dependent arms. At later events, use the
following admissibility rules.

- Reject a candidate when the existing selector returns a rank/cutoff
  failure or the candidate fails the orthogonality gate. Use the valid refit
  at the current rank when available. Otherwise keep the current live
  basis as that rank's candidate and score it on C. Exclude unsupported
  alternative ranks. For a zero C gradient, offer only the current rank
  with the exact live basis and utility zero. Record why each option was
  absent or retained.
- Random rank vectors come from counting exact-budget completions by
  suffix and sampling uniformly from them using ascending rank intervals
  and a keyed unbiased integer draw. Use a new sign-canonicalized
  Gaussian QR basis at the selected rank for each matrix. Rank and basis
  streams use different keys and are independent of gradient values.
  The random arms extract the same three calibration batches and log
  gradient norms and candidate C capture for parity, without using them
  to select ranks or bases.
- A missing or nonfinite extracted gradient or nonfinite score is a run
  failure. A solver error in a required decomposition or QR (including
  error statuses caught by the selector), RNG failure or transaction
  failure also stops the run at its last valid checkpoint. A normal
  selector degeneracy with a valid fallback consumes the refresh opportunity. Archive
  fallbacks and failed arms without redrawing based on the outcome.

### Deterministic rank search

Choose one offered rank per matrix to maximize `Σ_i q_i(r_i)` subject to
the exact planned byte fill. Use a multiple-choice knapsack in canonical
lexicographic parameter-name order. Use the greatest common divisor of
incremental costs as the unit (256 bytes here). With 112 rank-dependent
units, the learned search visits at most `12 × 113 × 6` rank transitions.
Use integer utility and byte arithmetic. When scores tie, prefer fewer
rank changes from the current allocation, then the lexicographically
smallest rank vector. Lexicographic ordering of the canonical rank
vector specifies both learned ties and the random enumeration. A generic
upper-bound solver can select the best feasible state within the budget.
The matched experiment requires exact fill and checks feasibility before
constructing an arm. Keeping the live rank as an option guarantees
exact-fill feasibility after initialization.

## State transport and Adam age

For orthonormal bases define `Q = U_new^T U_old` and `P_U = U U^T`.
The lifted old first moment is `L_old = U_old M_old`. Solving least squares
for the closest representable first moment gives

```text
M_transport = Q M_old
U_new M_transport = P_new L_old
L_old - U_new M_transport = (I - P_new) L_old
```

For equal spans, `Q` is square orthogonal. The historical EMA in the new
coordinates is exactly `Q M_old` and its lifted norm is preserved in real
arithmetic. If the new span is contained in the old one, the lifted result
discards the removed directions but still equals the new projection of
the full historical-gradient EMA. If the old span is contained in the
new one, the formula preserves the old lifted moment and supplies no
history for new directions. For general replacement it loses any
unrepresented old component and cannot recover the old residual history
in the new span. Overlap alone does not resolve either missing history
or the unknown gradient covariance.

For each column `j`, the second-moment EMA input is
`||U^T G[:,j]||² / r`. A same-span, equal-rank orthogonal coordinate change
preserves this input for every gradient in real arithmetic. A change in
span can change the numerator, and a change in rank changes the
normalization. The single stored scalar generally cannot reconstruct the
new EMA, even under containment. For example, two rank-2 coordinate
histories (1,0) and (0,1) have the same mean square, but restricting to the
first coordinate gives different second moments. Coordinatewise EMAs
store the diagonal of the gradient outer-product EMA. For a general
rotation the transformed diagonal depends on unobserved cross terms.
A verified signed permutation only reorders that diagonal and is a
special case. Coordinatewise rotation is outside the prototype.

| Transition | Mathematical option | Prototype action |
| --- | --- | --- |
| Identical stored FP32 bytes and rank | Preserve basis, moments and age exactly. | Reuse the same live state and perform no arithmetic on it. |
| Certified same span, equal rank, rotated coordinates | Transport the first moment and retain isotropic second moment and age under equivalent real-arithmetic history. | Reset on changed basis bytes. Measure overlap and evaluate the compatible-state primitive in fixtures. |
| Growth, including nested growth | Preserve the known old first moment as a partial history. Second-moment history is unresolved. | Reset both moments and age. |
| Shrinkage, including nested shrinkage | Project the first moment. Second-moment history is unresolved. | Reset both moments and age. |
| Replaced or nearly overlapping spans | First-moment projection is approximate history. Near-overlap diagnostics quantify the dropped component. | Reset both moments and age, regardless of overlap. |

Under the default full reset, set `M,s,t_i` to zero and leave weights
and common state untouched. The first subsequent present gradient uses
age 1 for both corrections. A missing gradient skips moment updates,
the age increment and weight decay. A present zero gradient still
advances age, applies EMA decay and applies decoupled weight decay.
A refresh is a separate state transition regardless of whether the
preceding optimizer update had a gradient for this parameter. The
study treats unexpected missing training gradients as invalid while the
optimizer preserves these semantics for unit fixtures. A future
transport-first/reset-second arm would keep first age `t_M`, zero
second age `t_s`, and correct each EMA using its own age. Age `t_M`
would refer to retained history, with an approximate initialization when
the span changes. It would require a separate state policy and account
for an extra int64 counter per matrix. The first retained-momentum
update can be large with a fresh, small denominator, so test stability
separately before using that policy in a study.

Require finite, dense, contiguous CPU FP32 basis storage after proposal
and restore, with `max_abs(U^T U - I) ≤ 1e-5` computed in FP64. Measure
Gram errors, principal cosines, directional containment residuals
`||(I-P_new)U_old||_F` and the reverse, and retained first-moment norm
fraction (undefined for a zero old moment). These diagnostics do not
authorize scalar retention. On bounded exact and FP64 fixtures verify
same-span lift and second-moment equivalence, projection identity,
nonexpansion and orthogonality of the discarded residual. Use a
`1e-12` absolute/relative tolerance for small bounded FP64 fixtures and
`1e-5` for analogous FP32 diagnostic comparisons with well-scaled inputs.
Check no-change state, reset zeros and matching frozen-path replay
exactly. Task 015 passed its FP32 loss gates and failed its strict FP32
parameter-distance gates across orientations. Real-arithmetic equivalence
and exact replay of the same numerical path are different tests.
[Task 015](task015_column_isotropic_optimizer.md)
[PyTorch numerical accuracy](https://docs.pytorch.org/docs/2.15/notes/numerical_accuracy.html)

## Refresh transaction

Initial calibration is at continuation step 0. Later refreshes occur
after completed optimizer updates 20, 40 and 60, before evaluation and
checkpoint publication. The next update uses the new state. Step 80
has evaluation only. The runner owns the logical boundary and allows
one refresh outcome per scheduled step.

```text
use frozen training batch[step - 1], clear gradients, then run backward
validate and clip training gradients, then run the optimizer update
if step is a refresh boundary:
    clear completed training gradients
    extract calibration A, B, C on this arm's current weights
    produce candidate bases and scores, then choose the rank vector
    stage candidate state and validate shapes, ownership, budget and finiteness
    compute refresh diagnostics and atomically replace the selected mapping
    advance refresh cursor and record the outcome
release temporary references and evaluate if scheduled
seal the step's metrics prefix and publish any scheduled checkpoint
```

Extraction uses sequential standalone next-token forward/backward graphs
in eval mode with autograd enabled and autocast disabled. It writes
neither accumulated gradients nor optimizer state. Preserve module modes
and keep model weights and buffers unchanged. There is one minibatch per
training update and no training gradient accumulation. Calibration is
unclipped. Regular updates use the existing global-norm clipping at 1.0.
Normalize C by its own energy for scoring, and log gradient norms. Use a
separate frozen sampling plan and local random generators for calibration
and random selection. Check that extraction and selection leave all
training RNGs and the batch cursor unchanged. Details of sampling and
evaluation are in the companion protocol.
[Evaluation protocol](task022_dynamic_evaluation_protocol.md)

Stage and validate the complete candidate mapping before replacing any
live selected state. The runner and optimizer are single-threaded at the
boundary and reject a repeated refresh index or an unexpected step. Failed
staging leaves the old mapping and cursor untouched. A fatal event after a
training update yields no checkpoint for that incomplete boundary. Recovery
starts from the last sealed snapshot in a fresh arm. Metrics beyond that
snapshot are retained as failed-attempt artifacts. Prevalidate training
gradients before either update path and check resulting finiteness before
a boundary can be sealed.

Three selected FP32 gradient bundles occupy 786,432 bytes on the named
model. Six distinct candidate bases per matrix for ranks 2–7, if retained
for one learned selector, require at most 96,768 bytes of independently
owned FP32 basis values. Run the selector/linalg work one matrix at a
time. Temporary usage also includes the current autograd graph,
logits, SVD inputs/factors and library workspace, FP64 score/diagnostic
conversions, and up to two selected states (64,704 bytes when both fill
the rank budget). Avoid retention of whole candidate families across
events and limit live graph count to one. These are tensor estimates.
The experiment measures process peak and per-phase costs before making
a feasibility claim about total memory.

## Dynamic checkpoint v1 and replay

Use a separate envelope `reprocore.dynamic_allocation.v1` and nested
`reprocore.dynamic_column_isotropic.v1` optimizer payload. Construct a fresh
model and a dynamic optimizer from the saved current bases once validated.
Keep the fixed pilot and general training checkpoint formats intact.

| Field group | Required contents |
| --- | --- |
| Identity and provenance | Run ID, arm and seed, allocator/scorer versions, canonical partition and aliases, model/data/training config, budget and bounds, scoring precision/quantization and fallbacks, moment policy, refresh/evaluation schedules, code fingerprint and CPU runtime manifest. Include hashes of warm start, train/validation corpus manifests, batch and calibration plans, and protocol. |
| Model and optimizer | Strict model state including buffers and tied values. For each canonical selected name, save rank, current contiguous basis, `exp_avg`, `exp_avg_sq` and int64 Adam age. Save common CPU AdamW state and group IDs/order. |
| Progress and durable history | Completed update (0–80), next frozen batch index (equal to completed update), next refresh cursor, ordered refresh outcomes and reset/unchanged markers (or a verified prefix sufficient to reconstruct them), last completed evaluation and deterministic metric-prefix hash. Store elapsed time separately for analysis. |
| RNG | Existing Python, NumPy and Torch CPU states via `capture_rng`. Include the fixed validation CPU generator state when using a loader. Save the keyed calibration/random scheme version, domain keys and cursor to reconstruct event streams. Persist a local generator state explicitly if a future implementation makes it mutable across events. |

Serialize primitives and tensors with restricted CPU
`torch.load(..., weights_only=True)` on restore. Publish via a flushed,
fsynced temp file in the same directory and a no-overwrite atomic link.
Commit the step record through an atomic manifest entry only after
snapshot hashing and metric-prefix sealing. A crash can leave an
unreferenced checkpoint or an unsealed metrics suffix. Resume from the
last complete manifest entry and keep failed or orphaned artifacts for
audit. Verify a trusted recorded SHA-256 before and after loading. Use
tensor value hashes for bases and exact replay, as well as a shape/dtype
and ownership inventory. Keep one isolated run directory per arm and
resume branches in separate directories.

Check strict schemas/types, canonical ordered parameter names and common
group IDs/options, exact config and environment identity, model shapes
and dtypes, tied aliases, finite values, nonnegative second moments, scalar
integer ages and budget. Selected age is bounded by updates since the
last recorded reset, and must be zero with zero moments at a reset or
initial boundary. For common state use the fixed CPU AdamW validator and
check that steps do not exceed completed updates. In dense study runs,
verify expected ages against reset boundaries and check common steps
equal completed updates after initialization. Validate the refresh cursor
and evaluated-step prefix against the completed boundary, schedule and
recorded statuses. Restore RNG only after fresh construction and validation.
On failure discard the staged objects and leave the caller's RNG intact.
Clear gradients at restore. Reconstruct data order by indexing the frozen
batch list, without iterating through the skipped prefix. Step-0 and
final snapshots are valid boundary states. The frozen horizon ends at
step 80.

Require exact matches across independent process interruption/restart for
dtype, shape and logical tensor bytes, RNG states, calibration and batch
indices, ranks, basis hashes, refresh statuses, optimizer ages, and
deterministic numerical metrics. Compare loaded values rather than
serialized file bytes. Compare numerical histories without timing and RSS.
Exercise interruption at step 0, immediately before, at and after a
refresh, and at later refreshes. Verify that an already committed refresh
does not repeat, a pending one is performed once, and an injected
transaction failure replays correctly from the preceding valid prefix.
Keep stochastic replay claims on the pinned macOS arm64 CPU environment
with matched Python, PyTorch, numerical libraries and thread settings.
[PyTorch reproducibility guidance](https://docs.pytorch.org/docs/2.15/notes/randomness.html)
