# Task 022 · Dynamic allocation evaluation protocol

**Status** · Proposed for independent review. Task 022 performs source
inspection and repository verification. Task 025 would produce the
scientific measurements after the allocator, optimizer and replay gates
pass. [Optimizer design](task022_dynamic_allocation_design.md)

## Hypotheses and historical context

At a fixed 209,088-byte optimizer tensor budget, periodic training-only
rank reallocation and basis refitting may improve continuation validation
loss relative to one fixed reproducibility-selected rank-4 allocation.
Compare with periodic rank-4 refitting to test whether the reallocation
adds value when both methods refresh. Compare with pooled and random
dynamic policies to test whether reproducibility-based selection adds
value. The reset rule is shared by all refreshing arms. Relative to the
fixed arm, the joint intervention includes refreshed directions,
redistributed state and new moment ages.

Task 018 measured 209,088 bytes of persistent optimizer tensors for all
projected adaptive selectors versus 701,072 bytes for restarted full AdamW.
At step 80, the historical reproducibility-minus-comparator validation
loss deltas were −0.003224 versus pooled energy, −0.005706 versus the
two-random-draw average and +0.063951 versus full AdamW, in nats/token.
AdamW led at both reported endpoints. Task 016 observed a smaller pooled
contrast with fresh seeds and a different schedule. Task 015 passed its
FP32 rotation loss gates and failed its parameter-distance gates.
Historical timing favored AdamW over the reproducibility arm, and isolated
per-method peak RSS was unavailable. The historical studies supported the
fixed-state baseline. This proposal tests a new hypothesis with its own
cohort and contrasts. [Research summary](research_summary.md)
[Task 015](task015_column_isotropic_optimizer.md)
[Task 016](task016_independent_seed_study.md)
[Task 018](task018_strong_baselines.md)
[Task 019](task019_tradeoff_and_release_readiness.md)
[Release audit](task020_release_audit.md)

## Cohort, locked data and schedule

| Setting | Proposed value |
| --- | --- |
| Model | Existing 87,616-parameter decoder Transformer, two blocks, width 64, four heads, MLP ratio 2, tied embedding/output, zero dropout, 257 byte-token IDs and context 64. CPU FP32, deterministic algorithms, 2 intra-op and 1 inter-op threads. Record Python, PyTorch, NumPy, macOS/architecture, linked numerical libraries and runtime flags. |
| Cohort | Four new model initialization seeds 260, 262, 264 and 266, using the same frozen data schedules for every seed. Each warm-start initialization is one independent seed observation conditional on this corpus and schedule. |
| Warm starts | 80 full AdamW updates per seed using the same model and optimizer settings as the continuation and a separate locked training batch list. Store one independently initialized model snapshot per seed and verify replay of a warm-start boundary. Use the step-80 model weights and buffers only to initialize each continuation arm. All arms restart optimizer state and use the same seed-specific initial model and training RNG state. |
| Continuation | 80 updates, batch size 8, zero loader workers, constant learning rate 0.003, decay 0.01, betas (0.9, 0.999), epsilon 1e-8, global norm clip 1.0, projected residual scale 1.0. One backward per update. |
| Data | Pinned WikiText-2 raw revision `b08601e04326c79dfdd32d625aee71d232d685c3`. Use the existing verified train/validation-only loader with the audited manifest, 64 capped articles per split and 2,048 bytes per article. Require verified inputs before execution. [Versioned model and data recipe](../configs/wikitext2_pilot.yaml) |
| Calibration | Step 0 initially, then after completed steps 20, 40 and 60. Three train-only batches A, B and C of eight windows each per event, or 24 windows and three gradient extractions per opportunity. The dynamic arms have nine continuation-time calibration backward passes plus the matched step-0 work. |
| Evaluation | At continuation steps 0, 20, 40, 60 and 80. Complete token-weighted validation loss in fixed order, batch size 8 and expected 119,040 target tokens each time. At a refresh boundary evaluate the model after the completed update and after state installation. Primary endpoint step 80, secondary step 40 and full trajectories. |

Before training, freeze four calibration triplets and both 80-update
training schedules. At each event draw 24 distinct train articles in
seeded order, one article-local window per article, first eight for A,
next eight for B, last eight for C. Screen for duplicate exact example
hashes or window indices within and across events, allowing article
reuse across events. Use `ArticleDataset.example_record` and retain
article IDs, ranges, indices, hashes and reject counts. For each event
use at most 1,024 data-only draw attempts with a local keyed stream.
Exhaustion blocks preflight. Exclude the union of calibration indices
from both training schedules. Sample 1,280 unique eligible train window
indices from sorted indices without replacement, the first 640 for warm
start and the next 640 for continuation. Group in draw order by eight.
The audited recipe had 1,984 train windows, leaving sufficient indices
after excluding 96 windows. Record any duplicated text or article
cross-role reuse that survives exact-window separation. Sampling from
distinct articles or windows can still yield correlated text.

Use root seed 270 for the sampling plan. Derive a private seed from the
first eight bytes of SHA-256 in unsigned big-endian order over the
UTF-8, pipe-delimited versioned key. Use
`task022/v1|270|calibration|completed_step` for each triplet and
`task022/v1|270|training_schedule` for the joint training draw, with
the step rendered in decimal. Both use local `random.Random` instances.
For the two dynamic random replicates use draw seeds 272 and 273 and keys
`task022/v1|random_rank|draw_seed|initialization_seed|completed_step`
and
`task022/v1|random_basis|draw_seed|initialization_seed|completed_step|parameter_name`.
Use private `random.Random` for integer rank-vector sampling and a
local CPU `torch.Generator` for Gaussian QR. Log the key scheme, seeds
and schedule position. Pair arm inputs by step using the frozen batch and calibration plans. The same calibration windows are extracted
separately on each arm's current weights. At step 0, generate the shared
rank-4 basis once per seed and give each projected arm an owned copy.
Attribute the measured step-0 calibration cost to each consuming arm
for standalone time and record the shared execution separately.

Freeze the code/config/runtime, corpus manifests, exact plans, comparator
order, analysis rules and deterministic compute policy before the new
cohort runs. Lock warm-start hashes before opening any continuation, with
a separate timestamped input record. Use validation only to measure the
predeclared arms. Keep evaluation metrics out of refresh, stopping,
tuning and retry decisions. Keep the official test shard unopened,
including by preprocessing or hashing. The existing corpus fingerprint
can be verified against the stored manifest without opening the test
shard. Pilot and debug separately with synthetic inputs. A real-data
preflight may use short train-only slices on a distinct throwaway seed
(280). Later confirmation uses the four declared seeds and starts only
after the config is sealed. If a protocol change follows examination of
cohort results, archive the cohort as exploratory for the amended
question and preregister fresh initializations before any confirmation.
[Train/validation-only loader](../reprocore/data/wikitext.py)
[Historical sampling and counts](task016_independent_seed_study.md)

## Matched comparators

| Arm | Startup and continuation calibration | Persistent tensor target after common initialization |
| --- | --- | ---: |
| Fixed reproducibility-selected column-isotropic AdamW | Shared reproducibility rank-4 bases. Freeze bases and ranks. Selected ages advance on updates without a scheduled reset. | 209,088 B |
| Rank-4 reproducibility refit | Use the shared initialization. Refit rank-4 bases at 20/40/60 with the same A/B inputs, extract C for diagnostics and follow the refresh validity/fallback rules. Reset selected moments on changed bases. | 209,088 B |
| Dynamic reproducibility | Use the shared initialization. Refit principal-midpoint candidates, score on C and reallocate at 20/40/60 within the exact byte target. | 209,088 B |
| Dynamic pooled energy | Use the shared initialization. Refit pooled A/B candidates, use the same C utility and reallocate at 20/40/60 within the exact byte target. | 209,088 B |
| Dynamic random R1 and R2 | Use the shared initialization. Draw a fresh gradient-independent feasible allocation and QR bases at 20/40/60. Extract A/B/C on schedule for matched observations and report this parity cost separately. | 209,088 B each |
| Fixed residual tail only | Shared rank-4 bases with the adaptive projected update omitted. The same decay and common AdamW apply. | 191,072 B |
| Hybrid full-gradient first order | Raw clipped full-gradient direction on selected weights, selected rate 0.030, decay calculated with 0.003 and common AdamW. The selected rate is the single historical frontier setting, fixed before this cohort. | 176,736 B |
| Restarted full AdamW | Full-parameter quality reference, fresh moments and no calibration. | 701,072 B |

All nine arms per seed share warm weights, update settings where
applicable, realized batch IDs, horizon and evaluation schedule.
Refreshing arms share the full byte reserve, eligible set, calibration
counts and examples, and opportunities. The rank-4 refit and dynamic
reproducibility contrast holds refresh timing, candidate family and
reset policy constant, while realized resets may still differ. Report
how often allocations, bases and ages actually differ. Degeneracy
and unchanged states may give different realized refresh counts even
under identical opportunity counts. Random refreshes deliberately
change both ranks and directions after the shared start, so selector
contrasts describe whole policies. A separate no-calibration random
end-to-end timing would be a new measurement. Keep report and
standalone attribution clear about the parity extraction.

Tail-only removes both the selected adaptive transformation and
coverage of its subspace. The hybrid control restores full gradient
coverage without selected moments and uses a lower persistent budget.
Report both as controls with their actual budgets. AdamW is a quality
reference at its own budget. All paths have the same step-0 validation
weights within seed. Preserve all planned arm/run IDs including
failures, resource-stopped rows and diagnostics.

## Measurements and execution limits

- **Quality** · Report validation loss in nats/token by completed
  update and elapsed wall time, with seed-level lines and matched
  comparisons. Add the complete trajectory, including the step-0 point.
  Keep warm-start time separate and report it once per seed. For a
  continuation wall-time curve, start the clock before arm initialization
  and calibration and timestamp validation results on completion. Use a
  consistent execution order fixed before training and separate session,
  attributable and actual runner time when sharing startup work. Report
  first evaluated time to the paired fixed arm's step-80 loss if reached.
  Use this target offline with discrete checkpoints and report unreached
  targets as such.
- **Persistent storage** · Record live optimizer storage and reserved
  bytes by purpose and matrix, separately from model parameter bytes.
  Sample construction, first update, each refresh before staging and
  after commit, and the endpoint. Report exact fill under the common
  reserve and actual live common allocation.
- **Temporary and peak memory** · Use fresh sequential processes per
  arm for comparable process peak RSS (normalize OS units), with the
  same corpus-loading and reporting path. Record baseline RSS after
  loading data/model and optional phase samples at update, calibration,
  scoring, commit, evaluation and checkpoint. Phase samples can miss
  linalg transients. Keep a separate known-tensor ledger for live
  gradients, candidate bases, staged and old state, major scratch
  tensors and serialization. If reliable isolated peaks are unavailable,
  say so. Persistent tensor savings establish storage savings at the
  optimizer level. Activations, allocator behavior and workspace also
  contribute to training peaks.
- **Compute** · Record per-update forward/backward, clipping and
  optimizer call time, plus diagnostics. At each calibration event time
  extraction, candidate fitting, scoring, rank search, state transition
  and refresh diagnostics. Time validation, checkpoint I/O and startup
  separately. Use disjoint intervals and one inclusive elapsed clock
  per arm. Report refresh overhead both as elapsed cost and as a
  fraction of continuation compute, with update medians and cumulative
  totals. Same aggregate bytes can give different projection matmul costs.
  Use the observed curves for comparisons and report when a quality
  target is unreachable within 80 updates.
- **Stability** · Keep per-matrix rank and basis hash histories, cutoff
  and fallback rates, score tables, Gram errors, principal cosines,
  bidirectional containment residuals, counter resets and retained-moment
  projection diagnostic. Log clipped gradient, projected and residual
  components, net parameter update and first three update norms after a
  refresh (include a matched fixed-arm window). Record nonfinite
  incidence. The proposed policy resets changed state. The hypothetical
  transported norm is an offline boundary diagnostic. Track differences
  around refreshes without excluding finite spikes or changing the schedule.
- **Replay** · Keep exact restart comparisons for the synthetic fixtures
  and a designated cohort seed (260) for each refreshing policy,
  including both random replicates and rank-4 refit. Replay from step 40
  in independent processes on the locked CPU runtime and report
  state/metrics equality separately from timing. See the boundary tests
  below.

Plan sequential macOS arm64 execution on the existing 8 GB unified-memory
machine without accelerators. Set a 1 GiB per-process RSS stop, a 20-minute
aggregate wall-clock allowance for the scientific run including warm starts,
calibration, evaluation and replay, and a 128 MiB artifact allowance. Run
a short train-only preflight before the cohort, for at most five updates
and one refresh per representative path, plus a synthetic evaluation-timing
sample. Check feasibility using measured phase costs, estimated remaining
work and headroom. Reserve room for isolated restart and report generation.
Stop the phase when a measured limit is breached and record which planned
arms remain unavailable. Report measured resource consumption alongside
these execution ceilings. Use a synthetic pilot to refine implementation
before freezing a cohort run.

## Hard engineering gates

| Gate | Required evidence |
| --- | --- |
| Budget and ownership | Exact integer planned fill for every matched allocation. Measured live bytes equal the formula for initialized groups at each audit point and are always ≤ reserve ≤ B. No duplicate storage, inactive columns, persistent scoring tensors or stale bases retained by the optimizer. Verify deterministic tied-score choices, infeasible input rejection and exhaustive agreement on small mixed-cost fixtures. |
| Orthonormality and shapes | FP64 max entrywise Gram error ≤ 1e-5 for each finite FP32 basis. Validate rank, basis/moment shapes, contiguity and owned backing storage, nonnegative second EMA, scalar dtype and age bounds. Check ordered unique coverage and tied weights once. |
| Updates and transport | Zero nonfinite loss, gradient, moment, direction or model values in valid arms. Compare unchanged transitions and the no-refresh optimizer path to fixed column-isotropic AdamW exactly on the locked CPU. Check age-one corrections, missing/zero-gradient behavior, reset zeros, containment and orthogonal-rotation fixtures with the tolerances in the design. Include a counterexample to diagonal second-moment rotation and a near-overlap case that still resets. |
| Recovery and compatibility | Byte-exact numerical replay on the pinned CPU stack, including restart at step 0 and on all sides of a synthetic refresh boundary (e.g. steps 19/20/21 on the default schedule). Repeat across a later event, the fixed-study regression paths and the designated real-data replay. Inject rejection after staging and file/manifest interruption. Reject damaged digests, mismatched ranks, histories, RNGs and inputs without partially restoring live state. Run the existing full suite and verify fixed restore and cross-format rejection. |
| Fairness and measurement | Match promised batch, warm model, budget, calibration IDs/counts, opportunities, horizons and validation-token hashes. A resource stop, failed replay, missing expected gradients or unmatched inputs invalidates the affected pair. Require nonnegative disjoint timings for every declared phase, reconcile timer subtotals with the inclusive clock accounting and publish overhead alongside quality. Record missing memory measures explicitly. |

## Scientific interpretation and fallback

Use signed paired end-of-run deltas (dynamic reproducibility minus
comparator), with negative favoring dynamic reproducibility. Average
R1 and R2 within seed before forming the random-reference delta. Report
the four paired values, mean, sample SD, range, number of signs and
ties and the observed rank movements. All named planned pairs are
required for a full-cohort contrast. Show available pairs separately
with exact reasons for missingness. Calibration samples, matrices,
updates and random draws are repeated observations within a seed and
do not increase the independent seed count. Use descriptive comparisons
without significance or equivalence tests.

- **Evidence for useful reallocation** · A lower complete-cohort
  mean step-80 loss and lower loss on at least three of four seeds
  versus both fixed reproducibility and rank-4 refit, accompanied by
  observed rank changes and passed engineering gates. The sign rule
  is a descriptive consistency requirement for considering a follow-up.
  Earlier endpoint reversals, adverse seed extremes and actual timing
  inform whether the case is strong enough to advance.
- **Evidence for the reproducibility selector** · Directionally better
  results than both matched dynamic pooled and random-average controls,
  with seed-level agreement evaluated separately. A loss gain over fixed
  with no reproducibility advantage would support investigating dynamic
  policies as a class. A gain over pooled alone cannot establish useful
  reallocation or a practical tradeoff.
- **Quality and cost decision** · Report the signed gap to full AdamW,
  whether it closes relative to the fixed arm, and the measured
  loss–state and loss–time tradeoffs against AdamW and first-order controls.
  An equal or worse loss combined with extra compute favors the fixed
  baseline at this budget. Lower fixed-horizon loss with slower time to
  matched quality suggests a storage/quality tradeoff with an explicit
  compute cost. If all dynamic arms are dominated at the measured
  endpoints on loss, bytes and elapsed time by a feasible comparator,
  retain the fixed optimizer and document the rejected design.
- **Inconclusive or adverse findings** · Mixed signs, a missing
  comparator or sparse rank changes leave the mechanism unresolved.
  A lower loss versus fixed with no gain over rank-4 refit supports
  further study of basis refresh alone. If resets coincide with
  destabilizing updates, stop advancement, then test state transport
  on synthetic fixtures under a separately reviewed policy. If measured
  refresh cost dominates, retain fixed operation and consider a new
  prespecified cadence only in a separate experiment. Any engineering
  gate failure blocks scientific advancement pending correction and
  valid replay. Full AdamW remains the reported quality benchmark.

## Implementation roadmap

The proposed order stays 023–026. Numeric and byte-accounting primitives
can be reviewed against fixtures before a runner or optimizer API relies
on them. Interface names below are proposed, scoped to research modules.

| Task | Inputs, files and interfaces | Invariants, tests and limits | Acceptance and deliverables |
| --- | --- | --- | --- |
| 023 · Allocator and state-transition primitives | Reviewed Task 022 and selected shape table. Add `reprocore/optim/dynamic_allocation.py` and focused synthetic tests such as `tests/test_dynamic_allocation.py`. Expose byte-cost calculation, `allocate_ranks` over admissible integer utilities and priced rank choices, exact-feasible random rank draw, overlap and `transport_first_moment` primitives and an explicit reset decision. | Exhaustive small rank grids, ties, reordered input, infeasible budgets, heterogeneous shape/price, owned slices, shrink/grow, real-arithmetic rotation fixtures, projection norm and residual checks, bad inputs and second-moment counterexample. Run CPU synthetic cases and existing tests. No model training or corpus access. | Reviewable pure primitives and tests with exact byte and deterministic numerical contracts. Preserve historical algorithms and fixed APIs. Gate requires independent approval of this design before starting. |
| 024 · Dynamic optimizer and replay integration | Accepted 023 and the existing projected update and train/validation utilities. Add proposed `dynamic_subspace.py`, `dynamic_checkpoint.py` and a small deterministic study runner under `reprocore/optim/`. Expose research `DynamicColumnIsotropicProjectedAdamW` methods `step`, `zero_grad`, `refresh`, `state_dict`, `load_state_dict`, `memory` and explicit versioned snapshot/recovery entry points. | Enforce partition, budget, Gram and age gates. Require exact no-refresh equivalence and CPU replay from step 0 and around refreshes. Test malformed snapshots, failed transactions, RNG/mode/gradient/batch isolation, finite checks and v0.1.0 read compatibility. Use synthetic matrices and tiny models, within a short single-process smoke budget (≤ 2 minutes and 1 GiB RSS). | Separately versioned implementation, documented checkpoint contract and synthetic deterministic run/recovery evidence. Preserve fixed code paths and kept artifacts. No cohort execution or validation-driven changes. |
| 025 · Controlled evaluation | Accepted 024, independently reviewed freeze, train/validation manifest and verified new warm starts. Add a versioned config under `configs/`, proposed `scripts/run_dynamic_allocation_study.py` and study input/export helpers and synthetic runner tests. Provide explicit freeze, run and audit entry points. | Verify data access boundaries, exact matching, one refresh per event, byte/metric ledger and complete planned grid. Test paired export and retained failure records and run the designated replay. Use the stated sequential CPU, 20-minute, 1 GiB RSS and 128 MiB limits after preflight. | Sealed protocol/provenance, planned arm grid, raw numerical and timing observations, memory and replay audits, and derived tables/curves with explicit failure statuses. Separate pilot and new cohort. Keep historical artifacts intact and the official test shard closed. |
| 026 · Assessment and release decision | Use the frozen 025 evidence, replay audits and fixed-study context. Add an assessment under `docs/` and, if warranted, an evidence audit helper and tests. Provide a documented audit/report entry point if needed. | Recompute seed-level contrasts, budget and timing totals and frontier from saved records. Audit claims for dependence and peak-memory scope. CPU read-only analysis with a short local audit (target ≤ 2 minutes and 1 GiB RSS), using the recorded data and no new training. | Decision with explicit tradeoffs and failure modes, reproducibility evidence and release or research-only recommendation. Any release action requires a separate decision. Preserve failed attempts, prior findings and the v0.1.0 archives. |

## Open decisions

- Verify the new train-only plan draw, corpus manifest availability and
  CPU bounds during the appropriate preflight. Do not silently change a
  locked schedule or open a different split if an input is missing.
- Quantify sensitivity to one C minibatch and per-matrix energy
  normalization. A larger or differently weighted scoring sample changes
  the hypothesis and calibration cost and belongs in a later protocol.
- Evaluate how often rank or cutoff failures restrict options, and whether
  score gains reflect noisy rank redistributions. Record exact-fill
  restrictions that arise from heterogeneous byte costs.
- Determine whether full resets discard useful history and whether
  overlap-based first-moment transport or a priced fixed catalog merits
  a separate ablation. Require FP32 fixture checks and fresh replay tests
  before changing state policy.
- Establish whether refresh workspace peaks can be isolated reliably on
  the supported CPU runtime. The timing budget and per-arm RSS are
  unverified before measured preflight.

## Task 022 verification

The worktree started clean on `research/dynamic-allocation-v0.2`.
HEAD and tag `v0.1.0` both resolved to
`a4930d6886b363a09db7cd3cf0f622d5e9d39665`. Source package metadata
declared `0.1.0` and Apache-2.0. Verification ran on macOS arm64 with
Python 3.12.16 and PyTorch 2.15.0.

| Check | Actual outcome |
| --- | --- |
| `PYTHONPATH="$PWD" .venv/bin/python -m pytest -q` | 376 passed, 1 managed-sandbox skip in 70.19 s. |
| Targeted checkpoint sampler test with `workers=1` and shared-memory access | 1 passed in 6.61 s. All 377 existing cases passed across the two invocations. |
| `.venv/bin/python -m ruff check .` | Passed. |
| `.venv/bin/python -m ruff format --check .` | Passed. All 127 checked files were formatted. |
| `git diff --check` | Passed. A separate check covered trailing whitespace and 36 local links in the two untracked documents. |
| `git status --short` | Only the two untracked Task 022 design documents. |
| `git log -1 --oneline` | `a4930d6 docs: prepare public release and apply Apache-2.0 license`. |

Task 022 ran no model experiments, recalibration or benchmark sweeps.
Historical source, configuration and recorded measurements remain
unchanged in the worktree.

**Design-gate verdict** · Ready for independent review of Task 023
scope. Implementation is pending that review and approval. Task 022
delivers the design and protocol only.
