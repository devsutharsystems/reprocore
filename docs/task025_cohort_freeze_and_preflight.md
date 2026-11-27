# Task 025A · Dynamic allocation cohort freeze and preflight

Stage A seals the inputs for 36 continuations and four independent
warm starts. It exercises the study infrastructure with small synthetic
fixtures and a bounded seed-280 pilot. The scientific warm starts,
confirmation grid and seed-260 real-data replay remain pending.
[Task 022 protocol](task022_dynamic_evaluation_protocol.md) ·
[Task 024 recovery](task024_dynamic_optimizer_and_recovery.md)

## Starting checkout

The worktree was clean on `research/dynamic-allocation-v0.2` at
`5bbcde3962947a7d39487cdc4895d5dd195d6cf7`. The package reports
`0.1.0` and Apache-2.0. The local `main` and `v0.1.0` refs both point to
`a4930d6886b363a09db7cd3cf0f622d5e9d39665`. A read-only GitHub lookup
confirmed the published v0.1.0 release. The host is Apple M2 with 8 GB
unified memory, macOS 27.2.1 arm64, Python 3.12.16, PyTorch 2.15.0 and
NumPy 2.5.5. The sealed runtime includes PyArrow, numerical library build
identities and deterministic CPU flags.
[Published v0.1.0 release](https://github.com/devsutharsystems/reprocore/releases/tag/v0.1.0)

## Data and schedule

The local WikiText-2 raw shards passed the train/validation-only loader
at revision `b08601e04326c79dfdd32d625aee71d232d685c3`. Reconstruction
used 64 articles per split, a 2,048-byte prefix cap and context length 64.
Both partitions match the historical train/validation manifest exactly.
The full corpus identity was verified against the historical manifest.
The official test shard stayed unopened.

| Identity | SHA-256 |
| --- | --- |
| Task 007 full manifest file | `b5ce51c46f835d360cae74d566c185fa440f990d851826c7f14bb641e8c745da` |
| Task 008 train/validation manifest file | `cc3283427e43887d3bf4bafc8cb3aefcdc14bf9f43a2c73799f73dd2ac299652` |
| Historical full corpus fingerprint | `6870c4d5b8519f0d60abae66425ef5108ec6d1b43ce43318c1bd1fa51bba0b82` |
| Reconstructed train/validation fingerprint | `446db407a0e1b2d958611845b782750f08a5f4e7453177ec0b28b8856f45e675` |
| Verified train shard | `e83889baabc497075506f91975be5fac0d45c5290b6b20582c8cd1e853d0c9f7` |
| Verified validation shard | `204929b7ff9d6184953f867dedb860e40aa69c078fc1e54b3baaa8fb28511c4c` |
| Ordered validation targets | `1a309c5facdf0fd48bd597e0ad398b3209104c4b6fcf6f01b5251a96775907d0` |

The seed-270 plan drew training-only A/B/C triplets of eight windows each
at steps 0, 20, 40 and 60. All four events accepted their first draw of
24 distinct articles. The 96 calibration windows left 1,888 eligible
windows from the 1,984-window training population. The joint draw
assigned 640 windows to warm starts and 640 to continuations, with eight
examples per update and deterministic draw order. The roles had zero
exact-window overlap and zero duplicated example-hash groups. All 64
train articles occur in more than one role. The full validation pass uses
1,860 ordered windows and 119,040 targets in 233 batches.

## Model and comparisons

The tied decoder Transformer has 87,616 FP32 trainable parameters.
It uses two width-64 blocks, four heads, MLP ratio 2, vocabulary 257,
context 64 and zero dropout. Execution uses deterministic CPU
algorithms, two intra-op threads, one inter-op thread and zero loader
workers. Both training phases use 80 updates, learning rate 0.003,
decay 0.01, betas (0.9, 0.999), epsilon 1e-8 and global clipping at
1.0. Projected residual scale is 1.0. Evaluation occurs at completed
steps 0/20/40/60/80, after any state installation. Primary loss is the
step-80 token-weighted cross-entropy in nats/token. Step 40 and the full
trajectory are secondary.

| Order | Arm ID | Policy | Persistent bytes |
| ---: | --- | --- | ---: |
| 1 | `fixed_repro` | Fixed shared rank-4 reproducibility bases | 209,088 |
| 2 | `rank4_refit` | Reproducibility basis refits at rank 4 | 209,088 |
| 3 | `dynamic_repro` | Reproducibility candidates and exact rank allocation | 209,088 |
| 4 | `dynamic_pooled` | Pooled-energy candidates and exact rank allocation | 209,088 |
| 5 | `dynamic_random_r1` | Exact random ranks and QR bases, draw seed 272 | 209,088 |
| 6 | `dynamic_random_r2` | Exact random ranks and QR bases, draw seed 273 | 209,088 |
| 7 | `residual_tail` | Fixed rank-4 residual tail | 191,072 |
| 8 | `hybrid_first_order` | Selected rate 0.030, decay calculated at 0.003, common AdamW | 176,736 |
| 9 | `restarted_adamw` | Full AdamW quality benchmark with fresh moments | 701,072 |

Each of seeds 260, 262, 264 and 266 receives the nine arms above.
Run IDs follow `task025-v1-seed-{seed}-{arm}`. Within a seed every arm
has the same planned step-80 warm-start ID. The 36 rows bind the
same continuation batches and validation identities. Numeric warm
model hashes await the separate Stage B lock.

The 12 canonical matrices admit ranks 2–7 with candidate SVD rank 8.
There are 37,994,891 exact-fill allocations. At rank 4 the adaptive
optimizer uses 14,336 B each for bases and selected first moments,
3,584 B for selected second moments, 96 B for ages and 176,736 B for
the common AdamW reserve. A shared startup task fits reproducibility
rank-4 bases once per warm model. Each consuming arm owns its tensors.
Separate ledgers distinguish the shared execution and standalone cost.

A/B fit bases and independent train batch C scores capture. Rank-4
refit and dynamic reproducibility use the same direction family and
refresh opportunities. Both random paths extract A/B/C for parity and
use the gradient-independent Task 023 exact allocator and private CPU
Gaussian QR streams. Seeds come from the first eight unsigned
big-endian bytes of SHA-256 over the UTF-8 `task022/v1` keys.
Refreshing arms install after updates 20/40/60. Changing rank or basis
bytes resets both selected moments and age. Identical bytes preserve
state. The comparison with fixed reproducibility combines basis changes
and resets.

## Warm-start, replay and measurement infrastructure

The Stage B warm-start workers construct independent models. Checkpoints
seal model tensors, buffers, ties, the warm AdamW state, batch cursor and
Python, NumPy and Torch CPU RNGs. The warm lock requires exact midpoint
replay and distinct model digests. Continuation workers restore verified
model tensors, buffers and RNG, then construct fresh optimizer state.

The designated real replay entry point restores seed 260 at completed
step 40 in a fresh process for each refreshing policy. The Stage A
synthetic fixture independently restored and exactly matched all five
logical endpoints, including model state, ranks, bases, selected moments
and ages, common AdamW, RNG, batch and refresh cursors and deterministic
metrics. The reset test checks the action against both basis hashes.

Arm workers run sequentially in separate processes. The ledgers reconcile
inclusive wall time with disjoint timers for startup, forward/backward,
clipping, optimizer update, diagnostics, A/B/C extraction, basis fitting,
scoring, rank allocation, installation, validation and checkpoint I/O.
Reports retain isolated time and standalone attribution of the shared
startup cost. Persistent storage by matrix and purpose is separate from
model and gradient bytes, known candidate and staged tensor bytes, and
process high-water RSS. The sandbox denied the instantaneous RSS query.
Baseline high-water RSS and isolated peak RSS are available. Transient
linalg workspace and the full scientific run's peak remain unmeasured.

Run directories and boundary manifests use no-overwrite publication.
The audit preserves every planned arm and distinguishes `PLANNED`,
`RUNNING`, `COMPLETE`, `FAILED`, `RESOURCE_STOPPED` and `INVALIDATED`.
Scientific reporting forms signed within-seed deltas, averages R1/R2
within seed, lists missing comparisons and reports all four values,
mean, sample SD, range and signs for complete comparisons. The
descriptive advancement gate requires both preregistered primary contrasts,
at least three favorable seeds each, genuine rank changes and engineering
gates. Task 026 owns the interpretation. Historical Task 018 findings,
including AdamW's lower validation loss, remain intact.

## Preflight findings

The non-scientific pilot used seed 280 for five train-only updates per
arm. Each refreshing arm installed one refresh after the fourth pilot
update. The validation timing sample used eight synthetic batches and
retained only timing and RSS. All nine pilot arms completed and reached
their target persistent optimizer-state bytes. The full validation set
was verified and frozen without a model evaluation in Stage A.

| Pilot arm | Median measured update phases (ms) | One refresh (ms) | Peak RSS (MiB) |
| --- | ---: | ---: | ---: |
| Fixed reproducibility | 5.49 | — | 339.3 |
| Rank-4 refit | 7.34 | 81.83 | 287.3 |
| Dynamic reproducibility | 6.69 | 71.27 | 324.4 |
| Dynamic pooled energy | 7.69 | 68.74 | 335.4 |
| Random R1 | 7.42 | 43.89 | 241.3 |
| Random R2 | 9.65 | 37.67 | 284.1 |
| Residual-tail only | 5.66 | — | 273.5 |
| Hybrid first order | 7.95 | — | 328.7 |
| Restarted AdamW | 69.91 | — | 232.5 |

The update column adds forward/backward, clipping, optimizer and diagnostic
phase times. Inclusive boundary times used for extrapolation also include
unattributed time. The longest clean AdamW update boundary was 2.156 s.
The shared calibration and rank-4 fitting took 0.112 s. Synthetic
validation had a 1.265 ms median per batch. Extrapolating the maximum
observed batch time to 233 batches gives 0.492 s per full evaluation.
Pilot checkpoints ranged from 576,101 to 1,108,445 bytes.

| Resource | Stage A measurement or estimate | Frozen ceiling |
| --- | ---: | ---: |
| Aggregate scientific runtime, conservative estimate | 16,081.8 s (268.0 min) | 1,200 s |
| Isolated pilot peak RSS | 355,745,792 B (339.3 MiB) | 1 GiB |
| Scientific artifacts, projected | 132,185,056 B (126.1 MiB) | 128 MiB |
| Available disk at measurement | 39,813,120,000 B | 128 MiB artifact allowance |

The wall estimate includes 320 warm-start and 160 warm-replay updates,
2,880 continuation updates, 200 designated continuation-replay updates,
180 continuation and ten replay evaluations, four shared calibrations,
60 scheduled and five replay refreshes, checkpoint publication, audit,
reporting and worker setup. The preflight uses observed upper phase
costs, a 2.5 multiplier and 60 seconds of headroom. The measured upper
worker setup cost was 80.819 s. Applying that cost to 53 isolated worker
invocations accounts for 4,283.4 s before headroom. Several macOS
hardware identity probes also emitted Activation Lock timeout messages.
The estimate reflects this session's timing variability and conservative
accounting. Actual cohort runtime remains unknown.

**Compute feasibility is blocked.** Under separate approval, bound the
hardware probe, review repeated worker setup costs and run a newly
sealed preflight in a dedicated session. Keep each arm isolated and the
complete schedules, model, policies and evaluation untouched. A
different execution platform or time ceiling would require a reviewed
runtime/protocol freeze. The current v2 record cannot authorize Stage B.

## Interfaces and provenance

Run from the repository root with `PYTHONPATH="$PWD"` and
`.venv/bin/python scripts/run_dynamic_allocation_study.py` followed by
`inspect`, `freeze-inputs`, `validate-freeze`, `preflight`,
`audit-results` or `report`. Global input paths are `--bundle`,
`--corpus`, `--historical-full` and `--historical-subset`. The archived
preflight used `results/task025_dynamic_study/v2/inputs`. Freeze and preflight
require new output directories. `validate-freeze` rebuilds the expected
schedule and grid in memory and matches the seal. `audit-results` and
`report` take `--cohort` and optional `--output`, or print JSON.
Exit codes are 0 for success, 2 for input or execution failure and 3
for a blocked resource gate.

The Stage B commands `prepare-warm-starts` and `run-cohort` accept
`--output`, `--preflight-record` and a required `--approval`. The
approval must explicitly identify an independent reviewer and authorize
the hashes of the freeze and a passing preflight. Its schema is
`reprocore.task025.stage_b_approval.v1` with fields `freeze_sha256`,
`preflight_sha256`, `independent_reviewer` and `stage_b_authorized`.
The continuation command also requires the sealed warm-start lock.

The v1 seal was verified and then superseded before pilot training. Its
estimator charged two copies of the largest checkpoint to every cut.
The v2 estimator prices the measured sizes by arm and cut count and
reserves expanded observation logs and checkpoint-history headroom.
The original seal remains in its separate directory. The scientific
config, data schedules, run IDs and Task 022 choices are identical
between revisions.

| File or identity | SHA-256 |
| --- | --- |
| `v2/inputs/freeze.json` | `c3171c58742b51013b2970ec3d1d410ac1f82b1c1be23be429aacebef8f55ace` |
| `v2/inputs/seal.json` | `b3d669fdf2494cf2326b8b027e020c43088cb13ff48a28bb2c0f9beb71a37965` |
| `v2/preflight/preflight.json` | `b3559fe5e4a7a328c4612492bf94dd29ab104362e653c3cdd7209cf566fa91f6` |
| Superseded `v1/inputs/freeze.json` | `ff1426c7eed66a82f13b084b337f744b282da1e6a2fb0029c7f919bcdceec8b4` |
| Source/config fingerprint | `faa3913ada42eb2eb84083b9c43661331a5939930af2c4a91f8ff9cb591a64f2` |
| Task 022 protocol file | `43db4fe332001286424c25f9651a1312a937bc58eb1b2d591db54247226b9722` |

The canonical freeze includes all 36 IDs, the 1,984 training-window
records, all documents, all draw decisions and each batch hash. The
ignored Stage A results store the read-only planned audit, pilot
records, verification evidence and SHA-256 inventory.

## Verification and decision

| Check | Result |
| --- | --- |
| Baseline checkout suite | 542 passed and one shared-memory sandbox skip |
| Required final `PYTHONPATH="$PWD" .venv/bin/python -m pytest -q` | 553 passed and the same sandbox skip |
| Isolated baseline checkpoint-worker case with shared-memory access | Passed |
| Focused Task 025 tests | 11 passed |
| Synthetic independent replay | Five of five refreshing policies matched byte-exact logical endpoints |
| Ruff lint and format | Passed, 146 files already formatted |
| Git whitespace and status | Passed, eight new Task 025 files |
| Freeze validation | Active v2 seal verified, superseded v1 seal rejected by the v2 interface |
| Read-only result audit | All 36 identities reported as planned |

All 543 baseline cases passed across the sandboxed and targeted
invocations. HEAD is still `5bbcde3`, and the `main`, local `v0.1.0`
and published release evidence retain their starting identities. Stage A
produced zero scientific warm starts and zero scientific continuations.

**Task 025A implementation is complete and the v2 input seal is ready
for independent review. Task 025B execution is blocked by the frozen
20-minute aggregate runtime ceiling.**

## Independent review corrections

The v1 and v2 seals and preflight records are retained as historical
evidence. Their `git_head` identified the starting checkout and their
source fingerprints covered working-tree bytes, including files outside
that commit. Only the v3 interface can seal or validate inputs for
execution. Historical seals remain available to the read-only audit
and report commands.

Calibration still uses the original keyed retry procedure and attempt
limit. After the single joint warm-start and continuation draw, the
freeze checks exact index uniqueness and fails on any example hash
shared across roles, or repeated anywhere in calibration. A conflict
identifies the hash, roles and indices and aborts publication. The
protocol's unique-index rule applies within each training schedule,
where repeated text at distinct indices remains an audit record.
There is no additional draw after a failed assignment.

Before publication the v3 interface requires a clean checkout, including
staged, unstaged and non-ignored untracked files. Each fingerprinted
source, config and protocol file must be a regular file with bytes
matching its blob in the resolved Git HEAD tree. Publication rechecks
the source. Validation and workers recheck source, runtime and the
independently reconstructed inputs before execution. The comparison
uses the pinned, canonical v2 digest, and records hashes of matching
scientific fields, including corpus identity, layout, sampling,
batch identities, evaluation order and the complete run matrix.

After review and commitment, use a clean checkout of that commit and
the existing pinned corpus and archived v2 files. These commands give
an independent comparison and publish a new write-once v3 bundle.

```sh
export PYTHONPATH="$PWD"
.venv/bin/python scripts/run_dynamic_allocation_study.py compare-v2
.venv/bin/python scripts/run_dynamic_allocation_study.py freeze-inputs
.venv/bin/python scripts/run_dynamic_allocation_study.py validate-freeze
```

`compare-v2` can run on a dirty checkout and produces comparison
evidence only. The final bundle defaults to
`results/task025_dynamic_study/v3/inputs`. The optional global
`--reference-v2` path selects a copy of the archived v2 bundle and still
requires its pinned digest. Each freeze or preflight requires a new
output directory. A later `preflight` writes a separate,
non-scientific record bound to the v3 digest under
`results/task025_dynamic_study/v3/preflight`. A passing preflight and
separate Stage B authorization are still required.

### Runtime review of the v2 preflight

The nine arm-worker times outside the inclusive arm timer had a
minimum of 2.24 s, first quartile of 4.50 s, median of 13.54 s,
third quartile of 16.29 s and maximum of 80.82 s. The AdamW
worker took 87.23 s end to end and its arm took 6.41 s. The 80.82 s
difference includes process launch, imports, input validation and
other work outside the arm clock. The archived receipts do not
isolate those costs. The former validation path called the full
macOS hardware report twice per worker, and several calls emitted
Activation Lock timeout messages during the session. The new path
checks source and environment once per validation, and makes one
minimal, bounded hardware query per process. Each worker verifies
its own hardware identity and compares the complete runtime record
with the seal. The probe has a one-second internal budget and a
three-second subprocess timeout. Missing hardware fields stop
verification. Three local probes with the same arguments returned
Apple M2, 8 GB and Mac14,2 in 0.077–0.306 s.

The 2.156 s AdamW update was the first update in its worker. It
included 1.272 s forward/backward, 0.177 s clipping, 0.059 s optimizer
work, 0.040 s diagnostics and 0.609 s outside those named phases.
The first-update memory sample runs inside that remainder.
Uninterrupted update boundaries 2–4 took 0.058–0.079 s. The v2
projection applied the maximum clean boundary to 800 AdamW updates,
including warm starts and warm-start replays, contributing 1,725 s
before headroom. The evidence does not identify which combination
of first-use work and host timing variability caused the outlier.

The v2 phase subtotal was 6,408.7 s before its 2.5× multiplier
and 60 s reserve. Worker setup accounted for 4,283.4 s of the
subtotal using 53 isolated invocations. The remaining subtotal
was 2,125.3 s, still above the 1,200 s cap. The multiplier is a
conservative planning allowance. It does not turn the observed
maxima into a statistical confidence bound. The new preflight
retains the maximum, multiplier and resource checks and also
records the worker distribution and allows for both supervisor
verification passes. It includes every warm start, continuation,
calibration, evaluation, checkpoint, replay and report phase.

The 128 MiB cap exceeds the v2 artifact projection by 2,032,672 B
(1.94 MiB, or 1.51%). This is slightly smaller than one 2 MiB
live publication reservation. The reservation is checked against
actual occupancy before publication, so the comparison describes
the small margin in the estimate. The live limit and reservation
both remain in effect.

The corrected checkout independently matched all ten v2 scientific
fields through the real pinned train/validation loader. The dirty
checkout refused v3 publication, and the v2 seal was refused by
execution validation. This review ran no new pilot or scientific
training. The existing runtime gate remains blocked pending fresh
measurements from a committed source seal.

The corrected suite reported 563 passes and the existing one
sandbox skip. All 21 focused Task 025 tests passed. Ruff lint,
Ruff formatting and the Git whitespace check passed. The original
99 archived artifacts matched their stored SHA-256 values. The
review corrections are ready to commit. The repository remains at
`5bbcde3` with the changes uncommitted. Stage B remains blocked.
