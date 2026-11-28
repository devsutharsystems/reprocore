# Task 026 · Final scientific assessment

**Scientific advancement FAILED.** The engineering implementation completed
the frozen 36-run cohort and its scheduled audits. Dynamic reproducibility
changed ranks and respected the 209,088-byte reserve. Its mean step-80 loss
was lower than both primary comparators, with favorable effects on 2/4 seeds
against fixed reproducibility and 3/4 against rank-4 refit. The prespecified
rule required at least 3/4 against each. The scientific superiority hypothesis
remains unconfirmed. [Task 022 protocol](task022_dynamic_evaluation_protocol.md) ·
[Public evidence](evidence/README.md#task-025b-v6-derived-evidence)

## Question and frozen design

Task 022 asked whether training-only rank reallocation and basis refitting
improve continuation validation loss at a fixed optimizer-state budget.
The primary contrasts were fixed reproducibility and periodic rank-4
refitting. The latter controls for scheduled refreshes and the reset policy.
Pooled and random allocation assess the reproducibility-based selector at
the same reserve. The residual-tail and hybrid first-order controls test
lower-state interventions. Restarted full AdamW supplies the full-state
quality reference. The primary endpoint is continuation step 80 and the
secondary endpoint is step 40.

| Identity | Frozen value |
| --- | --- |
| Branch | `research/dynamic-allocation-v0.2` |
| Commit | `337371e59848339928f5b0dd6311d3141d61e9bf` |
| Freeze SHA-256 | `55b93a15d6ecc95c4e4ec92f258cd1aacfc3022e56983fbbd3ffa698bc3e13ab` |
| Raw preflight SHA-256 | `e2701b43fd5e38208f091706cbe0d710edc56df3b07d0aecd549ff7ad933e6a7` |
| Execution policy SHA-256 | `e15dc6b02cc157c704a819e2e39fda71a6427cd09ec66e308962addcc4105a50` |
| Stage B approval SHA-256 | `e5e8195dcc3c2562b9d14280263eb5728ca0f7c54a3bd0df7093bf4e64025907` |

The original v6 execution used the sealed source commit. Task 026 release
documentation and public exports were prepared afterward. The time-only
amendment approved 1,800 aggregate seconds, with the 1 GiB per-process RSS
and 128 MiB scientific artifact limits retained. Preflight used the sealed
2.5× multiplier and 60-second reserve. [Execution decision](task025_runtime_amendment_decision.md) ·
[Raw-byte hashes and source records](evidence/task025b_v6_provenance.json)

The model is a two-block decoder Transformer with 87,616 unique parameters,
width 64, four heads, MLP ratio 2, tied input and output weights, zero dropout,
a 257-ID byte vocabulary and context 64. The host used FP32 on an Apple M2 CPU,
deterministic algorithms, PyTorch 2.15.0, NumPy 2.5.5, two intra-op threads and
one inter-op thread. Data came from WikiText-2 raw revision
`b08601e04326c79dfdd32d625aee71d232d685c3`, capped at 64 articles per permitted
split and 2,048 bytes per article. The official test shard remained unopened.
Each validation observation used the same 119,040 targets in frozen order.

Seeds 260, 262, 264, and 266 independently initialized the model and ran 80
full AdamW warm updates on the same locked warm schedule. Each seed's nine
continuations began from its sealed warm weights and buffers with fresh
optimizer state. They used 80 frozen continuation batches of eight and
evaluations at steps 0, 20, 40, 60, and 80. Base settings were learning rate
0.003, decay 0.01, betas 0.9 and 0.999, epsilon 1e-8, and global gradient clip
1.0. The matched projected arms consumed the same seed-specific rank-4
calibration at step 0. Each refreshing arm used three eight-window
training-only batches A, B, and C after updates 20, 40, and 60. Those examples
were shared across arms, with gradients evaluated on the current arm weights.
[Completion and locked warm identities](evidence/task025b_v6_completion_matrix.csv) ·
[Validation trajectories](evidence/task025b_v6_validation_trajectories.csv)

## Arms and persistent optimizer state

| Arm | Frozen intervention | Persistent optimizer bytes | Mean step-80 loss |
| --- | --- | --- | --- |
| `fixed_repro` | Shared reproducibility-selected rank-4 bases, held fixed. | 209,088 | 2.76985702 |
| `rank4_refit` | Refit rank-4 bases from the same training-only A/B plan at each refresh. Use C for diagnostics. | 209,088 | 2.77134005 |
| `dynamic_repro` | Fit principal-midpoint candidates on A/B, score on C, reallocate under the exact reserve. | 209,088 | 2.76870445 |
| `dynamic_pooled` | Fit pooled-energy candidates on A/B, score on C, reallocate under the same reserve. | 209,088 | 2.76946973 |
| `dynamic_random_r1` | First gradient-independent rank and QR basis stream. Extract A/B/C for parity. | 209,088 | 2.79004041 |
| `dynamic_random_r2` | Second independent random-control stream at each initialization. Extract A/B/C for parity. | 209,088 | 2.79169161 |
| `residual_tail` | Hold the shared projection fixed and update selected weights in its orthogonal complement. | 191,072 | 2.83942961 |
| `hybrid_first_order` | Full clipped gradient on selected weights at the frozen rate 0.030, decay scaled with 0.003, and AdamW for common weights. | 176,736 | 2.82818807 |
| `restarted_adamw` | Full AdamW from sealed warm weights with fresh AdamW state and zero calibration. | 701,072 | 2.72483815 |

The memory ledger samples construction, update 1, each refresh before and
after installing state, and update 80. The adaptive projected layouts count
owned bases, selected first moments, columnwise second moments, ages, and
common AdamW tensors. Their state uses 32,352 B for selected tensors and
176,736 B for common tensors once initialized. Rank reallocation redistributes
the rank-dependent bytes within the exact budget. The fixed and rank-4 refit
arms have the same 209,088 B reserve and initialized live state as dynamic
reproducibility. Full AdamW uses 701,072 B. The difference is **491,984 B
(70.18%)** in persistent optimizer tensor storage. There is no persistent-state
advantage over either primary comparator. Model weights, gradients,
activations, temporary calibration and refresh workspace, and process RSS
are outside this comparison. [Optimizer memory ledger](evidence/task025b_v6_optimizer_memory.csv) ·
[Dynamic state contract](task024_dynamic_optimizer_and_recovery.md#numerical-update-and-byte-ledger)

## Paired validation results

All 36 continuation runs were marked COMPLETE, yielding 180 validation
observations. Every step-0 loss matched within seed. Each delta below is
dynamic reproducibility minus the comparator in nats per target token.
Negative values favor dynamic reproducibility. The planned random reference
averages the two draw losses within seed before subtraction. Individual
draw rows describe the controls separately. Sample SD uses four paired
initializations and all signs use the unrounded differences.

### Step 80 · Primary endpoint

| Comparator | 260 | 262 | 264 | 266 | Mean | Sample SD | Range | Favorable | Ties |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `fixed_repro` | -0.00726853 | +0.00438556 | -0.00328529 | +0.00155799 | -0.00115257 | 0.00516305 | [-0.00726853, +0.00438556] | 2/4 | 0 |
| `rank4_refit` | +0.00062422 | -0.00268339 | -0.00588396 | -0.00259925 | -0.00263559 | 0.00265719 | [-0.00588396, +0.00062422] | 3/4 | 0 |
| `dynamic_pooled` | -0.00348406 | -0.00359957 | +0.00285606 | +0.00116645 | -0.00076528 | 0.00327977 | [-0.00359957, +0.00285606] | 2/4 | 0 |
| `dynamic_random_r1` | -0.03281876 | -0.02076199 | -0.02550824 | -0.00625485 | -0.02133596 | 0.01121059 | [-0.03281876, -0.00625485] | 4/4 | 0 |
| `dynamic_random_r2` | -0.03492150 | -0.01989337 | -0.02732268 | -0.00981110 | -0.02298716 | 0.01071456 | [-0.03492150, -0.00981110] | 4/4 | 0 |
| `residual_tail` | -0.05799295 | -0.11124938 | -0.05759783 | -0.05606046 | -0.07072516 | 0.02702901 | [-0.11124938, -0.05606046] | 4/4 | 0 |
| `hybrid_first_order` | -0.05090172 | -0.09838415 | -0.04814875 | -0.04049986 | -0.05948362 | 0.02630439 | [-0.09838415, -0.04049986] | 4/4 | 0 |
| `restarted_adamw` | +0.01104103 | +0.00395084 | +0.14484403 | +0.01562931 | +0.04386630 | 0.06748968 | [+0.00395084, +0.14484403] | 0/4 | 0 |
| `random_within_seed_mean` | -0.03387013 | -0.02032768 | -0.02641546 | -0.00803298 | -0.02216156 | 0.01092652 | [-0.03387013, -0.00803298] | 4/4 | 0 |

### Step 40 · Secondary endpoint

| Comparator | 260 | 262 | 264 | 266 | Mean | Sample SD | Range | Favorable | Ties |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `fixed_repro` | -0.00412911 | -0.00230154 | +0.00434281 | -0.00436201 | -0.00161246 | 0.00407568 | [-0.00436201, +0.00434281] | 3/4 | 0 |
| `rank4_refit` | +0.00066013 | +0.00138358 | +0.00190895 | -0.00368324 | +0.00006735 | 0.00255227 | [-0.00368324, +0.00190895] | 1/4 | 0 |
| `dynamic_pooled` | -0.00090863 | +0.00181734 | -0.00076550 | -0.00176981 | -0.00040665 | 0.00154759 | [-0.00176981, +0.00181734] | 3/4 | 0 |
| `dynamic_random_r1` | -0.00547038 | -0.01814148 | -0.00460053 | -0.01919670 | -0.01185227 | 0.00789116 | [-0.01919670, -0.00460053] | 4/4 | 0 |
| `dynamic_random_r2` | -0.00081326 | -0.01595437 | -0.00404211 | -0.01951769 | -0.01008186 | 0.00905367 | [-0.01951769, -0.00081326] | 4/4 | 0 |
| `residual_tail` | -0.00885612 | -0.08491441 | -0.04944759 | -0.05954934 | -0.05069186 | 0.03163024 | [-0.08491441, -0.00885612] | 4/4 | 0 |
| `hybrid_first_order` | -0.00707825 | -0.07596055 | -0.03693388 | -0.05535648 | -0.04383229 | 0.02923172 | [-0.07596055, -0.00707825] | 4/4 | 0 |
| `restarted_adamw` | +0.03220436 | +0.05379364 | +0.03437965 | +0.02701328 | +0.03684773 | 0.01171228 | [+0.02701328, +0.05379364] | 0/4 | 0 |
| `random_within_seed_mean` | -0.00314182 | -0.01704793 | -0.00432132 | -0.01935719 | -0.01096706 | 0.00842163 | [-0.01935719, -0.00314182] | 4/4 | 0 |

At step 80 the dynamic policy's lower mean against fixed reproducibility
was small relative to the seed-level spread. The rank-4 refit comparison met
the descriptive sign threshold. That comparison keeps the timing,
training-window identities, candidate family, budget, and reset rule fixed.
Realized resets and basis updates differ. Against fixed, the intervention
also includes periodic basis refitting and state resets. These contrasts
do not isolate a causal effect of rank movement or resetting moments.

Dynamic reproducibility was favorable against pooled on two seeds at step
80 and against the within-seed random reference on all four. Both first-order
controls used less state and had higher loss on all four seeds. Their selected
update rules and budgets differ, so the losses describe the whole controls.
Full AdamW recorded lower loss than dynamic reproducibility at both
reported endpoints on all four seeds. At step 80 its advantage ranged from
+0.003951 to +0.144844 in the signed dynamic-minus-AdamW contrast. The largest
gap came from seed 264. Equally weighted step-80 means put hybrid first order,
dynamic reproducibility, and AdamW on the descriptive loss–state frontier
for this grid. [Full-precision paired results](evidence/task025b_v6_paired_comparisons.csv)

## Rank, basis, and selected moment behavior

The five refreshing arms had 12 selected matrices, three refreshes and
four seeds each. Every change in rank or basis digest reset both selected
moments and the age counter. Unchanged rank and basis preserved the
moments and age. Common AdamW state continued across refreshes. The byte,
rank, and age ledgers confirmed the scheduled transitions.

| Refreshing arm | Rank increases | Rank decreases | Same-rank basis changes | Resets | Preserved |
| --- | --- | --- | --- | --- | --- |
| `rank4_refit` | 0 | 0 | 144 | 144 | 0 |
| `dynamic_repro` | 50 | 50 | 43 | 143 | 1 |
| `dynamic_pooled` | 57 | 60 | 27 | 144 | 0 |
| `dynamic_random_r1` | 59 | 68 | 17 | 144 | 0 |
| `dynamic_random_r2` | 64 | 59 | 21 | 144 | 0 |

Dynamic reproducibility made 100 genuine rank changes, 50 increases and
50 decreases, along with 43 same-rank basis changes. Together those events
reset selected state 143 times. One live basis was preserved under the
recorded candidate-cutoff-tie fallback. Rank-4 refit performed 144
same-rank basis changes and resets, illustrating that fixed rank can
still incur the full selected-state reset cost. The states and candidate
diagnostics describe the realized interventions. A dedicated ablation
would be required to explain the effect of resets on loss.
[Matrix transition ledger](evidence/task025b_v6_rank_and_reset_history.csv) ·
[Refresh and calibration contract](task024_dynamic_optimizer_and_recovery.md#refresh-and-calibration)

## Calibration, wall time, and CPU accounting

Step-0 shared calibration took 0.422
seconds in total across four actual jobs. Each consuming arm's standalone
clock adds its seed's shared startup cost to the isolated runner clock.
The continuation refresh fraction uses extraction, fitting, scoring,
allocation, candidate overhead, and the refresh transaction divided by
those phases plus forward/backward, clipping, and optimizer time. The table
uses equal-seed means. Validation, checkpoint I/O, and diagnostics are
available in the disjoint wall ledger.

| Arm | Isolated wall (s) | Standalone wall (s) | Refresh compute (s) | Refresh share of compute | Fixed loss target reached |
| --- | --- | --- | --- | --- | --- |
| `fixed_repro` | 2.541 | 2.647 | 0.000 | 0.0% | 4/4 |
| `rank4_refit` | 2.924 | 3.030 | 0.202 | 23.7% | 1/4 |
| `dynamic_repro` | 3.777 | 3.883 | 0.247 | 21.7% | 2/4 |
| `dynamic_pooled` | 4.051 | 4.156 | 0.161 | 15.0% | 2/4 |
| `dynamic_random_r1` | 3.959 | 4.064 | 0.196 | 15.1% | 0/4 |
| `dynamic_random_r2` | 3.193 | 3.299 | 0.096 | 10.8% | 0/4 |
| `residual_tail` | 2.497 | 2.602 | 0.000 | 0.0% | 0/4 |
| `hybrid_first_order` | 3.242 | 3.242 | 0.000 | 0.0% | 0/4 |
| `restarted_adamw` | 2.894 | 2.894 | 0.000 | 0.0% | 3/4 |

R1/R2 continued to extract A/B/C for matched observations. Mean extraction
per continuation was 0.053
seconds for R1 and 0.048
for R2. Those numbers include the parity work in the frozen experiment.
Time to quality uses the first evaluated point at or below that seed's
fixed step-80 loss. Dynamic reproducibility reached it at step 80 for seed
260 at 4.131 s and seed 264 at 5.233 s on the standalone clocks, later
than the fixed arm's 2.270 s and 3.324 s in those seeds. The other two seeds
did not reach the target. At the observed mean step-80 loss and standalone
wall times, full AdamW was faster and finished lower than dynamic
reproducibility while consuming more optimizer state. These timings reflect
sequential execution under the recorded host conditions.

The runner charged 25.390 s for warm preparation
and 319.605 s for continuation, replay and
scheduled reporting, totaling 344.995 s.
The archived monitor reported 353.460 s
including the final read-only checks. Continuation used
278.338
aggregate CPU seconds (234.964 user and
43.373 system). Per-arm CPU time and
warm-start CPU time were unmeasured. Peak scientific process RSS was
365,297,664 B and the scientific
archive used 66,219,494 B. Instantaneous
baseline RSS was unavailable. Process peaks include the runner and data
path and do not establish optimizer-attributable peak training memory.
[Timing ledger](evidence/task025b_v6_wall_timing.csv) ·
[Recorded resources](evidence/task025b_v6_provenance.json)

## Preregistered decision and limitations

| Advancement criterion | Recorded outcome |
| --- | --- |
| Engineering gates pass with the full cohort | Pass |
| Genuine dynamic rank change | Pass |
| Negative mean step-80 difference against both primary comparators | Pass |
| Favorable for at least three of four seeds against fixed reproducibility | Fail (2/4) |
| Favorable for at least three of four seeds against rank-4 refit | Pass (3/4) |
| Overall scientific advancement | **FAILED** |

Treat each frozen model initialization as one observation conditional
on the shared corpus and schedules. Evaluations, calibration windows,
matrices and random draws are repeated measurements within those seeds.
The reported dispersion is descriptive. The protocol did not preregister
a significance or equivalence test. Four seeds, one capped corpus, the
87,616-parameter model, short continuations, and one CPU stack constrain
generalization to other workloads and hardware. The study supplies
validation evidence only.

The historical v0.1.0 fixed-selector study found exploratory mean gains
over equal-state pooled and random references and a quality gap to AdamW.
Its reused controls and two plans per seed constrain its uncertainty.
Task 016 found sensitivity to seed, plan and training schedule. Task 015
passed its FP32 loss gates and failed its strict parameter-distance gates.
These results use distinct cohorts or measurements and provide context for
the current failure. [Task 018](task018_strong_baselines.md) ·
[Task 016](task016_independent_seed_study.md) ·
[Task 015](task015_column_isotropic_optimizer.md)

## Verification scope and future work

Four saved warm-start replay receipts reported exact numerical equality.
Five designated seed-260 step-40 recovery receipts reported exact equality
for rank-4 refit, dynamic reproducibility, dynamic pooled, R1 and R2.
Local Task 025B verification recorded equality checks for model weights,
selected and common moments, ranks, bases, ages, RNG states, batch cursor,
refresh history and validation outputs. Timing and RSS were outside the
numerical equality comparison. The external reviewer independently
recomputed the archived JSON/CSV findings and reviewed the replay receipts.
External checkpoint-binary loading and tensor comparison were outside that
review. Task 026 independently rechecks public records and retained payload
hashes. Hashes verify retained bytes against the archived identities.
[Verification provenance](evidence/task025b_v6_provenance.json) ·
[Reproduction instructions](reproducibility.md#task-025b-public-record-audit)

Retain fixed reproducibility as the matched-budget reference. A separately
preregistered follow-up could compare controlled reset policies, test longer
horizons and more model seeds, and measure peak memory and timing with
controlled instrumentation. Any such work would require a fresh design and
cohort. The v6 result remains the final result for its frozen experiment.
[Release decision](task026_release_decision.md)
