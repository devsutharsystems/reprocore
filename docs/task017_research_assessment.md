# ReproCore Task 017 · Consolidated research assessment

Paths marked **local-only** refer to the original experiment archive. The
public release excludes the original experiment data.

## Executive summary

ReproCore measures repeatable gradient geometry and implements two fixed-subspace
optimizers with exact CPU checkpoint replay under tested configurations. The
WikiText-2 pilot found substantial alignment against its isotropic null. A
reproducibility-aligned selector captured more held-out gradient energy than
pooled energy on average, with sign changes across seeds and sampling plans.
The historical official-test comparison was materially smaller than the first
multi-seed validation result. That test split has already been scored.

The optimizer results are weaker. At equal persistent state, the column-isotropic
reproducibility arm beat pooled energy in 6/6 historical canonical blocks and 7/12
fresh blocks. The equal-seed loss difference fell from −0.006484445 to
−0.000732026 nats/token. The fresh cohort changed the model initialization and
shuffle, both calibration draws, and the continuation schedules. Full AdamW
achieved lower validation loss than both projected arms in every fresh block.
The projected methods reduce persistent optimizer tensor storage by **68.64%**
(coordinatewise) and **70.18%** (column-isotropic). Task 016 recorded slower
optimizer calls for both projected arms, and the available process RSS cannot
isolate method-specific peak memory.

**Decision for Task 018** · Run the strong-baseline and tail-ablation study
(Option A). Establish whether the selected adaptive update improves on first-order
alternatives and whether gradient-informed subspaces outperform a matched random
subspace. The current evidence does not warrant basis refresh, rank redistribution,
or state transport.

## Objective, implementation and timeline

The original question was whether reproducibility across sampled minibatches can
identify where limited optimizer state is most valuable. The experiments fit
one left basis per selected matrix at a warm-start checkpoint, then hold each
basis and rank fixed. They store adaptive moments inside that subspace and add
a first-order update in its orthogonal complement. Common parameters retain
ordinary AdamW. The broader allocation hypothesis requires evidence about
changing or redistributing state over training. The current implementation has
no rank adaptation, basis refresh, or state transport.
[Projected optimizer](../reprocore/optim/fixed_subspace.py)

| Task | Contribution | Evidentiary role |
| --- | --- | --- |
| 001 | Small decoder-only Transformer with causal self-attention, learned positions, MLPs and optional tied embeddings | Controlled, testable model implementation |
| 002 | Deterministic UTF-8 byte tokenizer, document splitting, shifted targets and seeded loaders | Reproducible inputs. WikiText-2 subsequently used its own official split and article-local windows |
| 003 | Token-weighted validation, AdamW, clipping, CPU and accelerator device paths, structured metrics | Reference pipeline and smoke runs |
| 004 | Atomic checkpoints, optimizer state, data cursor and RNG preservation, exact CPU continuation tests | Engineering replay under matched conditions |
| 005 | FP32 projection gradients, SVD rank diagnostics, principal angles and isotropic null | Measurement and synthetic sanity check |
| 006 | One WikiText-2 training trajectory and matched validation minibatch pairs at steps 40 and 80 | Exploratory recurrence against the chosen null |
| 007 | Principal-direction selector, average-gradient and A-only diagnostics, later pooled-energy comparator | Held-out gradient prediction on one reused model |
| 008 | Three fresh training seeds under one frozen validation plan | Positive mean prediction across all three initializations under that plan |
| 009 | Validation selection and frozen official-test gradient scoring on the same models | Historical transfer check with a smaller mean and a negative seed |
| 010 | Reused two A/B plans with a common new validation C plan | Matched selection-plan sensitivity |
| 011 | Three A/B × three C plans on the original models | Crossed sampling sensitivity with correlated observations |
| 012 | Coordinatewise fixed-subspace Adam plus residual SGD tail | Single-block feasibility and tensor storage |
| 013 | Three reused warm starts, two calibration plans and two schedules | Matched selector study with mixed wins |
| 014 | Two Haar controls with the same spans and a common schedule | Coordinate orientation changes optimization outcomes |
| 015 | Column-isotropic second moment and repeated rotation controls | Exact-arithmetic equivariance, stable FP32 loss and failed parameter gates |
| 016 | Three fresh warm starts, new calibration and schedules | Smaller, mixed selector effect with consistently better full AdamW loss |

The infrastructure supports controlled comparisons and reruns under tested CPU
conditions. Dedicated loader RNGs, global Python/NumPy/PyTorch RNG preservation,
configuration and metrics hashes, and atomic saves protect execution fidelity.
The exact replay tests cover data order, numerical metrics, model and optimizer
state. Accelerator and cross-platform bitwise reproducibility remain unverified.
[Model](../reprocore/models/transformer.py) · [Data and training documentation](../README.md) ·
[Checkpoint tests](../tests/test_checkpoint.py)

## Provenance and verification scope

Paths below are relative to `results/`. The audit reads the original measured
records, subtracts the recorded arm measurements before aggregation, and writes
only to `task017_research_assessment/`. It checks the intended primary archives
and the named sensitivity records. It hashes checkpoint and basis files against
available seals and checks train/validation Parquet bytes against saved manifests.
The official test shard was checked for presence by metadata only. Task 009's
saved gradient records were read and its six measurement shards checked against
the archived index. No model training, gradient extraction, validation forward
passes, optimizer continuations, dataset downloads, or official test evaluation
were performed. The separate Task 015 endpoint distance check reads saved
parameters and performs arithmetic only.

| Task | Primary saved observations | Checkpoint and dataset status | Verification and limits |
| --- | --- | --- | --- |
| 001–004 | `adamw_tiny/{metadata.json,metrics.jsonl}`, `adamw_mps_smoke/{metadata.json,metrics.jsonl}`, versioned code/tests | Synthetic inputs in config/metadata. No canonical smoke-run checkpoint in these directories | Verified Git history and current tests. Project test results and smoke logs are engineering evidence |
| 005 | `gradient_sanity/task005.json` | Synthetic inputs and fresh initialization described in artifact | Recomputed overlaps from cosines. Individual legacy null draws and gradient matrices are unavailable |
| 006 | `task006_final/raw_pairs.json` with `analysis_config.json`, `training_manifest.json`, `dataset_manifest.json` | Both step snapshots and both permitted shards present and hash-checked | Recomputed pair overlap summaries and empirical tails from recorded draws |
| 007 | `task007_predictive_pooled/raw_measurements.json`, also original `task007_predictive/` | Task 006 snapshots and WikiText-2 shards present | Verified experiment and sampling plan hashes. Recomputed pooled and average-gradient matches from the pooled archive |
| 008 | `task008_multiseed/experiment/raw_measurements.json`, seed training manifests, `frozen_inputs.json` | Six canonical checkpoints at steps 40/80 | Verified checkpoint and protocol/plan/manifest hashes. Recomputed seed, triplet and Transformer-block estimates |
| 009 | `task009_heldout_test/experiment/raw_measurements.json` and six indexed `raw_seed-*_step-*.json` files | Reuses Task 008 snapshots. Official test shard present by metadata | Verified saved measurement, split-plan and checkpoint hashes. Historical test claim only |
| 010 | `task010_sampling_sensitivity/experiment/raw_measurements.json`, `validation_c_plan.json`, `selection_plan_references.json` | Reuses Task 008 snapshots and train/validation corpus | Verified frozen input and checkpoint hashes. Recomputed common-index and own-cohort results |
| 011 | `task011_multiplan_predictive/{primary,secondary}/raw_measurements.json`, six plans and `sampling_audit.json` | Reuses Task 008 snapshots and train/validation corpus | Verified frozen input and checkpoint hashes. Recomputed balanced, complete-cell and pairwise-valid estimates |
| 012 | `task012_fixed_subspace/run/raw_results.json`, three individual arm records, `state_memory.csv`, `runtime.json` | Task 008 warm start and all three arm endpoints archived | Verified sealed inputs and snapshots. Basis hashes and endpoint states are available. No standalone calibration basis bundle |
| 013 | `task013_optimizer_study/run/raw_results.json`, per-run `result.json`, `state_memory.csv`, `runtime.json` | Task 008 warm starts and canonical continuation endpoints present | Verified protocol and raw-record runtime hash, calibration provenance and snapshots. No standalone calibration basis bundle |
| 014 | `task014_orientation_study/run/raw_results.json` and per-run records, prepared manifests and bases | Task 008 warm starts, six basis bundles and 36 endpoints present | Verified seals for protocol, raw records, prepared input and binary bundles. Full references reused from Task 013 |
| 015 | `task015_column_isotropic_study/run/raw_results.json`, per-run records, `parameter_differences.csv`, `numerical_invariance.csv`, `state_accounting.csv` | Task 008 warm starts, six basis bundles and all endpoints present | Verified protocol, prepared input, snapshots and archived AdamW reference. The standalone raw-result file has no runtime digest in this phase, so endpoint fields were cross-checked against per-run records |
| 016 | `task016_independent_seed_study/run/raw_results.json`, per-run records, `state_tensors.csv`, `runtime.json` | Six fresh warm-start checkpoints, six basis bundles and 30 endpoints present | Verified sealed pre-training protocol, checkpoint lock, raw results, calibration archive and snapshots |

All major primary measurements were recoverable. Gradient tensors and singular
vectors from Tasks 005–011 were not archived, so the audit cannot recalculate
individual C capture from its original tensors or rerun each gradient SVD.
Raw token logits and isolated per-method RSS were also unavailable. The recorded
null draws for Task 006 and method-specific C captures for Tasks 007–011 are
the lowest-level numerical evidence used here. Historical checkpoint replays,
preparation-time checks and freeze chronology are evidenced by saved manifests
and code. Local hash agreement establishes consistency with those records and
cannot independently date an experiment. Task 015 records two rejected
preflight attempts caused by a truncated historical-results hash and a mistyped
starting revision corrected to `d114e85`. No recorded outcome came from those
attempts. [Task 015 protocol notes](task015_column_isotropic_optimizer.md) ·
Source inventory (local-only, `../results/task017_research_assessment/source_inventory.csv`) ·
Hash checks (local-only, `../results/task017_research_assessment/hash_verification.csv`) ·
Missing evidence (local-only, `../results/task017_research_assessment/missing_evidence.json`)

## Gradient geometry and prediction

For a linear weight with shape output × input, Task 005 differentiates the scalar
next-token loss with respect to each projection weight. Each extracted `G` is
an unclipped matrix from a separate graph at frozen FP32 weights in evaluation
mode. This measures a gradient's output-side span. It does not measure the
covariance of a stacked population of per-example gradients. The reduced SVD
keeps resolved singular directions above
`max(shape) × eps(FP32) × largest singular value`. The effective rank is
capped by the request and numerical rank. Singular-value scaling helps avoid
range problems. Zero, nonfinite, insufficient-rank and near-tied cases are
recorded or rejected according to the study and selector. A tied selection
cutoff cannot identify a unique span.

For orthonormal bases `U_A` and `U_B`, the singular values of `U_Aᵀ U_B` are
principal-angle cosines. The squared projector overlap is the sum of their
squares, normalized by the smaller effective rank. For independent isotropic
subspaces of ranks `r_A` and `r_B` in `d` dimensions, the expected unnormalized
overlap is `r_A r_B/d`, since `E[P_B] = (r_B/d)I`. Seeded Gaussian QR draws
estimate the corresponding comparison distribution. For Task 006 the empirical
upper tail is `(1 + draws at or above observed overlap) / (1 + draws)`,
with a floor of 1/257 for 256 draws. Tail counts describe the geometric null and
correlated rows. They do not test against a network- or data-matched null.
[Gradient extraction](../reprocore/analysis/gradients.py) ·
[SVD and rank](../reprocore/analysis/subspace.py) ·
[Principal angles](../reprocore/analysis/principal_angles.py) ·
[Null model](../reprocore/analysis/null_model.py)

### Task 006 · Recurrent directions against the recorded null

| Requested rank | Step 40 mean normalized overlap | Step 80 mean normalized overlap | Matched simulated-null mean | Pairs above null mean at each step |
| ---: | ---: | ---: | ---: | ---: |
| 2 | 0.4078 | 0.4770 | 0.0312 | 144/144 |
| 4 | 0.4938 | 0.5807 | 0.0572 | 144/144 |
| 8 | 0.5808 | 0.6264 | 0.1167 | 144/144 |

For rank 2, 143/144 matrix-pair rows at each step have a recorded-null upper
tail at most 0.05. Ranks 4 and 8 have 144/144 at each step. These 144 rows are
12 pairs × 12 matrices from **one** model (seed 172), with matched plans across
checkpoints and possible article reuse across pairs. The result establishes
strong non-isotropic overlap under this geometry. Shared model structure,
token statistics and corpus dependence can produce it. The design cannot
determine whether training creates the recurrence, whether it generalizes across
corpora, or whether it improves an optimizer. Task 005 measured mean overlap
0.5739 versus a 0.0759 simulated null over 24 synthetic matrix-pair rows
(23 above the null mean), providing a synthetic sanity check. Task 006 raw pairs (local-only, `../results/task006_final/raw_pairs.json`) ·
Task 005 sanity records (local-only, `../results/gradient_sanity/task005.json`)

### Task 007 · The compared selectors

With candidate ranks up to 8, form leading resolved left subspaces on A and B.
Using the singular vectors of `U_Aᵀ U_B`, pair the principal directions
`a_i` and `b_i`. For positive cosine, the midpoint direction `a_i + b_i` is
an eigenvector of `P_A + P_B` with eigenvalue `1 + cos(θ_i)`. The leading
resolved midpoints span a maximizer of `tr(P(P_A + P_B))` among rank-`k`
orthogonal projectors P, with QR returning an orthonormal basis. The
implementation checks gradient candidate cutoffs, selected cosine size and
the selected principal cutoff. Low rank or ties can yield unavailable estimates.

The pooled-energy baseline takes the leading `k` left singular vectors of
`[G_A G_B]`, equivalently the leading eigenspace of
`G_A G_Aᵀ + G_B G_Bᵀ`. It optimizes total A/B captured energy, with larger
gradient energies carrying more influence. The separate average-gradient
diagnostic takes an SVD of `(G_A + G_B)/2`, whose cross-terms permit cancellation.
The selectors therefore optimize different training-sample quantities even
when given identical A/B data and the same selected rank. In particular, the
reproducibility selector compares candidate projectors and does not weight
their directions by singular energy.

Capture is `‖Uᵀ G_C‖²_F / ‖G_C‖²_F`. The paired difference is
`100 × (capture_repro − capture_pooled)` in percentage points
(pp). At step 80/rank 2, Task 007 found +5.824 pp versus pooled, with 9/10
complete triplets favorable, and +11.722 pp versus the average-gradient
diagnostic. At step 40/rank 4 the corresponding pooled difference was −0.846 pp.
The early pilot informed the later choice of endpoint, rank and baseline.
[Selector source](../reprocore/analysis/predictive.py) ·
Task 007 pooled raw observations (local-only, `../results/task007_predictive_pooled/raw_measurements.json`)

### Tasks 008–011 · Strength and sensitivity of held-out capture

Primary comparisons below use step 80 and selected rank 2. Means average
complete matrix pairs within a triplet, then complete triplets within a
seed/plan cell, then cells within seeds and seeds equally where applicable.
SD is the sample SD of seed means using denominator `n − 1`. Positive favors
reproducibility. The Task 010 S8 and S9 rows use their exact common complete
index set.

| Study and evaluation | Seed 180 | Seed 182 | Seed 184 | Equal-seed mean (pp) | Seed SD (pp) | Favorable conditions |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| 008 · Frozen validation | +3.981 | +7.844 | +3.051 | **+4.959** | 2.542 | 21/35 complete triplets |
| 009 · Historical official test | −1.732 | +0.590 | +3.279 | **+0.713** | 2.508 | 19/36 complete triplets |
| 010 · S8 with common validation C | −0.476 | +5.710 | +2.779 | **+2.671** | 3.094 | 2/3 seed means |
| 010 · S9 with common validation C | +2.304 | −0.694 | +2.786 | **+1.465** | 1.885 | 2/3 seed means |
| 011 · Crossed validation, balanced | +1.739 | −0.416 | +3.705 | **+1.676** | 2.061 | 22/27 cells, 166/297 cell-triplets |

- **Task 008.** Seeds 180/182/184 favored reproducibility in 6/12, 9/12,
  and 6/11 complete sampling triplets. One matrix failure removed seed 184's
  remaining triplet. Across complete triplets, the seed-equal means for
  Transformer blocks 0 and 1 were +4.588 and +5.330 pp. Block 0 seed means were
  +1.043, +7.457, +5.263 pp, and block 1 seed means were +6.919, +8.232,
  +0.840 pp. The full per-triplet table includes 14 negative complete results.
  Task 008 raw archive (local-only, `../results/task008_multiseed/experiment/raw_measurements.json`)

- **Task 009.** Saved test gradient captures averaged 68.878% and 68.165% on official test C. Validation provided
  A/B. The saved protocol conditioned on earlier validation findings and reused
  the same three checkpoints. Both A/B source draws and C sampling changed
  relative to Task 008, so the decrease cannot be attributed to distribution
  shift alone. These historically observed official-test results cannot serve as
  a fresh unbiased confirmation of a subsequent method.
  Task 009 frozen protocol (local-only, `../results/task009_heldout_test/evaluation_protocol.json`)

- **Task 010.** Both original A/B plans were rescored on the same new
  validation C per triplet. The matched S8−S9 contrast was +1.206 pp
  (sample seed SD 4.710), with seed contrasts −2.779, +6.403 and −0.007 pp.
  Using S9's own eligible set would yield +1.692 pp and changes the estimand.
  Only changing A/B on matched C directly informs selection sensitivity. The
  historical contrasts change C population or plan and may change eligibility.
  Task 010 matched records (local-only, `../results/task010_sampling_sensitivity/experiment/raw_measurements.json`)

- **Task 011.** Each seed has 12 attempted indices, three A/B and three C
  plans, and 12 matrices per cell-triplet. A balanced index requires a valid
  pair for all 12 matrices in all nine cells of that seed. One A/B cutoff tie
  affects all three C matches. Three ties caused nine invalid matrix pairs
  out of 3,888 and removed 27/324 cell-triplets under balance. The remaining
  seed index counts were 12/11/10. The 27 cell means ranged from −2.907 to
  +7.402 pp, with five negative. The balanced cell-triplet range was −15.703
  to +33.954 pp, with 131 negative. Allowing cell-complete triplets gave +1.604 pp
  (21/27 cells, 174/315 cell-triplets). Allowing any valid matrix pair gave
  +1.651 pp (21/27 cells, 181/324 cell-triplets). Changing A/B at fixed C
  switched signs in 4/9 seed–C strata. Changing C at fixed A/B switched signs
  in 2/9 seed–A/B strata. A/B fits and C gradients recur across cells, the same
  corpus and plans are used by every seed, and articles recur across triplet
  indices. The outcomes provide 3 independent model initializations under these
  conditions. The 27 cell means and 297 balanced cell-triplets are repeated
  observations. The secondary step 80/rank 4 comparison was +3.433 pp, with
  26/27 favorable cells. Early checkpoint cohorts had more cutoff failures.
  Task 011 sampling audit (local-only, `../results/task011_multiplan_predictive/sampling_audit.json`) ·
  Task 011 raw primary records (local-only, `../results/task011_multiplan_predictive/primary/raw_measurements.json`)

Held-out gradient capture is a geometric prediction about one gradient at
frozen weights. It ignores the direction and scale of a reconstructed adaptive
step, covariance of optimizer history, the tail, parameter coupling, curvature,
and trajectory divergence. No conversion from capture pp to validation
nats/token is justified here. The ranks also differ between the primary
gradient studies (2) and optimizer studies (4).
Gradient seed export (local-only, `../results/task017_research_assessment/gradient_seed_evidence.csv`) ·
Triplets, cells and secondary estimates (local-only, `../results/task017_research_assessment/recomputed_metrics.json`)

## Matched optimizer experiments

Use the step-40 token-weighted validation cross-entropy. For each matched block,
**Δ = loss(reproducibility) − loss(pooled)** in nats/token. Negative favors
reproducibility. The seed mean averages its matched blocks, then the cohort
weights the seed means equally. Sample SD uses the seed-level denominator
`n − 1`. Full-reference gaps subtract the matched full AdamW loss from each
projected arm's loss. Positive gaps favor AdamW.

| Cohort and orientation | Independent model seeds in cohort | Conditions per seed | Seed Δ values in seed order | Mean Δ | Seed SD | Repro wins (seeds, blocks) | Best to worst block Δ |
| --- | --- | --- | --- | ---: | ---: | --- | --- |
| 012 feasibility | 180 | 1 plan × 1 schedule | −0.009780 | −0.009780 | — | 1/1, 1/1 | −0.009780 |
| 013 coordinatewise | 180, 182, 184 | 2 plans × 2 schedules | −0.007164, −0.008925, +0.002044 | −0.004681 | 0.005891 | 2/3, 7/12 | −0.019777 to +0.012896 |
| 014 coordinatewise canonical | 180, 182, 184 | 2 plans × 1 schedule | −0.007617, −0.004481, −0.007061 | −0.006386 | 0.001674 | 3/3, 4/6 | −0.019777 to +0.004543 |
| 014 coordinatewise Haar A | Same models | Same two blocks | −0.004743, −0.013400, −0.008814 | −0.008986 | 0.004331 | 3/3, 6/6 | −0.015210 to −0.000267 |
| 014 coordinatewise Haar B | Same models | Same two blocks | −0.010682, −0.008284, −0.004492 | −0.007819 | 0.003121 | 3/3, 6/6 | −0.016147 to −0.004222 |
| 015 column-isotropic canonical | 180, 182, 184 | 2 plans × 1 schedule | −0.006465, −0.011038, −0.001950 | −0.006484 | 0.004544 | 3/3, 6/6 | −0.011935 to −0.001804 |
| 015 column-isotropic Haar A | Same models | Same two blocks | −0.006465, −0.011038, −0.001946 | −0.006483 | 0.004546 | 3/3, 6/6 | −0.011935 to −0.001804 |
| 015 column-isotropic Haar B | Same models | Same two blocks | −0.006465, −0.011038, −0.001948 | −0.006484 | 0.004545 | 3/3, 6/6 | −0.011935 to −0.001804 |
| 016 column-isotropic canonical | 186, 188, 190 | 2 plans × 2 schedules | +0.000392, −0.001746, −0.000842 | −0.000732 | 0.001073 | 2/3, 7/12 | −0.003618 to +0.000922 |

There were zero exact ties and no missing primary pairs in these archives.
Task 012's three losses were 2.801799, 2.811579 and 2.756677. It establishes
feasibility from one checkpoint, calibration and schedule. In Task 013, seeds
180, 182 and 184 had 2, 4 and 1 reproducibility wins across their four blocks.
When one condition was held fixed, varying the calibration switched the winning
selector in 3/6 comparisons and varying the schedule switched it in 1/6.
The largest absolute Δ changes were 0.024320 and 0.027042 nats/token.
Task 014's six canonical endpoints per selector reproduce the matching Task 013
schedule-1 losses, so the canonical rows add no new independent model or
schedule. The two Haar variants are paired perturbations within those conditions.
All matched losses and reference gaps (local-only, `../results/task017_research_assessment/optimizer_blocks.csv`) ·
Seed evidence (local-only, `../results/task017_research_assessment/optimizer_seed_evidence.csv`)

| Canonical cohort | Mean losses, Repro / pooled / full AdamW | Mean gaps from full, Repro / pooled | Blocks where full beat Repro / pooled |
| --- | --- | --- | --- |
| 012 | 2.801799 / 2.811579 / 2.756677 | +0.045122 / +0.054902 | 1/1 / 1/1 |
| 013 | 2.828983 / 2.833664 / 2.811815 | +0.017168 / +0.021849 | 10/12 / 8/12 |
| 014 | 2.828844 / 2.835230 / 2.804842 | +0.024002 / +0.030388 | 6/6 / 6/6 |
| 015 | 2.831685 / 2.838170 / 2.804842 | +0.026843 / +0.033328 | 6/6 / 6/6 |
| 016 | 2.841038 / 2.841770 / 2.826040 | +0.014997 / +0.015730 | 12/12 / 12/12 |

Full AdamW uses fresh moments under the same ordered continuation batches and
validation budget within each comparison. A Task 013 or 016 full reference can
serve both calibration plans at a fixed seed/schedule because it uses no basis.
Tasks 014–015 compare against the three archived Task 013 schedule-1
references. In Task 014 Haar A, one reproducibility arm beat full AdamW.
Across the remaining rotated comparisons, full beat both projected arms.
Full AdamW is a meaningful higher-state accuracy reference, and the studies
lack an equally strong comparator with a similar state budget.
Task 013 raw records (local-only, `../results/task013_optimizer_study/run/raw_results.json`) ·
Task 015 archived full reference (local-only, `../results/task015_column_isotropic_study/full_adamw_reference.json`) ·
Task 016 raw records (local-only, `../results/task016_independent_seed_study/run/raw_results.json`)

### Historical and fresh column-isotropic cohorts

Task 015 reused earlier initializations/shuffles 180/181, 182/183 and 184/185,
calibration seeds 220/221 and schedule seed 230, with two within-seed canonical
blocks. Task 016 used 186/187, 188/189 and 190/191, calibration seeds 222/223
and schedules 232/233, with four within-seed blocks and canonical bases only.
Both followed the same warm-start training recipe, fixed optimizer update,
eligible matrices, calibration size (two eight-window gradients per plan),
selected rank 4, tail scale 1, 40-update continuation and validation set. Each
schedule excludes the exact calibration indices for its two plans, so new
calibration windows also change the eligible scheduling pool. Historical
references were archived and were rerun on fresh models/schedules in Task 016.
Both cohorts used 209,088 projected-state bytes and 701,072 for full AdamW.

Task 015's mean absolute canonical Δ change across calibration plans was
0.003775 nats/token, with no winner changes in three comparisons and no
second schedule. Task 016's was 0.001068 across calibration and 0.001401
across schedule, with 1/6 and 3/6 sign reversals respectively. The fresh
effect is smaller and mixed. Its observed seed SD is lower as well. The design cannot isolate whether initialization, A/B plan, schedule,
or interactions caused the change. Keep the two estimates separate.
[Historical design](../configs/wikitext2_column_isotropic_study_v1.json) ·
[Fresh design](../configs/wikitext2_independent_seed_study_v1.json)

### Independence and uncertainty

The unit for claims about new initializations is the separately initialized
warm-start model and its training shuffle. Calibration, schedules, matrices,
orientations, and checkpoints are repeated conditions. The corpus, model class,
and most settings are shared. Task 012 uses one Task 008 seed. Tasks 013–015
reuse all three Task 008 seeds. Task 016 adds three new independent model
initializations under a changed protocol. The sample SD summarizes the observed
three seed means in each cohort. No p-values or confidence intervals are
reported for the optimizer advantage. The small number of independent
initializations and the exploratory design leave both effect size and sign
uncertain outside the measured conditions.

## Orientation and numerical invariance

For a fixed basis U, let H = UᵀG. Both optimizers keep a first moment M in
these coordinates and reconstruct an adaptive direction in the full parameter
space. They add the residual first-order tail G − UUᵀG, scaled by the frozen
tail coefficient. Coordinatewise Adam updates its second moment with H²
element by element. After a general rotation UQ, elementwise squaring of
QᵀH does not transform the second moment in a way that cancels in the
reconstruction. Signed permutations preserve this update in exact arithmetic.
Consequently, coordinatewise A/B comparisons change both selected span and
the coordinate system governing adaptive scaling. The Haar controls vary
only orientation for each selected span.

Column-isotropic Adam averages the squared coordinates per column, so its
second moment input is ‖H[:,j]‖²/r. With a fixed orthogonal Q, H and M transform
by Qᵀ, and the second moment, bias-correction factors and denominator per
column are unchanged. Starting from zero moments, induction gives an
identical reconstructed update in exact arithmetic. The basis projector,
tail and decoupled decay also agree. At rank one the two adaptive rules
coincide in exact arithmetic. The argument assumes the same trajectory and
fixed, exactly orthonormal bases. It does not establish strict FP32 parameter
identity, stability during basis refresh, or a valid transport rule.
[Update code](../reprocore/optim/fixed_subspace.py) ·
[Equation and synthetic tests](../tests/test_column_isotropic_optimizer.py)

| Rotation diagnostic | Task 014 coordinatewise | Task 015 column-isotropic |
| --- | ---: | ---: |
| Mean absolute per-arm loss shift | 0.004621610 | 0.000000592 |
| Largest absolute per-arm loss shift | 0.012500238 | 0.000008496 |
| Mean absolute shift in paired Δ | 0.007093110 | 0.000001171 |
| Largest absolute shift in paired Δ | 0.013323294 | 0.000008861 |
| Winner reversals versus canonical | 4/12 | 0/12 |

The coordinatewise orientation effect can exceed the canonical selector
difference. Task 015 materially reduced loss sensitivity on the matched
historical models and schedule. The adaptive statistic changed too, so mean
loss differences across the two optimizer variants combine both effects.

| Task 015 frozen criterion | Tolerance | Observed maximum | Pass / attempted |
| --- | ---: | ---: | ---: |
| Absolute validation-loss shift | 0.00001 | 0.00000849642 | 24/24 |
| Absolute change in paired Δ | 0.00002 | 0.00000886097 | 12/12 |
| Maximum absolute parameter difference | 0.0001 | 0.00305920583 | **0/24** |
| Relative L2 parameter difference | 0.00001 | 0.00027207279 | **0/24** |

Relative L2 divides the concatenated parameter difference norm by the canonical
parameter norm over unique parameters. A read-only FP64 calculation from the
saved endpoints reproduced both parameter failure counts. Two common AdamW key
bias vectors contributed 94.42% to 99.99994% of squared parameter drift.
Adding the same key bias to all keys shifts a query's visible logits by a
constant, which the softmax cancels in exact arithmetic. The saved post-hoc
probes on two endpoints found small FP32 key-bias gradients and negligible
validation changes when swapping the biases. The probes support a largely
functionally redundant source of drift within those examples.

**Correction to Task 015 prose.** With the key biases excluded in the post-hoc
diagnostic, two comparisons exceeded the absolute limit and two exceeded the
relative limit. **One** exceeded both, and three exceeded at least one. The
historical prose says two exceeded both. The row-level diagnostic and direct
snapshot distances agree. All 24 original failures under each frozen parameter
gate remain. Orientation repeatability on fresh seeds, longer horizons,
accelerators and other precisions remains unverified.
Recorded parameter distances (local-only, `../results/task015_column_isotropic_study/run/parameter_differences.csv`) ·
Post-hoc diagnosis (local-only, `../results/task015_column_isotropic_study/run/parameter_drift_diagnosis.json`) ·
Independent snapshot arithmetic (local-only, `../results/task017_research_assessment/snapshot_distance_check.json`)

## Persistent state and compute

The table partitions unique allocated optimizer tensors by the group of
parameters specialized by projection and the common group. The full AdamW
column labels the same 12 matrices as selected solely for accounting.
The common subtotal is already included in the total. The script independently
sums owned storage bytes and checks each tensor against its recorded shape
and dtype. A separate read-only inventory of unique tensor storage in all
135 saved endpoints also matched every recorded model and optimizer total.

| Bytes unless indicated | Full AdamW | Coordinatewise projected | Column-isotropic projected |
| --- | ---: | ---: | ---: |
| Model parameters, separate | 350,464 | 350,464 | 350,464 |
| Selected first moment | 262,144 | 14,336 | 14,336 |
| Selected second moment | 262,144 | 14,336 | 3,584 |
| Selected step counters | 48 | 96 | 96 |
| Common first moment | 88,320 | 88,320 | 88,320 |
| Common second moment | 88,320 | 88,320 | 88,320 |
| Common step counters | 96 | 96 | 96 |
| Common optimizer subtotal | 176,736 | 176,736 | 176,736 |
| Fixed basis | 0 | 14,336 | 14,336 |
| Other persistent optimizer tensor bytes | 0 | 0 | 0 |
| **Total persistent optimizer tensors** | **701,072** | **219,840** | **209,088** |
| Persistent state as fraction of full AdamW | 100% | 31.358% | 29.824% |
| Persistent bytes saved versus full AdamW | 0 | 481,232 | 491,984 |
| Weights plus persistent state only | 1,051,536 | 570,304 | 559,552 |
| Isolated peak RSS by method | Unavailable | Unavailable | Unavailable |

Selected projected counters are int64 and the measured AdamW counters are
FP32. Column-isotropic saves a further 10,752 bytes (4.89% of coordinatewise
optimizer tensor storage), equal to summing 4(r−1)n over selected matrices
with r = 4 and n input columns. The fixed basis counts in each projected
budget. Common state dominates the projected budget. Every arm holds all
weights and trains using full activations and gradients. The accounting
excludes those training tensors, workspace, temporary projections, SVD
allocations, interpreter overhead, and archival files. The tensor savings
are exact for these snapshots. They do not demonstrate process-level memory
savings or larger-model scalability.
Task 013 state accounting (local-only, `../results/task013_optimizer_study/run/state_memory.csv`) ·
Task 015 state accounting (local-only, `../results/task015_column_isotropic_study/run/state_accounting.csv`) ·
Task 016 per-tensor records (local-only, `../results/task016_independent_seed_study/run/state_tensors.csv`) ·
Snapshot storage check (local-only, `../results/task017_research_assessment/snapshot_storage_check.json`)

| Phase | Cal. gradient extraction total (s) | Joint selection and basis fitting total (s) | Per-call optimizer ms, Repro / pooled / full | Validation seconds per arm, Repro / pooled / full | Phase wall (s) | Process peak RSS (bytes) |
| --- | ---: | ---: | --- | --- | ---: | ---: |
| 012 | 0.176 | 0.110 | 1.750 / 1.146 / 0.963 | 2.053 / 1.610 / 2.349 | 8.621 | 297,664,512 |
| 013 | 0.171 | 0.587 | 2.280 / 2.574 / 2.390 | 2.933 / 3.348 / 2.828 | 155.267 | 318,029,824 |
| 014 | 0.126 | 0.268 | 1.092 / 1.106 / archived | 1.447 / 1.476 / archived | 83.143 | 360,333,312 |
| 015 | 0.097 | 0.159 | 1.208 / 1.196 / archived | 1.539 / 1.492 / archived | 88.924 | 360,759,296 |
| 016 | 0.118 | 0.221 | 1.200 / 1.134 / 0.817 | 1.491 / 1.445 / 1.441 | 73.256 | 365,215,744 |

Calibration time comes from one joint cell in Task 012 and six cells per
later study. The selection timer includes the shared SVD and basis work,
plus any diagnostics inside the selection routine. It gives no separate cost
per selector and incurs startup effects. Total calibration wall across six
cells was 0.272 s in Task 015 and 0.361 s in Task 016. Some calibration work
ran in preparation or profiling phases, so these columns should not be
added to reconstruct a specific run-phase wall time. Task 016's measurement
phase was 55.578 s before exports. Mean optimizer calls in Task 016 were
about 47% and 39% longer for Repro and pooled than full AdamW. Per-arm
mean runner wall time was 1.753, 1.686 and 1.666 s respectively.
Validation covered five full evaluations per arm and dominated these
short continuations. The timings came from sequential runs and reflect
order, startup, cache, diagnostics and system load. Process RSS is a
cumulative high-water mark across different arms and can include preparation
and export allocations. It does not identify a per-method peak. Full AdamW
requires no calibration. A practical comparison should include standalone
calibration per method and amortize it over a prespecified horizon.
Recomputed runtime components (local-only, `../results/task017_research_assessment/recomputed_metrics.json`) ·
Task 016 runtime record (local-only, `../results/task016_independent_seed_study/run/runtime.json`)

## Threats to validity

| Limitation | Consequence for a superiority claim |
| --- | --- |
| 87,616 parameters, two layers, width 64, byte vocabulary and one capped WikiText-2 corpus | Strong limit on generalization. Recurrence, rank needs and memory/timing shares may shift with scale, corpus and tokenizer. Larger language models have not been tested |
| 80-step warm start followed by 40 updates (20,480 continuation targets), common validation | A short restart result may depend on transients. The studies do not establish full-training convergence or longer-run accuracy |
| Fresh moments in every arm | Matches restart conditions. Comparisons do not answer how projected methods fare against uninterrupted full AdamW with mature state |
| 12 attention and MLP weight matrices, fixed rank 4 everywhere, fixed basis | Geometry and state allocation for other parameters, ranks, later checkpoints and changing gradients are outside the measured intervention |
| Two eight-window calibration gradients, plans and schedules with measured sign changes | Sensitivity materially weakens the case for a reliable advantage. Sparse calibration leaves sample-count effects unknown |
| Historical model reuse, validation-driven protocol choices and official test exposure | Later results on seeds 180/182/184 reuse model information. The historical test outcome and its split cannot certify later tuning without fresh blind evidence |
| Coordinatewise rotation and FP32 endpoint drift | Coordinates confound the earlier selector comparisons. Column-isotropic loss stability on six historical cells is evidence about those cells, while strict endpoint invariance fails |
| Residual first-order tail and common AdamW | Every projected arm benefits from other updates. Without an ablation, the data cannot quantify how much gains come from selected adaptive directions, the tail, or common state |
| Calibration/SVD and projection work, uncontrolled process RSS and timings | The tensor count is measured. Practical memory, runtime and amortization advantages remain unresolved |
| Baseline scope | Pooled energy is a serious matched selector, but equal-state random, lower-cost first-order and different moment structures were untested in training. Higher-state full AdamW wins every fresh block |

## Evidence by hypothesis

| Hypothesis | Assessment | Reason |
| --- | --- | --- |
| H1 · Reproducible gradient structure exists | **Supported within the experimental scope** | Every Task 006 cell had mean overlap far above its geometry-matched isotropic null. A data- or architecture-matched null would answer a stronger question. Raw pairs (local-only, `../results/task006_final/raw_pairs.json`) |
| H2 · Reproducibility predicts held-out energy | **Partially supported** | Positive seed-equal averages under all three primary study protocols coexist with negative seeds, plans and triplets. The historical official-test advantage was +0.713 pp and the crossed validation mean +1.676 pp. Test measurements (local-only, `../results/task009_heldout_test/experiment/raw_measurements.json`) · Crossed measurements (local-only, `../results/task011_multiplan_predictive/primary/raw_measurements.json`) |
| H3 · Reproducibility reliably improves optimizer training at equal persistent state | **Inconclusive** | Canonical cohort means favor reproducibility. The fresh advantage is small, one fresh seed and five blocks favor pooled, and schedule changes switch winners. Historical raw runs (local-only, `../results/task015_column_isotropic_study/run/raw_results.json`) · Fresh raw runs (local-only, `../results/task016_independent_seed_study/run/raw_results.json`) |
| H4 · Projection reduces persistent optimizer state | **Supported within the experimental scope** | Recomputed tensor shapes, counters and bases give 219,840 B and 209,088 B versus 701,072 B. Coordinatewise state (local-only, `../results/task013_optimizer_study/run/state_memory.csv`) · Fresh tensor records (local-only, `../results/task016_independent_seed_study/run/state_tensors.csv`) |
| H5 · Projection improves the practical memory–accuracy tradeoff | **Inconclusive** | The observed methods occupy lower-state, higher-loss points. Full AdamW wins all fresh blocks. Comparable-state alternatives, isolated peak memory and amortized compute are missing. [Fresh endpoints and runtime](task016_independent_seed_study.md) |
| H6 · Dynamic reproducibility-aware allocation is justified | **Not supported by current evidence** | Constant rank and frozen bases leave changing-state utility and transport untested. Fixed-selection mechanism and practical performance still need stronger controls. [Frozen design](../configs/wikitext2_independent_seed_study_v1.json) |

## Missing controls and ablation priorities

| Control | Hypothesis isolated | Requirements and limits |
| --- | --- | --- |
| Equal-state Gaussian–QR random subspace | Does gradient-informed selection beat an arbitrary span at the same budget? | Use the same rank, column-isotropic update, residual tail and common AdamW. Freeze random draws independently of outcomes and report across them as repeated conditions. Capture-only random results in Tasks 007–009 do not answer the training question |
| Fixed pooled and optional A-only energy | Does recurrence add value beyond total A/B energy? Is a second gradient worth computing? | Keep pooled as a strong primary matched baseline. A-only is a separate calibration-cost control. Give each method a fair, prespecified compute accounting |
| Tail-only in the same fitted span | How much does the selected adaptive correction contribute with the same residual projector? | Suppress the reconstructed adaptive update while keeping residual, decay, clipping and common state. Report a storage-matched ablation if the moment allocation is retained and also report the lower storage achievable by dropping unused moments |
| No-projection first order on the 12 selected matrices | Do projection and adaptive state together beat a simpler update costing less? | Apply the prescribed first-order update to those full gradients and keep common AdamW. A shared step size isolates the current intervention, while a fair separately prespecified learning-rate comparison tests baseline competitiveness |
| Reduced-state optimizer with different moments | Is geometry selection preferable to spending similar storage on another adaptive statistic? | Choose a viable factorized or sketched moment rule at or below a stated budget with an explicit parameter partition. Needs verified implementation, fair settings and replay |
| Calibration-count and cost sweep | Is the selector effect limited by noisy A/B estimates, and does extra calibration pay for itself? | Draw nested, prespecified calibration samples under the same source rules. Account for gradients, SVD and any scheduling changes. Measure total cost both as a cold run and after amortization |
| Fixed-rank sweep and optional no-tail arm | Does rank 4 constrain each method, and does the adaptive path work without the residual? | Compare actual bytes per rank. A zero-tail arm tests dependence on residual updates but also stops gradient-driven updates outside the span, so interpret alongside tail-only and full-gradient first order |

These are prospective controls. The saved optimizer studies contain no training
results for random subspaces, tail-only, no projection, or the proposed
different-moment baseline.

## Decision gate

| Option | Scientific gain and falsifiability | Dependencies and cost | Confounding and interpretability | Decision |
| --- | --- | --- | --- | --- |
| A · Strong baselines and tail ablation | Directly tests whether the chosen subspace and selected adaptive update add value | Reuse fixed-column runner. Add controlled random, tail-only and first-order branches, check matching and replay. Moderate extra arms and small-model CPU budget | Same warm starts, plans and batches within block. Both positive and negative outcomes localize the mechanism | **Select** |
| B · More independent seeds | Estimates variability and tests the generality of Repro versus pooled | Existing runner. Low implementation burden and runtime proportional to additional seeds | Highly reproducible under a common frozen protocol. A stable difference would leave mechanism and baseline strength unresolved | Postpone until the baseline comparison is worth scaling |
| C · Optimizer-state Pareto study | Tests competitiveness across state budgets, rank, accuracy and compute | Needs strong alternatives, rank grids, fair tuning and isolated resource benchmarks. Moderate to high aggregate runtime | Many coupled choices. Interpretable once the key controls are established | Postpone until Option A narrows the useful comparisons |
| D · Dynamic subspace prototype | Could test whether tracking changing directions adds value | Needs fixed-selection utility plus refresh design, allocation policy, state transport, replay and numerical checks. Highest implementation and compute uncertainty | Couples changes to geometry, state, schedule and kernel costs, making failure difficult to attribute | Defer |
| E · Diagnostic research pivot | Preserves the supported gradient and software contributions | Low additional cost and fully uses the existing archive | Clearly interpretable and reproducible. Leaves a direct mechanism test unperformed | Keep as a fallback if Option A finds no useful optimizer signal |

### Recommended Task 018 design

Freeze one paired, column-isotropic experiment before measuring the new
outcomes. Retain rank 4, the same selected matrices and common AdamW state,
and match full AdamW as a higher-state accuracy anchor. The primary arms are
reproducibility, pooled energy, fixed random with the same allocated state,
reproducibility-span tail-only, and no-projection first order on the selected
matrices. Share the warm start, ordered training batches, initialization of
moments and evaluation for each block. Use independent fresh initializations
and repeated prespecified A/B and continuation draws. Random bases use
predetermined seeds. Any feasibility profiling uses synthetic or separately
designated inputs and stays outside the decision cohort.

Use step 40 for historical comparability and fix a later primary endpoint
before seeing outcomes. Budget the later endpoint and independent-seed count
from a resource profile and the smallest effect that would justify practical
cost, then freeze both. Retain all blocks and failure reasons. Report all
paired differences by seed, a seed-equal summary, the actually allocated
state, baseline-specific calibration and amortized wall time, and independent
process peak RSS where feasible. The only data splits needed are train and
validation. Verification should include direction/parameter drift and an
independent functional output metric with prespecified tolerances. A functional
check and the strict parameter gate each report their own result.

### Advancement and stopping criteria

These are proposed decision criteria for the future experiment. They were not
applied retroactively to Tasks 001–016.

1. **Validity.** Freeze the complete sample, endpoint, exclusion rules,
   random draws, resource budget and a practically meaningful nats/token
   margin before outcomes. Justify the margin from measurement repeatability
   and the value required to cover the observed cost. Evaluate the same
   token budget and validation set. Missing blocks that compromise the matched
   primary comparison yield an inconclusive gate, with partial records retained.
2. **Mechanism.** Require a practically meaningful later-endpoint advantage
   over both pooled and equal-state random, consistent in direction across the
   prespecified independent seeds and robust to leaving out any one seed.
   A reproducibility advantage over both tail-only and no-projection first
   order supports the contribution of the selected adaptive update. Keep
   contrary calibration and schedule results in the main analysis.
3. **Practical value.** Require that the supported effect persists at the
   later endpoint and survives the stated calibration and runtime budget.
   Verify equal tensor storage where claimed, report lower actual storage
   for simpler alternatives, and use fresh-process peaks for system-memory
   claims. Functional checks bound numerical artifacts separately from
   parameter distances.
4. **Stop or redirect.** If equal-state random or pooled matches or beats
   reproducibility within the prespecified practical margin across seeds,
   the selector-specific optimizer claim is unsupported in that setting.
   If the tail-only or lower-state first-order arm matches or beats the
   projected adaptive arm, the added selected-state machinery has no
   demonstrated value at that budget. If the gains occur only at step 40 or
   disappear once calibration cost is included, defer further optimizer
   complexity. If uncertainty or invalid blocks prevent a decision, report
   an inconclusive result. A clean negative result favors retaining the
   diagnostics and reducing the optimizer scope. Even a positive result would
   leave dynamic allocation dependent on a separate demonstration of useful
   time variation and a validated transport rule.

## Verification and verdict

Starting Git state was clean `main` at `c4aac04`, with 16 task commits.
The active environment used Python 3.12.16 on an arm64 Mac. System Profiler
reported Apple M2 and 8 GB memory. The baseline suite gave 336 passes and
one sandbox skip. The skipped PyTorch shared-memory worker case passed in
an authorized targeted run outside the sandbox. After the six synthetic
audit tests were added, the full sandbox suite gave 342 passes and the same
skip. This verifies all 337 pre-existing tests plus six Task 017 tests across
the two invocations. Ruff lint and formatting and Git's whitespace check
passed. At the end of verification, the three Task 017 source files were
the only uncommitted changes. Task 017 was subsequently committed at
`6721a63`. Results are ignored.

Regenerate the primary output from the saved local archives with
`.venv/bin/python scripts/audit_research_assessment.py`. The command emits
the inventory and hash checks, task metrics, separate seed/block tables,
memory comparison, decision matrix, and missing-evidence and verification
records. It reports missing required paths and preserves independent
studies when inputs are absent. A second regeneration produced identical
primary files. Separately, the audit compared 464 frozen source entries
for Tasks 009–016 against the introducing commits. Exactly 463 matched
those commits, and Task 015's remaining plot/export source matched its
archived freeze copy. The saved export revision records the plot change.
The separate read-only snapshot distance, storage and source checks are
included in the execution verification record.
Machine-readable verification (local-only, `../results/task017_research_assessment/verification.json`) ·
Execution checks (local-only, `../results/task017_research_assessment/execution_verification.json`) ·
Frozen source comparison (local-only, `../results/task017_research_assessment/source_revision_checks.csv`)

ReproCore has demonstrated above-isotropic gradient recurrence on the tested
WikiText-2 models, exact persistent tensor savings, and a fixed projected
optimizer with strong historical loss stability under basis rotation.
The evidence leaves reliable optimizer superiority, total memory or compute
advantages, strict FP32 parameter invariance and dynamic state allocation
unestablished. The next experiment should isolate selected adaptive updates
from the first-order tail and test them against equal-state random and pooled
selection. That comparison can show whether the current mechanism earns its
complexity even if the answer is negative.
