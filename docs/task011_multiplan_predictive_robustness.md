# Task 011 · Multi-plan gradient predictive robustness

Paths marked **local-only** refer to the original experiment archive. The
public release excludes the original experiment data.

Across the frozen WikiText-2 validation plans, reproducibility-aligned selection
captured **1.676 percentage points (pp)** more held-out gradient energy on
average than pooled-gradient energy at step 80 and rank 2. The sample SD across
three training seeds was **2.061 pp**. Reproducibility led in **22 of 27 seed–plan
combinations** and **166 of 297 balanced cell-triplets**. One seed averaged
negative, and changing either plan reversed the sign in some matched
comparisons. The advantage was common across these plans, with meaningful
dependence on the plan and training seed.

## Frozen protocol

Before extracting any Task 011 gradient, the runner froze protocol v1, the six
plan definitions, and the source and input manifests on 2026-11-23 at
13:47:10 UTC. The starting Git HEAD was
`5f9c57b1046a5d92251ded13cb5c1683619fe52d`. The protocol SHA-256 is
`a2389de5c4e4777aa77659c75baaf586801ed728f115c3f00f868706657ba567`.
The frozen input manifest additionally pins the Task 011 Python source files
used for measurement, through the source revision record. Tasks 007–010 informed
the design, including the checkpoint, rank, and matched validation comparison.
This remains exploratory and lacks independent preregistered confirmation.
[Protocol v1](../configs/wikitext2_multiplan_v1.json) ·
Frozen input hashes (local-only, `../results/task011_multiplan_predictive/frozen_inputs.json`)

The hypothesis was that reproducibility alignment would have positive
mean rank-2 held-out capture advantage over pooled energy across the frozen
plans. The primary comparison used step 80, candidate rank 8, selected rank 2,
and all 12 attention and MLP projection weights. It crossed three A/B plans with
three C plans at each of 12 triplet indices for each of three training seeds.
Each A, B or C minibatch contained two article-local windows of 64 input tokens
and their shifted targets.

The runner reused the existing FP32 CPU next-token gradient extraction in
evaluation mode and the existing numerical-rank and cutoff rules.
Reproducibility uses the leading principal-direction midpoints of the A and B
candidate subspaces. Pooled energy takes the leading left singular subspace of
the column concatenation `[G_A G_B]`. Both methods see the same A/B tensors.
For each checkpoint, all bases were fit before any C was extracted. Each C
gradient was shared across both methods and all three A/B plans at its index.
The score was `||U.T @ G_C||_F^2 / ||G_C||_F^2`, and the matrix advantage was
reproducibility capture minus pooled capture.

A triplet entered the balanced cohort only when all 12 matrix pairs were valid
in all nine cells for that seed. The primary estimand averages matrices within
triplets, matched triplets within cells, nine cells within seeds, and the three
seeds equally. An estimate uses the full seed denominator. A seed with fewer than
six complete triplets is flagged as limited. The sensitivity estimates retain
either all pairwise-valid matrices, including partial cell-triplets, or only
full cell-triplets with cell-specific index sets. Invalid rows retain input and
method statuses and count as zero wins against the attempted denominator. No
failed observation was replaced or resampled.

## Plans and input provenance

| Plan | Seed | Plan SHA-256 | Rejected draws |
| --- | ---: | --- | ---: |
| AB1 | 200 | `482f031ebbe1e40bb226c099f87b701ad60bdc2c9274f57c26e3364cffefbe34` | 4 |
| AB2 | 201 | `640f1b1e79e5b78758332c46f46a56725ddb863f96ccbb20aeed5f66e6667d2e` | 0 |
| AB3 | 202 | `d00298e6343f4619689b06fb35a5da3024f0bbf173ebbf1846edf4c9608e4429` | 5 |
| C1 | 210 | `db6153f785da49195a7e2aecfed8cd4c40aaa494a823779afcda1e18b21088d5` | 2 |
| C2 | 211 | `e45490dca2f689845cb35a0b1a948e2ff569e422d8a729f07fb4a640d3e84a1d` | 1 |
| C3 | 212 | `6e064fdfc06741c88bed324e0ec60fe605e41d9111a0fe16eeea9b86a4d929b8` | 1 |

Six separately seeded streams drew in AB1–AB3 then C1–C3 order per index,
conditionally excluding all articles already assigned at that index.
The sampler drew eligible articles uniformly without replacement within each
plan contribution, then drew one uniform complete window per article. It
screened all accepted windows globally for reused indices, duplicate contexts,
and shared contiguous 32-byte source fragments. Windows have stride 65, so
distinct indices within an article have disjoint token spans. Across 12 indices
the sampler verified **108 of 108** crossed disjointness checks and **18 of 18**
distinct article draws at every index. It selected 216 unique windows and
contexts from 58 of the 60 eligible articles and 1,860 eligible windows.
Fifty-six articles recurred across indices, for 158 draws after a document's
first appearance. All 13 rejected draws triggered the reused-window,
duplicate-context, and shared-fragment checks. Exact rejected windows, reasons,
and article occurrences are recorded. Sampling audit (local-only, `../results/task011_multiplan_predictive/sampling_audit.json`)

The runner used WikiText-2 raw v1 at revision
`b08601e04326c79dfdd32d625aee71d232d685c3`. The Task 008 loader reproduced the
pinned train and validation article pools from the cached Parquet shards. It
verified the historical full-corpus fingerprint from the archived manifest.
Only validation supplied gradients. The official test shard was never opened.
The eligible pool uses the Task 008 limits of 64 articles per split and up to
2,048 source bytes per article.

| Dataset identity | SHA-256 |
| --- | --- |
| Historical full-corpus fingerprint | `6870c4d5b8519f0d60abae66425ef5108ec6d1b43ce43318c1bd1fa51bba0b82` |
| Reconstructed train/validation fingerprint | `446db407a0e1b2d958611845b782750f08a5f4e7453177ec0b28b8856f45e675` |
| Validation content | `7d0bb97d95cfed0f9e3f094f70cdb2ebe0b932e50514bbe380074d834aac5ace` |
| Validation Parquet shard | `204929b7ff9d6184953f867dedb860e40aa69c078fc1e54b3baaa8fb28511c4c` |

The verified Task 008 models have two blocks, width 64, four heads, MLP ratio
2, zero dropout, tied embeddings, context 64, and a 257-token UTF-8 byte
tokenizer with an end-of-document token. The reused validator checked the
training manifests and metadata, model configuration and tensor state, completed
checkpoint steps, checkpoint hashes, and metrics-history hashes. Only frozen
model weights were used for gradient extraction. No models were trained or
updated. The step-80 metrics-prefix hashes match the full per-seed metrics
histories. Step-40 provenance is also in the checkpoint manifest. Corpus manifest (local-only, `../results/task011_multiplan_predictive/dataset_manifest.json`) ·
Checkpoint manifest (local-only, `../results/task011_multiplan_predictive/checkpoint_verification.json`)

| Init / shuffle | Step-80 checkpoint SHA-256 | Metrics history SHA-256 |
| --- | --- | --- |
| 180 / 181 | `45a465b84eea93f9c8bce682184a35687ab4cec958bb5add596109d7ef6bfdd4` | `b35268585db3a6c361cb1aaa7c86283624f6391b488ce44ef74483f3145c6b6a` |
| 182 / 183 | `89a9d3fc2dde82fff3433f07c1596a74ee2727b0f845db6f75afb685da94da88` | `2bfa334a2df7650e14bd8a46195f8dcfcf38224619b5bb636017b778007ccffc` |
| 184 / 185 | `66baba5695583e89bf3ebbf8cfd63a08d8c1112156531478326d637117b1909b` | `949736141f58a83e48c65234786b2569f3ab19c10b583d84cb0280babbf47dff` |

## Primary crossed results

Each row gives three C evaluations of the same A/B plan. Values are signed
capture differences in pp. The cohort is the same across all nine cells within
a seed. Cell estimates and validity counts (local-only, `../results/task011_multiplan_predictive/primary/cells.csv`) ·
Common-scale heatmaps (local-only, `../results/task011_multiplan_predictive/primary/plots/crossed_plan_heatmaps.png`)

| Training seed | A/B plan | C1 | C2 | C3 |
| ---: | --- | ---: | ---: | ---: |
| 180 | AB1 | +1.954 | +0.290 | +0.187 |
| 180 | AB2 | +1.177 | +2.302 | −0.050 |
| 180 | AB3 | +2.399 | +3.563 | +3.832 |
| 182 | AB1 | −2.343 | −2.121 | −2.907 |
| 182 | AB2 | +1.625 | −2.609 | +1.323 |
| 182 | AB3 | +0.834 | +0.218 | +2.236 |
| 184 | AB1 | +1.286 | +4.959 | +4.063 |
| 184 | AB2 | +1.738 | +1.534 | +1.894 |
| 184 | AB3 | +4.291 | +6.173 | +7.402 |

| Init / shuffle | Complete indices | Repro capture | Pooled capture | Advantage (pp) | Winning cells | Winning cell-triplets |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 180 / 181 | 12 / 12 | 60.470% | 58.731% | +1.739 | 8 / 9 | 66 / 108 |
| 182 / 183 | 11 / 12 | 66.525% | 66.941% | −0.416 | 5 / 9 | 41 / 99 |
| 184 / 185 | 10 / 12 | 70.345% | 66.641% | +3.705 | 9 / 9 | 59 / 90 |
| Equal-seed mean | | 65.780% | 64.104% | **+1.676** | 22 / 27 | 166 / 297 |

The training-seed sample SD was 2.061 pp. The 27 cell differences had median
+1.625 pp and linear empirical 10th and 90th percentiles of −2.210 and +4.559 pp.
The worst cell was seed 182 AB1×C3 at −2.907 pp. The best was seed 184 AB3×C3 at
+7.402 pp. Reproducibility won 81.5% of cells and 55.9% of included cell-triplets.
It won 51.2% of all 324 attempted cell-triplets when excluded observations
remain in the denominator. Averaging the nine cells within each complete
seed–triplet index gives 24 of 33 wins, or 72.7%. There were five negative cells,
131 negative balanced cell-triplets, and no ties at either level. The
balanced cell-triplet advantage ranged from −15.70 to +33.95 pp.
Primary summary (local-only, `../results/task011_multiplan_predictive/primary/summary.json`) ·
Cell distribution (local-only, `../results/task011_multiplan_predictive/primary/plots/plan_advantage_distribution.png`) ·
Seed plot (local-only, `../results/task011_multiplan_predictive/primary/plots/advantage_by_seed.png`)

## Selection and evaluation sensitivity

The ranges below subtract the smallest of three cell means from the largest
while keeping the other plan and seed fixed. The sign changes compare positive
and negative cell estimates on the same balanced index set.

| Seed | A/B changed at fixed C1 / C2 / C3 (pp) | Fixed C with sign change | C changed at fixed AB1 / AB2 / AB3 (pp) | Fixed A/B with sign change |
| ---: | --- | --- | --- | --- |
| 180 | 1.22 / 3.27 / 3.88 | C3 | 1.77 / 2.35 / 1.43 | AB2 |
| 182 | 3.97 / 2.83 / 5.14 | C1, C2, C3 | 0.79 / 4.23 / 2.02 | AB2 |
| 184 | 3.01 / 4.64 / 5.51 | None | 3.67 / 0.36 / 3.11 | None |

Changing A/B flipped the sign in four of nine fixed-C comparisons. Changing C
flipped it in two of nine fixed-A/B comparisons. The selection-plan marginal
span exceeded the C-plan marginal span in each seed, although the magnitude
varied with the fixed plan. AB3 was positive in all nine of its seed×C cells and
had the largest selection-plan marginal mean in every seed. Seed 182 lost on
every C under AB1 but won on every C under AB3. With AB2 fixed, it ranged from
−2.61 pp on C2 to +1.63 pp on C1. Seed 184 kept a positive sign across both axes.
Matched pairwise contrasts (local-only, `../results/task011_multiplan_predictive/primary/contrasts.csv`) ·
Marginal contrasts (local-only, `../results/task011_multiplan_predictive/primary/plots/plan_marginal_contrasts.png`)

Each seed's three strongest positive cells supplied 62.4%, 83.1%, and 55.6%
of its positive cell advantage, respectively. Removing the single best cell
within each seed gave means of +1.478, −0.748, and +3.242 pp, with an equal-seed
mean of +1.157 pp. Favorable cells amplified the mean, and the strongest single
cell per seed could be removed while the equal-seed mean stayed positive.
These are observational comparisons of the six predetermined plans.

## Invalid cases and sensitivity cohorts

Nine of 3,888 crossed matrix pairs (0.23%) were invalid. All came from three
reproducibility candidate-rank cutoff ties among 1,296 unique A/B matrix
selections (0.23%). Each affected all three C comparisons for its A/B plan.
Pooled energy resolved all 1,296 selections. There were zero nonfinite, zero,
or unavailable gradient failures in the primary run.

| Seed | A/B plan | Triplet | Matrix | Input with candidate tie |
| ---: | --- | ---: | --- | --- |
| 182 | AB2 | 2 | `blocks.1.attn.q_proj.weight` | A |
| 184 | AB1 | 4 | `blocks.1.attn.k_proj.weight` | A |
| 184 | AB3 | 9 | `blocks.1.attn.k_proj.weight` | B |

Each affected seed×A/B row had 143 valid and one invalid matrix pair in each
of its three C cells, and 11 complete and one incomplete cell-triplet. All
other cells had 144 valid matrix pairs and 12 complete cell-triplets. This made
nine of 324 cell-triplets incomplete (2.78%). Balance excluded three of 36
seed–triplet indices and therefore 27 of 324 crossed cell-triplets (8.33%).
All three seeds exceeded the six-index minimum. Failures (local-only, `../results/task011_multiplan_predictive/primary/failures.csv`) ·
Validity plot (local-only, `../results/task011_multiplan_predictive/primary/plots/validity_and_failures.png`)

| Cohort | Seed 180 (pp) | Seed 182 (pp) | Seed 184 (pp) | Mean (pp) | Sample SD (pp) | Winning cells | Winning included cell-triplets |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Balanced complete triplets | +1.739 | −0.416 | +3.705 | +1.676 | 2.061 | 22 / 27 | 166 / 297 |
| All pairwise-valid matrices | +1.739 | −0.264 | +3.479 | +1.651 | 1.873 | 21 / 27 | 181 / 324 |
| Cell-complete triplets | +1.739 | −0.499 | +3.571 | +1.604 | 2.039 | 21 / 27 | 174 / 315 |

The pairwise-valid analysis retains all 3,879 valid matrix pairs by averaging
available pairs within each cell-triplet. Seed 182 AB3×C2 changed sign from
+0.218 pp in the balanced analysis to −0.121 pp with either sensitivity cohort.
The equal-seed mean and all three seed-level signs were similar across cohorts.
Triplet comparisons (local-only, `../results/task011_multiplan_predictive/primary/triplets.csv`)

## Prespecified secondary measurements

The secondary run left the primary artifacts intact. It reproduced all 3,888
primary rows' held-out captures and availability exactly, with maximum
absolute capture difference 0.0. The pooled comparisons below use the full
matrix balanced cohort for each setting. Secondary summary (local-only, `../results/task011_multiplan_predictive/secondary/summary.json`)

| Step / rank | Seed 180 (pp) | Seed 182 (pp) | Seed 184 (pp) | Mean (pp) | Sample SD (pp) | Winning cells | Balanced indices by seed | Repro cutoff ties / 1,296 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| 80 / 4 | +3.050 | +2.155 | +5.093 | +3.433 | 1.506 | 26 / 27 | 12 / 11 / 10 | 3 |
| 40 / 2 | −2.332 | +2.660 | +6.113 | +2.147 | 4.246 | 16 / 27 | 3 / 9 / 4 | 34 |
| 40 / 4 | +0.762 | +1.300 | +2.527 | +1.530 | 0.905 | 22 / 27 | 5 / 9 / 7 | 21 |

At step 40, rank 2 had 21 candidate and 13 principal cutoff ties (2.62% of
unique A/B fits). Rank 4 had the same 21 candidate ties (1.62%). Pooled energy
had zero cutoff ties across all settings. The step-40 conclusions are sensitive
to validity because two seeds fell below six complete indices at rank 2, and
one did at rank 4. Step 80/rank 4 was more consistently positive across these
plans. It remains a secondary observation.

| Step / rank | Attention (pp) | MLP (pp) | Block 0 (pp) | Block 1 (pp) | vs. mean-gradient (pp) | vs. A-only (pp) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 80 / 2 | +0.567 | +3.894 | +2.488 | +0.863 | +5.064 | +6.776 |
| 80 / 4 | +1.994 | +6.310 | +3.040 | +3.826 | +2.825 | +4.573 |
| 40 / 2 | +1.645 | +3.150 | +0.455 | +3.839 | −0.097 | +3.507 |
| 40 / 4 | +1.337 | +1.915 | +0.959 | +2.100 | +0.532 | +2.780 |

The family and block differences use the pooled comparison's all-matrix
balanced cohorts. The controls compare reproducibility with each diagnostic on
its own balanced cohort. The step-40 rank-2 mean-gradient comparison averaged
slightly negative. Across seeds, mean squared A/B principal cosine ranged
from 0.581 to 0.608 at step 40 and 0.619 to 0.664 at step 80. The per-seed mean
log₂ norm imbalance ranged from 0.672 to 0.905 at step 40 and 0.584 to 0.692
at step 80. Each seed–step diagnostic counted 432 unique A/B matrix pairs.

## Runtime and artifacts

Runs used the local Apple Silicon CPU, Python 3.12.16, PyTorch 2.15.0, two
intra-op threads and one inter-op thread. The profile used two complete matched
indices at seed 180 and step 80. Protocol preparation took 0.48 seconds.
Phase wall times include verification and artifact generation.

| Phase | Gradient extractions | Matrix rows measured | Measurement (s) | Wall (s) | Peak process RSS (MiB) | Artifacts before runtime record (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Profile | 18 | 216 | 0.81 | 1.49 | 209.06 | 0.00 |
| Primary | 324 | 3,888 | 6.18 | 28.95 | 266.88 | 14.75 |
| Secondary | 648 | 15,552 | 13.46 | 18.26 | 495.80 | 75.69 |

Frozen JSON inputs use 282,681 bytes. The full result tree contains 95,124,043
bytes excluding the Matplotlib cache and 95,596,382 bytes including it.
Profile runtime (local-only, `../results/task011_multiplan_predictive/profile/runtime.json`) ·
Primary runtime (local-only, `../results/task011_multiplan_predictive/primary/runtime.json`) ·
Secondary runtime (local-only, `../results/task011_multiplan_predictive/secondary/runtime.json`)

The ignored `results/task011_multiplan_predictive/` directory contains all six
plans, input hashes and provenance, raw JSON and CSV, triplet JSON and CSV,
cell and seed tables, contrasts, failures, runtime, and five primary plots.
Run from the repository root in the project virtual environment with cached
inputs and a fresh output path. An existing frozen directory is protected from
preparation or phase overwrite.

```bash
python -m scripts.run_multiplan_predictive prepare
python -m scripts.run_multiplan_predictive profile
python -m scripts.run_multiplan_predictive primary
python -m scripts.run_multiplan_predictive secondary
```

## Implementation and verification

Task 011 added the [protocol](../configs/wikitext2_multiplan_v1.json),
[runner](../scripts/run_multiplan_predictive.py),
[input verification and measurement](../reprocore/analysis/multiplan.py),
[sampler](../reprocore/analysis/multiplan_sampling.py),
[reporting](../reprocore/analysis/multiplan_report.py),
[plots](../reprocore/analysis/multiplan_plots.py), and
[synthetic tests](../tests/test_multiplan.py). The
[README](../README.md) links this report. Task 007–010 results and selection
algorithms remain intact. No Git commit was made.

The requested pytest command reported **261 passed and one skipped** in
45.69 seconds. All 19 new synthetic tests passed using local fixtures.
The existing single-worker checkpoint sampler test skipped because the
sandbox restricts PyTorch's shared-memory helper. Ruff lint, Ruff formatting,
and `git diff --check` passed. A separate artifact audit verified the frozen
SHA-256s, document disjointness, selected ranks, the primary aggregation from
raw rows, and the primary and secondary CSV row counts.

## Limitations and implications

Three independent training runs supply the descriptive between-seed SD. All
three reuse the same validation plans. Cells share A/B bases or C gradients
by design, matrices share minibatches and model state, and articles recur
across indices. The bounded WikiText-2 pool, fixed byte tokenizer, small model,
and conditioning on disjointness limit generalization. Complete-case filtering
also changes which triplets represent each seed. These dependencies preclude
treating the 27 cells, 324 cell-triplets, or 3,888 matrix pairs as independent
replications. The run uses descriptive differences and no significance claims.

The primary average is positive across cohort choices and broadly positive
across the sampled cells. Its sign varies with seed and both plan dimensions.
The data support gradient capture as a candidate diagnostic for a later
optimizer prototype. A prototype would need a separate, compute-matched
training evaluation of loss and overhead before making any optimizer-performance
claim. Task 011 did not evaluate training behavior.
