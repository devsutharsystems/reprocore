# Task 016 · Independent-seed robustness of column-isotropic projected AdamW

Paths marked **local-only** refer to the original experiment archive. The
public release excludes the original experiment data.

Across three fresh initializations, reproducibility selection had a mean
step-40 validation loss **0.000732026 nats/token lower** than pooled energy.
The sample SD across the three seed means was **0.001073412**. Reproducibility
finished lower for **two of three seeds and seven of twelve matched blocks**.
Task 015's canonical cohort favored reproducibility on all six pairs and
averaged **−0.006484445** nats/token. The two cohorts agree in average
direction. The fresh effect was smaller and depended on the initialization
and continuation conditions.

All **30 unique runs** completed. Restarted full AdamW had lower step-40 loss
than both projected selectors in every matched comparison. Each projected
selector used **209,088 bytes** of persistent optimizer tensors, compared
with **701,072 bytes** for restarted full AdamW. The 491,984-byte (70.176%)
difference measures storage. The projected optimizers had higher mean
optimizer-call time in this run.

Full scientific report (local-only, `../results/task016_independent_seed_study/run/report.md`) ·
Machine-readable results (local-only, `../results/task016_independent_seed_study/run/summary.json`) ·
Plots (local-only, `../results/task016_independent_seed_study/run/plots/`) ·
Archive verification (local-only, `../results/task016_independent_seed_study/archive_verification.json`)

## Frozen design and training provenance

The pre-training protocol was sealed at **2026-11-27 07:52:48.851352 UTC**.
SHA-256 was
`98314f7ed834225eec2abbece08b2439a2e7705b4013b7509350e5ff555012c5`.
The separate checkpoint input lock was sealed at **07:52:58.801995 UTC**
with SHA-256
`5d9b7f1c55e1020c731970ff7c014008fc0e8d1e90d00c1e7e8f52db05653839`.
The lock preceded all optimizer comparisons, including the short
feasibility profile. It identifies both warm-start interval checkpoints,
training metadata and metrics, model tensor hashes and schemas, and
the verified warm-start replays. The pre-training protocol records the
starting Git revision and all Python source hashes.
Protocol (local-only, `../results/task016_independent_seed_study/pre_training_protocol.json`) ·
Input lock (local-only, `../results/task016_independent_seed_study/input_lock.json`) ·
[Versioned design](../configs/wikitext2_independent_seed_study_v1.json)

The archived Task 008 training configuration and metadata agreed on the
recipe. The fresh warm starts changed only the initialization and
shuffle seeds. Each used CPU FP32 AdamW for 80 steps at batch size 8
and context length 64. The learning rate was 0.003, betas were
(0.9, 0.999), epsilon was 1e-8, weight decay was 0.01, and global gradient
clipping was 1.0. The original shuffled epoch used dedicated CPU loader
generators and a resumable batch cursor with zero workers. Python,
NumPy, and PyTorch were seeded from the initialization seed. Validation
and checkpoints were recorded at steps 40 and 80, with progress logging
every 20 updates. Warm training matched the historical
`torch.use_deterministic_algorithms(False)` setting. Projected continuations
used deterministic algorithms as in Task 015.

The byte tokenizer has vocabulary 257 and end-of-document ID 256.
The model has 87,616 trainable parameters, two transformer layers,
width 64, four attention heads, MLP ratio 2, tied token embeddings and
zero dropout. WikiText-2 raw revision
`b08601e04326c79dfdd32d625aee71d232d685c3` was verified against the archived
Task 008 train and validation partitions. The same article limits and
article-local windows yielded 1,984 training windows and 1,860 validation
windows. The train/validation fingerprint was
`446db407a0e1b2d958611845b782750f08a5f4e7453177ec0b28b8856f45e675`.
The official test shard stayed unopened.
Exact training recipe (local-only, `../results/task016_independent_seed_study/warm_start_recipe.json`) ·
Corpus manifest (local-only, `../results/task016_independent_seed_study/dataset_manifest.json`) ·
Tokenizer provenance (local-only, `../results/task016_independent_seed_study/tokenizer_provenance.json`)

| Initialization / shuffle | Step-80 checkpoint SHA-256 |
| --- | --- |
| 186 / 187 | `54b3e873d842d30d41b94fbd6a3d210787836cde221977ac9ac7e9a954bed596` |
| 188 / 189 | `23a3ea3fe68309c2c147bd40d8b185256b56a7e3fe4d8971a0c658a5449591dd` |
| 190 / 191 | `07c9f54c05de0a3193cb38475b6616fadf79b9b959f21a3a86cf6430ca73091e` |

| Frozen input | Seed | SHA-256 |
| --- | ---: | --- |
| Calibration A (local-only, `../results/task016_independent_seed_study/calibration_A.json`) | 222 | `492fc91d2b4cd1084df5359642abb54378bf5ed5046f834849bf6d22ca099dc6` |
| Calibration B (local-only, `../results/task016_independent_seed_study/calibration_B.json`) | 223 | `91a1e9a53b5c2702aed0dd2f1b218e7cc3c701cc4cddc55565e579888deb1fe9` |
| Schedule 1 (local-only, `../results/task016_independent_seed_study/schedule_1.json`) | 232 | `b72e44c13b306dd639405910becb291b189efe72c0fefb761b9df1642a99d04c` |
| Schedule 2 (local-only, `../results/task016_independent_seed_study/schedule_2.json`) | 233 | `f43178c49c0120aaa45eabaea2a02ae60b4cab964309b814f9bc3073a64e067f` |

The Task 013 sampler used 32 distinct official training articles across the
two calibration plans and zero retries. Each continuation schedule drew
320 distinct windows and excluded all exact calibration window indices.
Both selectors used the same two training gradients in each seed and plan.
Task 007 selection and tie rules and the Task 015 optimizer were reused.
The projected arms used the same twelve attention and MLP projection
weights, candidate rank 8, fixed canonical rank 4, tail scale 1.0, and
fresh optimizer state. Each schedule took 40 steps. Evaluation covered
119,040 validation targets at steps 0, 10, 20, 30 and 40, with step 40
as the primary endpoint. The six full AdamW trajectories were shared by
the two plans within each seed and schedule.
Calibration and basis audit (local-only, `../results/task016_independent_seed_study/profile/calibrations/manifest.json`) ·
Raw training trajectories (local-only, `../results/task016_independent_seed_study/run/training.csv`) ·
Validation trajectories (local-only, `../results/task016_independent_seed_study/run/validation.csv`)

## Fresh seed results and sensitivity

| Initialization | Mean Δ (nats/token) | Repro lower | Pooled lower |
| --- | ---: | ---: | ---: |
| 186 | +0.000391948 | 1 | 3 |
| 188 | −0.001746478 | 4 | 0 |
| 190 | −0.000841548 | 2 | 2 |

Δ equals reproducibility minus pooled-energy validation loss. Each seed
mean averages its four blocks equally, and the cohort mean weights the
three seeds equally. One of six fixed-schedule calibration contrasts
changed the winner. Three of six fixed-plan schedule contrasts changed
the winner. The mean absolute Δ shifts were 0.001068316 for calibration
and 0.001401469 for schedule. The gap from full AdamW averaged 0.014997492
nats/token for reproducibility and 0.015729518 for pooled energy.
All block endpoints and deltas (local-only, `../results/task016_independent_seed_study/run/blocks.csv`) ·
Factor sensitivity (local-only, `../results/task016_independent_seed_study/run/factor_sensitivity.csv`) ·
Six full AdamW endpoints (local-only, `../results/task016_independent_seed_study/run/full_adamw_reference.csv`)

Live state checks verified projected first moments (14,336 bytes), columnwise
second moments (3,584), selected counters (96), frozen bases (14,336),
common first and second moments (88,320 each), and common counters (96).
Model parameters used 350,464 bytes separately. The full AdamW reference
uses full-size moments on the same parameter identities. The measured
totals match the Task 015 storage cross-checks. Optimizer-call means were
1.200 ms for reproducibility, 1.134 ms for pooled energy, and 0.817 ms for
full AdamW. The six joint calibrations took 0.361 s. The full run phase
took 73.256 s including exports, with peak process RSS of 365,215,744 bytes
(348.3 MiB).
Allocated tensors (local-only, `../results/task016_independent_seed_study/run/state_tensors.csv`) ·
Run timing (local-only, `../results/task016_independent_seed_study/run/runtime.json`)

## Replay and scope

All three warm starts replayed updates 41–80 exactly, including model,
optimizer, sampler, RNG states, and numerical metrics. Both projected arms
and restarted AdamW replayed updates 21–40 exactly in seed 186, plan A,
schedule 1. The continuation audit explicitly checked restored model
tensors, bases, moments, counters and RNG, and checked endpoint tensors
and numerical rows against the uninterrupted run. All twelve blocks were
valid. The archive audit verified six warm checkpoints, six canonical
basis bundles, 30 final snapshots, three interruption snapshots,
1,200 training rows and 150 validation rows.
Replay audit (local-only, `../results/task016_independent_seed_study/run/replay.json`) ·
Failure audit (local-only, `../results/task016_independent_seed_study/run/failure_audit.json`)

Task 015 met its validation-loss rotation limits. All 24 rotated-arm
comparisons exceeded both original strict parameter-distance thresholds.
Task 016 used canonical bases throughout. The historical and fresh cohorts
use different initializations, plans and schedules, so their difference
cannot be assigned to seed variation alone. The three fresh initializations
are the independent units. Tasks 012–015 informed this exploratory design,
and the uncertainty is descriptive. Results are specific to the tested
optimizer, model, corpus and training budget.
[Task 015 report](task015_column_isotropic_optimizer.md) ·
Separate cohort comparison (local-only, `../results/task016_independent_seed_study/run/plots/historical_vs_fresh.png`)

## Reproduction

Use the frozen starting revision and the pinned local archives. The four
phases publish into a fresh ignored directory and verify the source and
artifact hashes at each boundary.

```sh
output=results/task016_reproduction
PYTHONPATH="$PWD" .venv/bin/python scripts/run_independent_seed_study.py freeze --output-dir "$output"
PYTHONPATH="$PWD" .venv/bin/python scripts/run_independent_seed_study.py warm --output-dir "$output"
PYTHONPATH="$PWD" .venv/bin/python scripts/run_independent_seed_study.py profile --output-dir "$output"
PYTHONPATH="$PWD" .venv/bin/python scripts/run_independent_seed_study.py run --output-dir "$output"
```

Command and verification log (local-only, `../results/task016_independent_seed_study/commands.md`)

The local suite reported 336 passes and one skip. The existing checkpoint
worker case passed in a targeted retry outside the sandbox after the
sandbox restricted PyTorch's shared-memory helper. All 337 cases were
verified across the two runs. Ruff lint and formatting and Git's
whitespace check passed.
