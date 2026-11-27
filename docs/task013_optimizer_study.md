# Task 013 · Multi-seed fixed-subspace optimizer evaluation

Paths marked **local-only** refer to the original experiment archive. The
public release excludes the original experiment data.

The reproducibility-selected optimizer finished **0.004681 nats/token lower on the equal-seed mean** at step 40. The sample SD across the three seed means was **0.005891**. Reproducibility won seven of twelve matched blocks and had lower seed means for two of the three warm starts. This repeats the aggregate direction of Task 012's single-run difference of −0.009780, with a smaller advantage and outcomes that vary by seed, calibration plan, and schedule.

| Initialization / shuffle | Mean Δ | Reproducibility wins | Pooled-energy wins |
| --- | ---: | ---: | ---: |
| 180 / 181 | −0.007164 | 2 | 2 |
| 182 / 183 | −0.008925 | 4 | 0 |
| 184 / 185 | +0.002044 | 1 | 3 |

Δ is reproducibility minus pooled energy. For seed 180, switching from plan A to B reversed the winner under both schedules. For seed 184, switching schedules reversed the winner under plan A. The three initializations are the independent units. Plans and schedules repeat within each unit. Task 012 informed the design, which reuses its seed-180 checkpoint and plan-A windows. The short warm-start horizon and bounded corpus support an exploratory comparison at this state budget.

Full scientific report with all 12 block losses and five plots (local-only, `../results/task013_optimizer_study/run/report.md`) · Aggregate and seed summaries (local-only, `../results/task013_optimizer_study/run/summary.json`) · Raw runs and basis provenance (local-only, `../results/task013_optimizer_study/run/raw_results.json`)

## Frozen design and run

Each historical step-80 model crossed calibration plans A and B (seeds 220 and 221) with continuation schedules 1 and 2 (seeds 230 and 231). Both projected arms used the same train-only calibration gradients within each model and plan. Across plans, 32 calibration windows came from 32 distinct source articles and had 32 distinct input-context fingerprints. The two schedules each contain 40 ordered minibatches of eight train windows sampled without replacement. They exclude the union of the calibration window indices and are shared across all models and plans.

The 30 unique runs include 24 projected runs and six restarted full AdamW references, each shared across its two plans. Every arm loaded verified Task 008 weights and started with fresh optimizer state. Validation covered all 119,040 target tokens in the prepared official partition at updates 0, 10, 20, 30, and 40. The runner opened cached train and validation shards. All calibrations, runs, and pairs were valid. All three optimizer arms in seed 180, A/1 replayed exactly from step 20 to 40. A separate archive audit verified all 30 final snapshot hashes, tensor hashes, basis hashes, counters, and state storage.

Frozen protocol (local-only, `../results/task013_optimizer_study/protocol.json`) · Protocol SHA-256 (local-only, `../results/task013_optimizer_study/protocol.sha256`) · Checkpoint verification (local-only, `../results/task013_optimizer_study/checkpoint_verification.json`) · Dataset manifest (local-only, `../results/task013_optimizer_study/dataset_manifest.json`) · Crossed design (local-only, `../results/task013_optimizer_study/design.json`) · Archive verification (local-only, `../results/task013_optimizer_study/archive_verification.json`)

## Memory and elapsed time

Both projected methods used 219,840 bytes of persistent optimizer state including the bases. Restarted full AdamW used 701,072 bytes, so the projected methods used 68.642% less optimizer tensor storage. Full AdamW was lower on average across the matched comparisons. The mean projected-minus-reference gaps were +0.017168 for reproducibility and +0.021849 for pooled energy. The reference runs are reused across plans, and their comparisons use a larger state budget.

The full phase took 155.267 seconds wall time and peaked at 303.3 MiB process RSS. The six joint calibrations took 0.795 seconds in total. Mean optimizer-step times were 2.3 ms for reproducibility, 2.6 ms for pooled energy, and 2.4 ms for the full reference. These descriptive timings depend on warm caches, arm order, and machine load. Persistent storage, peak process memory, and computational work are measured separately.

The first feasibility profile completed and replayed exactly, but its artifact forecast was 82,492,307 bytes against the frozen 67,108,864-byte cap. The estimator multiplied entire fixed-size state-schema records by the update-count ratio. The correction counts fixed metadata separately and scales only variable metric rows. The corrected forecast was 45,804,856 bytes, with 101.949 seconds projected and 309.0 MiB measured peak RSS. The cap, scientific settings, and all input artifact hashes carried forward. The profiles have identical numerical metrics and final model hashes. The first protocol and outputs are preserved.

Run timing and RSS (local-only, `../results/task013_optimizer_study/run/runtime.json`) · Calibration timing (local-only, `../results/task013_optimizer_study/run/calibration_runtime.csv`) · State accounting (local-only, `../results/task013_optimizer_study/run/state_memory.csv`) · First profile (local-only, `../results/task013_optimizer_study/first_profile/profile/runtime.json`) · Corrected profile (local-only, `../results/task013_optimizer_study/profile/runtime.json`)

## Implementation and verification

- [Versioned study protocol](../configs/wikitext2_optimizer_study_v1.json) and [CLI](../scripts/run_optimizer_study.py).
- [Study runner](../reprocore/optim/optimizer_study.py) and [aggregation, export and plotting](../reprocore/optim/optimizer_study_report.py).
- [Task 012 pilot adapter](../reprocore/optim/pilot.py) adds an opt-in strict gradient check and a training-row callback. The optimizer equations, selector, and checkpoint implementation are reused.
- [Synthetic tests](../tests/test_optimizer_study.py) and execution and verification log (local-only, `../results/task013_optimizer_study/execution_log.json`).

The CLI writes to a fresh ignored directory. A full run requires a successful profile with the same frozen inputs and source hashes. For a fresh reproduction, use a new `--output-dir` consistently for all three phases.

```sh
source .venv/bin/activate
PYTHONPATH="$PWD" python scripts/run_optimizer_study.py freeze
PYTHONPATH="$PWD" python scripts/run_optimizer_study.py profile
PYTHONPATH="$PWD" python scripts/run_optimizer_study.py run
```
