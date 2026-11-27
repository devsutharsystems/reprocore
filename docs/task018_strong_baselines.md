# Task 018 · Strong baselines and residual-tail ablation

Paths marked **local-only** refer to the original experiment archive. The
public release excludes the original experiment data.
[Public evidence index](evidence/README.md)

Task 018 compares three kinds of fixed left subspace at rank 4 on the 12
eligible attention and MLP weights. It uses the three Task 016 step-80 warm
starts and the historical training-only calibration plans. It measures the
selected adaptive component against a residual-only intervention, three
prespecified hybrid first-order/AdamW rates, and restarted full AdamW.
Each seed uses a single 80-update schedule. The two random draws and the
uncalibrated references are shared between calibration plans.

[Versioned configuration](../configs/wikitext2_strong_baselines_v1.json) ·
Complete scientific report (local-only, `../results/task018_strong_baselines/run/report.md`) ·
Frozen protocol (local-only, `../results/task018_strong_baselines/protocol.json`) ·
[Protocol SHA-256 in the public provenance](evidence/evidence_provenance.json)

## Results and decision

All 48 runs completed and all six replays matched exactly. The step-80
reproducibility arm beat the state-matched pooled and random selectors on
average. Restarted full AdamW still finished lower in every matched block
and beat reproducibility by 0.063951 nats/token on average. Reproducibility
selection also missed the prespecified compute break-even gate against
the random controls. **Postpone dynamic allocation and keep development
focused on testing the fixed-state tradeoff.**

| Equal-seed validation contrast (nats/token) | Step 40 | Step 80 |
| --- | ---: | ---: |
| Reproducibility minus pooled energy | −0.000866 | −0.003224 |
| Reproducibility minus random R1 | −0.000242 | −0.004717 |
| Reproducibility minus random R2 | −0.000463 | −0.006695 |
| Reproducibility minus repeated random average | −0.000352 | −0.005706 |
| Reproducibility adaptive minus residual-tail-only | −0.003374 | −0.016631 |
| Reproducibility minus first-order rate 0.003 | −0.003258 | −0.016375 |
| Reproducibility minus first-order rate 0.010 | −0.002815 | −0.015863 |
| Reproducibility minus first-order rate 0.030 | −0.001948 | −0.013584 |
| Reproducibility minus restarted full AdamW | +0.023985 | +0.063951 |

Negative deltas favor reproducibility. At step 80, the pooled and repeated
random comparisons favored reproducibility in four and five of six matched
blocks, respectively. Both comparisons favored reproducibility in all three
seed means. Seed 190 contributed the largest effect, especially against
random selection. Sample SDs across seeds were 0.002208 against pooled and
0.006622 against the random average. The provisional practical margin was
0.002 nats/token. This reused cohort establishes exploratory effects within
one continuation schedule.

The adaptive component improved every paired step-80 outcome across the
four selectors. Its mean benefit was largest for reproducibility. At
step 40 it hurt both reproducibility blocks on seed 188, and the
step-80 intervention still combines direction coverage and adaptivity.
All three first-order rates finished behind reproducibility in every
step-80 block. The first-order and tail-only controls use less state.

Adaptive arms used 209,088 bytes of persistent optimizer tensors, tail
only used 191,072, hybrid first-order used 176,736, and full AdamW used
701,072. Model parameters used a separate 350,464 bytes. Joint gradient
extraction, SVD, basis construction and audit took 0.241 seconds across
six calibration cells. The compute-only estimate attributes 0.038 seconds
of incremental setup to reproducibility versus random selection. Measured
per-update compute was also slightly slower, leaving no finite break-even
under the prespecified extrapolation. The local study took 121 seconds with
348 MiB cumulative peak process RSS.

Reviewed figures (local-only, `../results/task018_strong_baselines/figure_review/plots/`) ·
Figure review and source hashes (local-only, `../results/task018_strong_baselines/figure_review/verification.json`) ·
[Public advancement gate outcomes](evidence/evidence_provenance.json) ·
Decision evidence (local-only, `../results/task018_strong_baselines/run/decisions.csv`)

## Reproduce the local study

Use the pinned local Task 008 and Task 016 archives and cached WikiText-2
train and validation shards. The CLI verifies the checkpoint files and
training history, reconstructs the historical plans for comparison,
writes the single schedule and basis bundles, and seals the protocol.
It profiles synthetic data at the study architecture before launching the
continuations. It checks the engineering limits during sequential execution.

```sh
PYTHONPATH="$PWD" .venv/bin/python scripts/run_strong_baselines.py \
  --output-dir results/task018_reproduction
```

The output directory must be new. The protocol records the environment, source
hashes, design choices and realized archive hashes. It includes a freeze
timestamp and measured preparation time, so the protocol digest will differ on
a new execution. The official test shard stays unopened.

## Replay and optimizer state

Task 018 uses the historical fixed-subspace snapshot envelope, which
includes the run identity, completed step, parameter identities, model
state, optimizer state, and Python, NumPy and PyTorch CPU RNG states.
The run identity binds the protocol, schedule, warm checkpoint and applicable
basis hashes. Historical fixed-subspace and ordinary AdamW snapshots retain
their restore paths.

The new optimizer payload tags are
`reprocore.task018.residual_tail_only.v1` and
`reprocore.task018.full_gradient_first_order.v1`. Each stores the
ordered selected and common parameter names, common AdamW options,
the selected learning rate, the optional tail scale, the frozen basis
mapping and the common AdamW state. The basis mapping is empty for the
full-gradient first-order reference. Neither selected update maintains moments
or counters. The run-level step determines the next frozen minibatch.
New optimizer payloads require exact parameter, setting and basis agreement
and validate common AdamW tensors before loading.

In the prespecified block, the runner saves step 40, continues to step 80,
and recreates the arm from the warm start before restoring step 40 and
replaying to step 80. It checks the model, optimizer, bases, counters, RNG
and numerical trajectory. The validation loader iterates in fixed order with
zero workers and an isolated generator. Its base-seed draws have no effect
on data order or model RNG.

## Evidence and accounting

The primary step-80 endpoint and the secondary step-40 endpoint are
separate. Each required calibration comparison is equally weighted within
its model seed, followed by equal weighting across the three model seeds.
The sample SD describes variation across those initializations. A missing
required pair makes the corresponding full-cohort contrast unavailable.

The residual-only update omits the entire selected-subspace direction.
Its loss contrast measures the combined effect of that direction and its
adaptive transformation. The hybrid controls have no basis and update the
selected weights with the full clipped gradient. Their rate-specific results
are diagnostic. Full AdamW has a higher state budget. Persistent tensor
storage and cumulative process RSS measure different quantities.

[Public validation endpoints for all 48 runs](evidence/task018_unique_runs.csv) ·
Run outcomes (local-only, `../results/task018_strong_baselines/run/endpoints.csv`) ·
[Public matched reproducibility deltas](evidence/task018_matched_deltas.csv) ·
Paired comparisons (local-only, `../results/task018_strong_baselines/run/comparisons.csv`) ·
[Public seed and plan summaries for reproducibility](evidence/task018_loss_summary.csv) ·
Seed summaries (local-only, `../results/task018_strong_baselines/run/seed_summaries.csv`) ·
[Public timing measurements](evidence/task018_compute.csv) ·
[Public amortization and resource context](evidence/task018_compute_context.json) ·
Compute (local-only, `../results/task018_strong_baselines/run/compute.json`) ·
Replay (local-only, `../results/task018_strong_baselines/run/replay.json`) ·
Failure audit (local-only, `../results/task018_strong_baselines/run/failure_audit.json`)
