# Task 018 derived evidence

These small exports come from the verified historical Task 018 archive.
They contain run identifiers, losses, state sizes, timing summaries, and
provenance. A fresh clone can inspect or recompute the public tables from the
exported endpoints. Independent checks against the original observations
require the local ignored archive, which includes raw training and validation
rows, snapshots, basis bundles and frozen inputs.

| File | Contents |
| --- | --- |
| [Unique runs](task018_unique_runs.csv) | 48 executions, each with the five validation observations and final state bytes |
| [Matched differences](task018_matched_deltas.csv) | 108 pairs across two endpoints, six matched blocks and nine comparator definitions. Shared run IDs and both random IDs are explicit |
| [Loss summaries](task018_loss_summary.csv) | Equal-plan seed means, equal-seed overall and plan means, sample SD across seeds, block sign counts and extrema |
| [Optimizer memory](optimizer_memory_comparison.csv) | Backing storage by tensor role, model parameter bytes, and their combined total |
| [Step-80 Pareto](task018_pareto_step80.csv) | 60 matched method rows and 10 descriptive equal-seed aggregates. R1 and R2 are averaged within the corresponding adaptive or tail-only method |
| [Compute measurements](task018_compute.csv) | Seconds summed across distinct jobs and runs, with per-update seconds and denominators under the corresponding scope |
| [Compute context](task018_compute_context.json) | Process RSS, preflight projection, explicit amortization assumptions and missing measurements |
| [Provenance and checksums](evidence_provenance.json) | Source SHA-256 values, checksums of these seven exports, protocol identifiers, and calculation rules |
| [Figure provenance](../figures/task019_figure_sources.json) | SHA-256 of each figure and its input tables |

Losses and differences use nats per target token. A negative delta means
reproducibility finished lower. The two plans reuse controls and share model
initializations. The unit for the sample SD is the model seed. Sample SD here
is descriptive. For the study scope and limitations see the
[Task 019 report](../task019_tradeoff_and_release_readiness.md).

To verify with the original local inputs, run from the repository root after
installing the pilot dependencies.

```sh
PYTHONPATH="$PWD" .venv/bin/python scripts/audit_memory_accuracy_tradeoff.py --check-public
MPLCONFIGDIR=/tmp/reprocore-mpl .venv/bin/python scripts/plot_memory_accuracy_tradeoff.py --check
```

The first check requires the original archive and cached train and validation
shards. It rebuilds the derived CSV and JSON contents in memory and compares
the stored bytes. The second check can run from a fresh clone and requires
Matplotlib. PNG byte comparisons were checked with Matplotlib 3.11.2 on
macOS arm64. Font libraries and rendering environments may change PNG bytes.

To regenerate the same data and figures, use `--write-public` for the audit
and omit `--check` for plotting. The audit also writes a larger inventory and
separate-draw Pareto table into ignored `results/task019_tradeoff/`. The public
exports contain no raw training rows, checkpoints, corpus content, or private
paths.

## Task 025B v6 derived evidence

The public exports preserve all 36 planned continuation IDs and all 180
validation observations from the completed v6 study. They describe four
independent seeds and nine arms, including both random controls. The
preregistered advancement criterion **failed**.

| File | Contents |
| --- | --- |
| [Provenance](task025b_v6_provenance.json) | Frozen commit and input digests, source-record and export SHA-256 values, replay receipt scope, and resource totals |
| [Completion matrix](task025b_v6_completion_matrix.csv) | 36 statuses, warm-model hashes, update counts, and the five loss checkpoints |
| [Validation trajectories](task025b_v6_validation_trajectories.csv) | 180 losses with token count, target digest, and both elapsed clocks |
| [Paired comparisons](task025b_v6_paired_comparisons.csv) | 18 comparisons at steps 40 and 80, including each random draw and their within-seed mean |
| [Rank and reset history](task025b_v6_rank_and_reset_history.csv) | 720 scheduled matrix transitions with both rank, basis digest, and moment age values |
| [Optimizer memory](task025b_v6_optimizer_memory.csv) | 228 samples of live and reserved persistent tensors and their components |
| [Wall timing](task025b_v6_wall_timing.csv) | 36 arm records with disjoint phases, attributed startup, and measured process peak RSS |

The exports project named fields from the verified run records and the
archived read-only audit. Rows follow the frozen seed/arm grid, with
evaluations and refreshes in step order. Matrix keys follow their canonical
order. CSVs use ASCII and LF line endings. Paired quantities use the exact
saved loss values and the standard-library mean and sample SD. The random
reference averages R1 and R2 within each seed. The source map in provenance
uses paths relative to the retained v6 archive and records the raw-byte
digests. The original approval, preflight, review ZIP, and checkpoint
payloads are local-only.

```sh
python3 -I scripts/audit_task026_evidence.py
```

This verifies the pinned export manifest and recomputes the public result
without checkpoint binaries or corpus data. Replay fields describe recorded
checks. The external review covered archived JSON/CSV findings. The local
Task 025B verification compared the saved checkpoint components.
[Assessment](../task026_scientific_assessment.md) ·
[Local archive audit](../reproducibility.md#task-025b-local-archive-audit)
