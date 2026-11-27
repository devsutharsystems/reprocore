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
