# Reproducibility levels

## Level 1 — Unit verification

Use the checkout root and a Python 3.12 development environment with the
`dev` and `pilot` extras installed. Synthetic fixtures cover the dataset
and checkpoint paths without downloading WikiText-2. The `pilot` extra
enables plotting and Parquet coverage.

```sh
PYTHONPATH="$PWD" .venv/bin/python -m pytest -q
.venv/bin/python -m ruff check .
.venv/bin/python -m ruff format --check .
git diff --check
```

The explicit `PYTHONPATH` makes the source under test visible to test
subprocesses. An ordinary wheel installation resolves imports through
its own environment. On a managed macOS sandbox that disallows
`torch_shm_manager`, the existing single-worker checkpoint test can skip.
Task 020 ran that specific test separately outside the sandbox.
[Installation](installation.md) · [Task 020 verification](task020_release_audit.md)

## Level 2 — Synthetic optimizer smoke

From the checkout root with runtime dependencies available:

```sh
.venv/bin/python -m scripts.smoke_fixed_subspace
```

From any directory, including outside the checkout, after a regular install
and with the installed environment active:

```sh
python -I -m reprocore.smoke_fixed_subspace
```

Both commands use a small CPU model and literal inputs to check one selected
weight update, one common AdamW bias update, parameter partition and moment
shapes. The expected output contains `"status": "ok"`, `"updates": 1` and
`"optimizer_state_bytes": 52`. The process exits nonzero when a check fails.
It requires no corpus, checkpoint, model download or external API.
[CPU optimizer example](optimizer_api.md)

## Level 3 — Historical research reproduction

A checkout contains versioned configs, experiment runners, methodology
and results reports, and the derived Task 018 tables and Task 019 figures.
The archive also used pinned WikiText-2 Parquet shards under `data/` and
warm-start model checkpoints, frozen schedules, calibration manifests,
basis bundles, raw training/validation records and snapshots under
`results/`. These paths are **local-only**, including when linked from a
historical report. The Task 020 checkout had the inputs for read-only
verification of the Task 018 results. A fresh clone can inspect the
committed endpoints and recompute paired summaries from them. Rerunning
the experiments requires the original locked inputs and execution
environment. [Public evidence guide](evidence/README.md) ·
[Task 018 configuration](../configs/wikitext2_strong_baselines_v1.json) ·
[Task 018 local protocol](task018_strong_baselines.md#reproduce-the-local-study)

The read-only checks below ran from the checkout root. The archive
check needs the historical inputs and the `pilot` extra. It validates
stored observations and rebuilds the evidence bytes in memory. The
figure check needs the committed exports and Matplotlib. Exact PNG bytes
depend on fonts and the renderer. Task 020 performed no official test-set
evaluation.

```sh
PYTHONPATH="$PWD" .venv/bin/python scripts/audit_memory_accuracy_tradeoff.py --check-public
mpldir="$(mktemp -d /tmp/reprocore-mpl.XXXXXX)"
MPLCONFIGDIR="$mpldir" .venv/bin/python scripts/plot_memory_accuracy_tradeoff.py --check
```

[Research summary](research_summary.md) ·
[Task 017 assessment](task017_research_assessment.md) ·
[Task 019 tradeoffs and evidence scope](task019_tradeoff_and_release_readiness.md)
