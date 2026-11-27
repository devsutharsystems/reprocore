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
See the candidate audit for the full suite and separate worker-case records.
[Installation](installation.md) · [Task 021 verification](task021_release_candidate.md)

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
It requires no corpus, checkpoint, model download or external API. Use the
installed environment's absolute Python path outside the checkout if needed.
[CPU optimizer example](optimizer_api.md)

## Level 3 — Historical research reproduction

A checkout contains versioned configs, experiment runners, methodology
and results reports, and the derived Task 018 tables and Task 019 figures.
The archive also used pinned WikiText-2 Parquet shards under `data/` and
warm-start model checkpoints, frozen schedules, calibration manifests,
basis bundles, raw training/validation records and snapshots under
`results/`. These paths are **local-only**, including when linked from a
historical report. A fresh clone can inspect the committed endpoints and
recompute paired summaries from them. Rerunning the experiments requires the
original locked inputs and execution environment. Raw calibration gradients
and token-level validation logits were unavailable even in the audited local
archive. [Public evidence guide](evidence/README.md) ·
[Task 018 configuration](../configs/wikitext2_strong_baselines_v1.json) ·
[Task 018 local protocol](task018_strong_baselines.md#reproduce-the-local-study)

From the checkout root, check the derived exports and figure bytes without
the historical archive. This checksum check uses only the standard library.

```sh
.venv/bin/python - <<'PY'
import hashlib
import json
from pathlib import Path

evidence = Path("docs/evidence")
figures = Path("docs/figures")
exports = json.loads((evidence / "evidence_provenance.json").read_text())
manifest = json.loads((figures / "task019_figure_sources.json").read_text())
expected = {evidence / name: sha for name, sha in exports["data_files_sha256"].items()}
expected.update({figures / name: row["png_sha256"] for name, row in manifest.items()})
for path, sha in expected.items():
    if hashlib.sha256(path.read_bytes()).hexdigest() != sha:
        raise SystemExit(f"SHA-256 mismatch for {path}")
print(f"Verified {len(expected)} derived exports and figures")
PY
```

The figure check also regenerates PNGs in memory from the committed exports.
It needs Matplotlib. Exact PNG bytes depend on fonts and the renderer.

```sh
mpldir="$(mktemp -d /tmp/reprocore-mpl.XXXXXX)"
MPLCONFIGDIR="$mpldir" .venv/bin/python scripts/plot_memory_accuracy_tradeoff.py --check
```

Where the original archives and `pilot` extra are available, the following
read-only audit checks stored observations and rebuilds the public evidence
bytes in memory. It uses the pinned train and validation shards.

```sh
PYTHONPATH="$PWD" .venv/bin/python scripts/audit_memory_accuracy_tradeoff.py --check-public
```

[Research summary](research_summary.md) ·
[Task 017 assessment](task017_research_assessment.md) ·
[Task 019 tradeoffs and evidence scope](task019_tradeoff_and_release_readiness.md)
