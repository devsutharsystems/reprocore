# Task 025 v5 freeze and resource preflight

V5 carries forward the v4 scientific protocol. The source-bound seal
compares the complete runtime and all ten scientific fields against the
pinned v4 archive, and preserves the independent v2 comparison. It records
the v4 predecessor digest, the new committed source identity, the
estimator identifier, its sampling plan, and the hashes of its archived
timing inputs.

The pinned v4 predecessor is
`eaab2bd1cacef7bcf6ed3fae88b1cad21507019b1df2ae9566657e1c5f69f7c9`.
The v1–v4 freezes remain readable for historical audit and report. The
failed v3 attempt, both checkpoints, and all v4 pilot and diagnostic
records remain in their original directories.

## Source review before sealing

Review the estimator and its diagnostic receipts before committing.
A diagnostic receipt is synthetic and cannot satisfy the execution
gate. The diagnostic CLI reads the pinned v4 metadata without opening
dataset shards. It may run on the uncommitted patch:

```sh
export PYTHONPATH="$PWD"
.venv/bin/python scripts/run_dynamic_allocation_study.py diagnose-preflight \
  --output results/task025_dynamic_study/v5-diagnostics/NEW-EMPTY-DIRECTORY
```

The CLI exclusively creates the output directory. It returns exit code
3 and records `BLOCKED` because an engineering diagnostic carries no
execution authority. Its record also reports all measurement and
resource blockers.

## Seal and verify the reviewed commit

After independent source review and commitment, use a clean checkout of
the reviewed commit on `research/dynamic-allocation-v0.2`. Preserve the
pinned v2 and v4 bundles, all five archived timing inputs, and the
historical train and validation manifests. The loader verifies only
train and validation. The seal requires every fingerprinted source file
to match the reviewed Git tree.

```sh
(
  set -eu
  export PYTHONPATH="$PWD"
  test "$(git branch --show-current)" = research/dynamic-allocation-v0.2
  test -z "$(git status --porcelain=v1 --untracked-files=all)"
  test ! -e results/task025_dynamic_study/v5
  test ! -L results/task025_dynamic_study/v5
  .venv/bin/python scripts/run_dynamic_allocation_study.py freeze-inputs
  .venv/bin/python scripts/run_dynamic_allocation_study.py validate-freeze
)
```

Keep the new `reprocore.task025.freeze.v5` seal with its commit and
SHA-256. Validation must return `VERIFIED` with 36 planned runs.

## Fresh resource preflight and approval

From that checkout, run the read-only input verifier and synthetic
resource benchmark in a new output directory:

```sh
export PYTHONPATH="$PWD"
.venv/bin/python scripts/run_dynamic_allocation_study.py preflight
```

Each preflight fixes the order before measuring two development rounds
and one later holdout round. Each round runs the supervisor verification,
one synthetic warm-start segment, one independently restored synthetic
warm replay, initial calibration, the nine synthetic arm segments, five
independent synthetic replays and a 36-record reporting/audit workload.
All data used for model updates and evaluation is synthetic. The sealed
preflight includes real train/validation verification in worker setup to
price the actual input-verification path. Every evaluation traverses all
233 synthetic batches and visits exactly 119,040 target tokens.

For each role the ledger separates setup, first update, the remaining
update block, full-pass evaluation, calibration, checkpoint and residual
work. The estimator sums the development maxima for disjoint portions,
including applicable pinned archive floors. It multiplies by the exact
number of scientific occurrences, applies 2.5×, and adds 60 seconds once.
Forecasts from the two development rounds and the later holdout are
also reported using complete worker walls. The reporting audit runs in
an existing supervisor during science, so the separate diagnostic audit
process launch and its synthetic fixture construction are excluded.
The holdout never fits the time bound. A holdout that exceeds the
development role wall, complete validation block or individual complete
pass allowance blocks the gate and its raw evidence is retained.
The engineering diagnostic has a 300-second aggregate and 30-second
worker cap. The sealed preflight and the scientific runner retain the
frozen 1,200-second aggregate ceiling.

The estimates are empirical upper planning allowances under measured
conditions. No distribution-free confidence or hard host scheduling
guarantee follows from this sample size. A missing, invalid, failed or
interrupted measurement, a holdout excursion, or a resource projection
over a frozen ceiling yields `BLOCKED`. Existing wall, per-process RSS
and artifact supervisors remain active. Retain all output after either
status.

Stage B requires a fresh v5 `READY` receipt and a separate independent
write-once approval bound to the v5 seal and the raw bytes of that
preflight receipt. The old v3 approval is archival evidence. This
procedure conveys no Stage B authorization.

## Historical v4 audit

```sh
export PYTHONPATH="$PWD"
.venv/bin/python scripts/run_dynamic_allocation_study.py \
  --bundle results/task025_dynamic_study/v4/inputs audit-results \
  --cohort results/task025_dynamic_study/v4/cohort
```
