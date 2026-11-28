# Task 025 v6 hardware verification migration

The v5 preflight failed before its rank-4 replay worker entered the
synthetic workload. Each of its three hardware subprocesses timed out.
The receipt establishes subprocess timeouts. It cannot identify the
cause of the delay or establish a numerical replay failure.

V6 uses the system library's `sysctlbyname` interface inside each
worker. It reads only hardware model, physical memory and CPU brand
string. Buffers have fixed capacities. The probe checks return codes,
errno, byte counts, string termination and the memory representation.
The only normalization is the existing exact conversion from bytes to
whole GB or MB. Each worker compares the entire live runtime with the
seal and writes a hardware receipt. A missing key, malformed result or
runtime difference blocks that worker. The implementation uses no
identity cache or subprocess fallback.

Receipts distinguish `COMPLETE`, `INCOMPLETE`, `CONTRADICTORY` and
`FAILED`. A worker that the parent times out before a receipt is
available is recorded as `SUPERVISOR_TIMEOUT`. This means verification
was unconfirmed at the deadline. It does not diagnose a particular
native call. A workload timeout after verification retains the completed
hardware receipt and the parent still records a resource stop. The
native call has no separate Python timeout. Termination uses the existing
outer worker supervisor.

## Seal after independent source review and commitment

Retain the pinned v2, v4 and v5 input bundles, the archived timing
inputs, and all v3–v5 results. V5 is historical at SHA-256
`cfc33bac27fb9dbe4e12de495e5fbf4a6b3996d501555f2eae7ea2a037d86c4b`.
The v6 lineage requires the full v5 runtime and exact equality of all
ten scientific fields. It also checks the existing v2 and v4 references.
Use a clean checkout of the reviewed commit so each fingerprinted
source file matches its committed Git blob.

```sh
(
  set -eu
  export PYTHONPATH="$PWD"
  test "$(git branch --show-current)" = research/dynamic-allocation-v0.2
  test -z "$(git status --porcelain=v1 --untracked-files=all)"
  test ! -e results/task025_dynamic_study/v6
  test ! -L results/task025_dynamic_study/v6
  .venv/bin/python scripts/run_dynamic_allocation_study.py freeze-inputs
  .venv/bin/python scripts/run_dynamic_allocation_study.py validate-freeze
)
```

The expected output is a new write-once `reprocore.task025.freeze.v6`
seal under `results/task025_dynamic_study/v6/inputs` and a validation
receipt for 36 planned runs. Confirm that `v5_comparison` identifies
the exact predecessor and records ten matched hashes. The corpus
adapter opens train and validation only.

## Whole-cohort preflight and approval

An eventual run requires a fresh source-bound v6 preflight and fresh
independent Stage B approval. The v6 seal records the whole-cohort
estimator, its evaluation rule, the sampling plan, and the pinned
historical timing inputs. The approved execution gate requires a
`reprocore.task025.preflight.v6` receipt bound to the v6 freeze, with
both the holdout and stress projections within the sealed limits.
The approval must name the same freeze and hash the exact preflight
bytes. The v5 receipt remains historical.

The preflight declares two development panels and one later holdout
panel before launching any workers. Each panel measures a complete
representative block for each of the 19 roles. It times full validation
passes of 233 synthetic batches. Every timing ledger must account for
the expected updates, validation, calibration and checkpoint events.
The audit includes replay verification. If an audit prerequisite
fails, the preflight records the dependent audit as blocked. Missing or
invalid evidence and resource stops independently block acceptance.

For each complete panel the runtime projection is
`60 + 2.5 × sum(role count × measured complete role wall)`.
The independent holdout is scored against the fixed **1,200-second**
ceiling. Its outcome is independent of the development maxima.
The development projections and original role observations remain
separate. Per-role and validation-pass excursions remain diagnostic.

The conservative stress projection is
`60 + 2.5 × sum(role count × sum(maximal phase seconds))`.
Each phase maximum is taken across all observed complete panels and
the corresponding pinned historical floor. This preserves slow
holdout costs even when another role is faster. No failed or partial
panel can supply a successful stress projection. The phases partition
each measured role wall. The synthetic audit's standalone launch and
fixture construction are excluded because the scientific audit runs
in the continuation supervisor. The measurement counts reconcile to
53 worker launches, two supervisor verifications, one complete audit,
3,560 updates, 190 evaluations, 69 calibrations and 77 publications
including four shared-basis artifacts.

A preflight can pass only if the independent holdout and the
all-observed stress projection both fit the ceiling, all required
workers and ledgers are valid, and the projected RSS and artifact
budgets are respected. The stress projection is at least as large as a
complete observed panel's projection, so an under-budget holdout
does not by itself validate the stress projection. Two development
panels and one holdout do not establish a formal confidence level for
future runtimes.

The **1,200-second, 1 GiB and 128 MiB** ceilings, 2.5× multiplier and
60-second reserve continue to apply. The separate [time-only amendment
proposal](task025_runtime_amendment_proposal.md) is inactive. This
migration procedure authorizes neither a preflight nor scientific
execution.

Historical audit remains available by passing both archived paths:

```sh
export PYTHONPATH="$PWD"
.venv/bin/python scripts/run_dynamic_allocation_study.py \
  --bundle results/task025_dynamic_study/v5/inputs audit-results \
  --cohort results/task025_dynamic_study/v5/cohort
```
