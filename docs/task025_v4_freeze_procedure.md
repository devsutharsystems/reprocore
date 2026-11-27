# Task 025 v4 freeze procedure

The v3 attempt stopped during seed 260 warm-start replay. The worker
parsed a successful `system_profiler` response that lacked
`SPHardwareDataType`. The command's one-second internal deadline can
produce partial output with a successful exit. The original logs
identify the missing record. They do not establish what led the
profiler to return an incomplete report in that invocation.

The v4 probe permits two profiler attempts, each with a three-second
subprocess timeout, then one isolated, two-second fallback. The fallback
queries `machdep.cpu.brand_string`, `hw.model` and `hw.memsize` using
macOS `sysctlbyname`. It formats memory from the exact byte count.
Each successful identity requires a single complete probe and agreement
with any usable fields from earlier attempts. The process caches
successful evidence and fails verification on conflicts or exhaustion.
The runtime recorded in the seal retains the same fields and exact
comparison as v3.

## After independent review and commitment

Use the reviewed commit on `research/dynamic-allocation-v0.2` and the
existing pinned train/validation corpus, historical manifests, and
archived v2 and v3 input bundles. Preserve the failed v3 cohort and its
two seed 260 checkpoint payloads under
`results/task025_dynamic_study/v3/cohort`. The v4 freeze compares the
ten scientific fields with both pinned archives and requires the full
live runtime to match v3. It records the v3 digest as its predecessor
and fingerprints the new clean Git HEAD and its source bytes.

Run the following from the repository root after confirming HEAD is the
reviewed commit. The source guard also checks for staged, unstaged and
non-ignored untracked files and verifies every fingerprinted file
against its committed blob.

```sh
(
  set -eu
  export PYTHONPATH="$PWD"
  test "$(git branch --show-current)" = research/dynamic-allocation-v0.2
  test -z "$(git status --porcelain=v1 --untracked-files=all)"
  test ! -e results/task025_dynamic_study/v4
  test ! -L results/task025_dynamic_study/v4
  .venv/bin/python scripts/run_dynamic_allocation_study.py compare-v2
  .venv/bin/python scripts/run_dynamic_allocation_study.py freeze-inputs
  .venv/bin/python scripts/run_dynamic_allocation_study.py validate-freeze
)
```

Expect a write-once `reprocore.task025.freeze.v4` seal under
`results/task025_dynamic_study/v4/inputs` followed by `VERIFIED` and
36 planned runs. Record the new Git HEAD and the SHA-256 reported by
both commands. Stop on any error and retain the existing evidence.

The same CLI's `preflight` command is a separate, non-scientific pilot
for the new freeze. Its default output is
`results/task025_dynamic_study/v4/preflight`. Stage B requires that
preflight to record `READY` under the existing resource ceilings and
a new independent, write-once approval bound to the v4 freeze and
the raw bytes of its preflight. The v3 approval and checkpoints
remain evidence of the previous attempt. This procedure grants no
scientific execution authorization.

## Read-only access to v3

```sh
export PYTHONPATH="$PWD"
.venv/bin/python scripts/run_dynamic_allocation_study.py \
  --bundle results/task025_dynamic_study/v3/inputs audit-results \
  --cohort results/task025_dynamic_study/v3/cohort
.venv/bin/python scripts/run_dynamic_allocation_study.py \
  --bundle results/task025_dynamic_study/v3/inputs report \
  --cohort results/task025_dynamic_study/v3/cohort
```
