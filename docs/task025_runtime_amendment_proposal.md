# Task 025B proposed time-only amendment

**Status: proposal only.** The active aggregate scientific execution
ceiling is 1,200 seconds. No other limit is proposed for amendment.

## Proposed amendment text

> Subject to explicit independent approval, change the Task 025B aggregate
> scientific wall-clock ceiling from 1,200 seconds to 1,800 seconds. The
> ceiling covers warm starts, continuations, calibration, validation,
> checkpoint publication, replay, supervisor work, and final audits and
> reports. Retain hard wall-clock monitoring and stop the execution on a
> resource breach. Retain the 1 GiB per-process RSS ceiling, the 128 MiB
> scientific artifact ceiling, the 2.5× preflight safety multiplier and
> the 60-second fixed reserve. Preserve the 36 runs, all seeds, models,
> optimizer methods and settings, data identities, update and evaluation
> schedules, checkpoint and exact replay requirements, and advancement
> criteria. This amendment grants no retry or resume authority. Activate
> only through a separately reviewed, clean committed source and protocol
> freeze, a fresh passing preflight and separate independent Stage B
> authorization.

## Basis for consideration

The protocol sets 20 minutes as an aggregate allowance for sequential
local CPU execution and requires a resource stop. The scientific
comparisons are at fixed update and evaluation points. A time-only
amendment changes the maximum time available to complete and audit the
same planned work. A resource stop still makes incomplete paired
evidence ineligible. [Task 022 execution plan](task022_dynamic_evaluation_protocol.md#hard-engineering-gates)

The table uses the retained sealed v5 preflight. The
`cfc33bac27fb9dbe4e12de495e5fbf4a6b3996d501555f2eae7ea2a037d86c4b`
freeze identifies the workload. The preflight SHA-256 is
`be6c00df68aa778df760e6abe35354f3d604a5e4fe9096d24a698fb0a1060c8c`.
The separately retained v5 engineering diagnostic had an interrupted
holdout and does not supply a complete holdout score.
[V5 preflight](../results/task025_dynamic_study/v5/preflight/preflight.json) ·
[V5 engineering diagnostics](../results/task025_dynamic_study/v5-diagnostics/engineering-blocks-01/implementation-report.md)

| Archived scenario | Projection | Against active 1,200 s | Against proposed 1,800 s |
|---|---:|---:|---:|
| Complete holdout panel | 1,208.828 s | 8.828 s over | 591.172 s under |
| Across all 55 valid receipts and pinned phase floors | 1,330.191 s | 130.191 s over | 469.809 s under |
| Same stress with a one-off 60 s raw pre-work contingency | 1,480.191 s | 280.191 s over | 319.809 s under |

For the first row, weight the holdout role walls in `observations` by
their counts in `role_plan`. The raw cohort total is 459.531287 s.
For the second, take each role's per-phase maximum across its successful
receipts and the corresponding `historical.floors` entry, then weight
by role count. The raw stress total is 508.076358 s. Each projection
applies `60 + 2.5 × raw seconds`. The third row adds 60 raw seconds once
to that stress total. It is a planning contingency for the observed
49.971-second failure before replay work began. It is separate from
the 60-second fixed reserve and is absent from the active gate.
[Failed worker receipt](../results/task025_dynamic_study/v5/preflight/receipts/development-2-replay-rank4_refit.process.json)

The all-observed rows are retrospective stress scenarios. The failed
replay and dependent audit still prevent v5 acceptance. Increasing
only the time ceiling would allow these numerical scenarios to fit.
It would not cure missing evidence or guarantee sufficient headroom on
a future host session. The v6 hardware repair has live startup evidence.
It has no full preflight or cohort completion evidence yet.

The current 1,200-second limit should remain active until any amendment
receives explicit approval. At 1,200 seconds the observed stress model
with its contingency would need about 112 raw seconds of demonstrated
savings. At 1,800 seconds the measured stress scenario has more room for
host variability, but the unchanged RSS and artifact limits must still
pass. Publication and execution remain subject to hard monitoring.
