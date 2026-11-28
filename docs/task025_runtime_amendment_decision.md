# Task 025B approved time-only amendment

The project owner approved the following on November 28, 2026.

> Amend the Task 025B aggregate scientific execution wall-clock ceiling from 1,200 seconds to 1,800 seconds. Preserve all other scientific and resource constraints.

| Stage | Requirement |
| --- | --- |
| Owner approval | The time-only engineering amendment is approved. The implementation records the decision in canonical JSON and pins its SHA-256. |
| Engineering acceptance | An independent reviewer must review the implementation. A clean committed checkout must bind the amendment and this rationale before v6 sealing. |
| Scientific execution approval | A write-once v6 freeze, exact historical parity, a passing fresh v6 preflight and separate independent Stage B authorization are required. |

The aggregate ceiling covers independent warm starts, continuations, calibration, optimizer-state refresh, validation, checkpoint publication, exact independent replay, worker and supervisor work, and final audit and reporting. A resource stop still blocks completion and advancement. Retry or resume requires separate authorization.

The RSS ceiling is 1,073,741,824 bytes per process. The artifact ceiling is 134,217,728 bytes. Preflight retains the 2.5× safety multiplier and 60-second fixed reserve. The original frozen configuration, including its 1,200-second value, and the original Task 022 protocol retain their exact bytes. The policy provides the effective wall limit as separate execution metadata. All 36 runs, seed and method identities, schedules, data, evaluation endpoints, checkpoint integrity, replay and advancement rules retain exact historical parity. [Original Task 022 protocol](task022_dynamic_evaluation_protocol.md)

The proposal reconstructs a 1,208.828-second complete holdout projection and a 1,330.191-second stress projection from retained v5 measurements and historical floors. Adding a one-off contingency of 60 raw seconds for the observed pre-work delay gives 1,480.191 projected seconds. That scenario leaves 319.809 seconds under 1,800. The contingency is a rationale for the time amendment. The estimator and its fixed reserve remain unchanged. The archived run had missing replay and audit evidence. Its measurements give a basis for 30 minutes, with no guarantee that a future panel or execution will fit. [Retained timing evidence and calculation](task025_runtime_amendment_proposal.md)

The policy schema is `reprocore.task025.execution_resource_amendment.v1`. Its canonical SHA-256 is `e15dc6b02cc157c704a819e2e39fda71a6427cd09ec66e308962addcc4105a50`. The v6 seal records the original science, the approved policy and the derived effective limits. The preflight plan, preflight result, Stage B approval and supervisor receipts must carry the same policy digest and effective limits. [Policy record](../configs/task025_execution_resource_amendment_v1.json) · [V6 migration procedure](task025_v6_hardware_migration.md)
