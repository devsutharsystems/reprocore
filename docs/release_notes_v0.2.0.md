# ReproCore v0.2.0 · Draft research release notes

**The scientific advancement criterion failed.** This proposed source
release reports the complete frozen dynamic-allocation experiment as a
negative result. It provides an experimental CPU implementation with
rank reallocation, basis refresh, selected-state resets, exact optimizer
byte accounting, and deterministic checkpoint recovery on the recorded
runtime. [Scientific assessment](task026_scientific_assessment.md)

Task 025B completed 36 continuations across four model initialization seeds
and nine arms, with 180 validation observations. Its saved records report
four exact warm-start replays and five exact designated step-40 continuation
recoveries. Dynamic reproducibility made 100 rank changes and 143 selected
state resets. Its average step-80 difference was −0.00115257 nats/token
against fixed reproducibility, favorable on 2/4 seeds, and −0.00263559
against rank-4 refit, favorable on 3/4. The rule required at least 3/4
favorable seeds against both comparators. Full AdamW finished lower on
all four seeds, with a mean signed gap of +0.04386630 nats/token.

Dynamic reproducibility used 209,088 B of persistent optimizer tensors
versus 701,072 B for restarted full AdamW, a 70.18% reduction. The
fixed and rank-4 refit arms used the same 209,088 B. The results cover a
small Transformer, one capped corpus, an 80-update continuation and a
single frozen CPU runtime. [Public evidence and provenance](evidence/README.md#task-025b-v6-derived-evidence)

The source and curated evidence support a standard-library audit without
corpus or checkpoint downloads. External review reproduced the archived
record-level findings. The tensor-level equalities were recorded by the
local Task 025B verification. Original checkpoints, corpus data, and the
full scientific archive remain local. Package metadata remains `0.1.0`.
This draft awaits independent source review and the owner's release
decision. [Reproduction workflows](reproducibility.md#task-025b-public-record-audit) ·
[Release decision](task026_release_decision.md)
