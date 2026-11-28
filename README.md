# ReproCore

ReproCore studies whether recurrent gradient directions can guide the use of a
limited optimizer-state budget in a language model.

**The v0.2.0 research advancement criterion failed.** Task 025B completed all
36 continuations across four seeds. Dynamic reproducibility moved ranks, with
lower step-80 loss on 2/4 seeds against fixed reproducibility and 3/4 against
rank-4 refit. The preregistered rule required at least 3/4 against each.
Restarted full AdamW finished lower on all four seeds.
[Scientific assessment](docs/task026_scientific_assessment.md)

Dynamic reproducibility used **209,088 B** of persistent optimizer tensors,
**70.18% less** than full AdamW's **701,072 B**. Fixed reproducibility and
rank-4 refit also used 209,088 B. These totals cover persistent optimizer
tensors. [Public evidence](docs/evidence/README.md#task-025b-v6-derived-evidence)

The research code measures gradient-subspace overlap and held-out gradient
energy in a tiny decoder-only Transformer. Its two fixed dense FP32 CPU optimizer
prototypes keep Adam-style moments inside a fixed left subspace. One stores a
second moment per projected coordinate, and the other shares a second moment
across the coordinates in each column. Both support a first-order residual
update and use ordinary AdamW for unselected parameters. A separate experimental
CPU optimizer evaluates dynamic allocation and basis refresh. The experiment
infrastructure includes seeded data ordering, frozen protocols, state-byte
accounting, and checkpoint verification and replay under matched CPU settings.
[Optimizer API](docs/optimizer_api.md) · [Research summary](docs/research_summary.md)

## Historical v0.1.0 findings

The WikiText-2 pilot measured recurrent gradient subspaces relative to its
isotropic null. Reproducibility-aligned directions captured more held-out
gradient energy on average in several designs, with smaller and mixed effects
under changes to seeds and sampling plans. Gradient-energy capture and
optimizer validation loss are separate measured outcomes.
[Research assessment](docs/task017_research_assessment.md#gradient-geometry-and-prediction)

In Task 018, the column-isotropic optimizer used **209,088 bytes** of persistent
optimizer tensors, including its fixed bases. Restarted full AdamW used
**701,072 bytes**, a **70.18% reduction** for the projected layout. These totals
cover optimizer tensors only. Per-method peak training memory was unavailable.
Measured update compute was slower for reproducibility selection than for
pooled energy, the two-draw random average, and full AdamW.
[Memory accounting](docs/evidence/optimizer_memory_comparison.csv) ·
[Compute and memory scope](docs/task019_tradeoff_and_release_readiness.md)

| Step-80 comparator | Reproducibility minus comparator (nats/token) | Blocks favoring reproducibility |
| --- | ---: | ---: |
| Pooled energy, equal state | −0.003224 | 4/6 |
| Mean of two random subspaces, equal state | −0.005706 | 5/6 |
| Restarted full AdamW | +0.063951 | 0/6 |

Negative differences favor reproducibility. The study used three warm-start
initializations, two calibration plans and 48 unique continuations. The plans
share initializations and control runs. Differences are averaged over plans
within each seed and then over seeds. The selector comparisons are exploratory.
[Matched selector plot](docs/figures/task019_matched_step80.png) ·
[Seed and endpoint summaries](docs/evidence/task018_loss_summary.csv)

![Step-80 validation loss versus persistent optimizer-state bytes. Hybrid first order used the least state, full AdamW had the lowest loss, and reproducibility selection fell between them.](docs/figures/task019_memory_loss_frontier.png)

*Task 018 descriptive frontier across three model seeds. The loss axis is zoomed.*
[Figure provenance](docs/figures/task019_figure_sources.json) ·
[Optimizer-state breakdown](docs/figures/task019_optimizer_state.png) ·
[Derived evidence bundle](docs/evidence/README.md)

## Install and verify on CPU

From a checkout, use Python 3.12 and a new virtual environment. Installation
resolves dependencies from your configured package source. The smoke command
runs one deterministic update with synthetic gradients and requires no data or
checkpoint download.

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install .
.venv/bin/python -I -m reprocore.smoke_fixed_subspace
```

The smoke exits successfully with `"status": "ok"`, `"updates": 1` and
`"optimizer_state_bytes": 52`. The verified environment is Python 3.12.16 and
PyTorch 2.15.0 on macOS arm64. The current distribution metadata is `0.1.0`.
[Installation and compatibility](docs/installation.md)

## Reproducibility and documentation

1. **Unit verification.** Run the synthetic test suite and Ruff in a configured
   development checkout.
2. **Synthetic optimizer smoke.** Run the packaged CPU module above, or use the
   source wrapper from the checkout.
3. **Public Task 025B evidence audit.** Run
   `python3 -I scripts/audit_task026_evidence.py` from the checkout root.
   The standard-library auditor recomputes the published results from
   CSV and JSON. The original run used frozen commit
   `337371e59848339928f5b0dd6311d3141d61e9bf`. The release documentation and
   public exports were prepared after execution.
4. **Historical research reproduction.** Inspect the committed configurations,
   reports, derived Task 018 tables and Task 019 figures. Paths marked
   **local-only** identify files in the original experiment archives. The
   public release excludes those archives, cached WikiText-2 shards and
   historical checkpoints. Rerunning the experiments requires these inputs.

[Verification commands](docs/reproducibility.md) ·
[Development and historical workflows](docs/experiment_workflows.md) ·
[Attribution](docs/attribution.md) ·
[Historical v0.1.0 release notes](docs/RELEASE_NOTES_DRAFT.md) ·
[Draft v0.2.0 research release notes](docs/release_notes_v0.2.0.md) ·
[Task 026 release decision](docs/task026_release_decision.md)

Task 026 recommends a versioned source and evidence release subject to
independent review and owner authorization. Package metadata remains `0.1.0`.

## Limitations and future work

The measured tradeoff comes from one tiny architecture and corpus under short
continuations. Full AdamW achieved lower validation loss at both endpoints.
Task 025B records time to matched quality at its scheduled evaluations.
System-level memory savings and behavior on larger models remain unverified. Column-isotropic scaling is equivariant under equivalent
basis rotations in exact arithmetic. The recorded FP32 loss checks passed and
the strict model-parameter checks failed.

Future studies could compare low-state baselines over longer schedules,
isolate the effects of state resets, and measure peak training memory with
controlled timing and memory instrumentation.
[Scientific limitations](docs/research_summary.md#limits-and-future-work)

## License

ReproCore's own work is licensed under the Apache License 2.0. WikiText-2
and third-party dependencies retain their upstream terms.
[Apache License 2.0](LICENSE) · [Dataset and dependency attribution](docs/attribution.md)
