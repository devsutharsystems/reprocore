# ReproCore v0.1.0 draft release notes

**Draft for local review.** Research-engineering v1 is the milestone name.
The Python distribution version is `0.1.0`.

## What ReproCore does

ReproCore studies whether gradient directions that recur across minibatches
can guide the use of a limited optimizer-state budget. The repository includes
an instrumented tiny decoder-only Transformer, deterministic byte tokenization
and data ordering, gradient-subspace analysis, and fixed-subspace optimizer
prototypes for dense FP32 CPU tensors.

- `FixedSubspaceAdamW` stores first and second moments per projected coordinate.
  `ColumnIsotropicProjectedAdamW` stores the projected first moment and shares
  a second moment across projected coordinates within each column.
- Both use caller-supplied fixed orthonormal bases and ranks. A configurable
  first-order residual tail handles the orthogonal component. Common parameters
  keep their ordinary AdamW updates.
- Experiment runners record configurations, sampling plans, tensor-storage
  measurements, validation loss and run provenance. Checkpoint tooling validates
  saved state and supports deterministic CPU continuation under matched settings.
- The source candidate includes the Task 018 derived tables, Task 019 figures
  and their provenance, together with the experiment runners and frozen configs.
  The public source excludes cached WikiText-2 shards, historical checkpoints,
  basis bundles and raw run archives. Paths marked **local-only** in the
  historical reports identify files in those archives.

[Optimizer API](optimizer_api.md) · [Derived research evidence](evidence/README.md) ·
[Reproducibility levels](reproducibility.md)

## Research results and limits

The tiny Transformer and WikiText-2 studies measured recurrent gradient
structure and some held-out predictive value from reproducibility-aligned
directions. Effect sizes varied with the initialization and sampling plan.
Gradient-energy capture and validation loss measure different outcomes.
[Research summary](research_summary.md)

At step 80 of the matched Task 018 continuation, the reproducibility selector
finished **−0.003224 nats/token** against pooled energy and **−0.005706** against
the mean of two random subspace draws at the same optimizer-state budget. Its
loss was **+0.063951 nats/token** against restarted full AdamW, which finished
lower in all six matched blocks. The means weight three reused warm-start
initializations equally after averaging over their two calibration plans. Some
controls are shared across plans. The selector results are exploratory.
[Loss summaries](evidence/task018_loss_summary.csv) ·
[Task 018 design](task018_strong_baselines.md)

The column-isotropic projected layout used **209,088 bytes** of persistent
optimizer tensors including bases, versus **701,072 bytes** for full AdamW
(**70.18% fewer**). Per-method peak training memory remains unavailable.
Reproducibility selection recorded slower update compute than full AdamW and
the two primary state-matched controls. Time to matched quality, larger models
and production workloads remain unverified. The column-isotropic rule is
rotation equivariant in exact arithmetic under equivalent initialization.
The FP32 loss checks passed and strict model-parameter checks failed. Dynamic
allocation, basis refresh, rank redistribution and state transport remain
research proposals.
[Memory accounting](evidence/optimizer_memory_comparison.csv) ·
[Tradeoff audit](task019_tradeoff_and_release_readiness.md) ·
[FP32 orientation checks](task015_column_isotropic_optimizer.md)

## Install and run the synthetic CPU smoke

Use a new environment from a source checkout or the unpacked source distribution.

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install .
.venv/bin/python -I -m reprocore.smoke_fixed_subspace
```

The smoke uses literal FP32 gradients, performs one update and reports
`"status": "ok"` and `"optimizer_state_bytes": 52`. It needs no dataset or
checkpoint download. The local candidate verification used macOS 27.2.1
arm64 (Apple M2, 8 GB), Python 3.12.16 and PyTorch 2.15.0. See the installation
guide for development extras and platform limits.
[Installation guide](installation.md) · [Candidate verification](task021_release_candidate.md)

## Publication plan

The selected destination is the public GitHub repository
`devsutharsystems/reprocore`, with proposed tag `v0.1.0`. PyPI publication
is deferred. The owner approved Apache License 2.0 for ReproCore's own work.
The source distribution and wheel include the license. WikiText-2 and
third-party dependencies retain their upstream terms. The pinned upstream
dataset card gives inconsistent license information. Corpus redistribution
is outside the selected scope.
[Apache License 2.0](../LICENSE) · [Publication scope](attribution.md#owner-decisions-before-publication)
