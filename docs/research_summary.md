# ReproCore research summary

ReproCore studies whether repeated gradient directions can guide where a
language model spends its optimizer state. Its fixed-subspace prototype trades
persistent optimizer tensors for higher validation loss relative to full
AdamW. In one matched WikiText-2 continuation study, a reproducibility-selected
basis improved mean validation loss over two equal-state references.

## Task 025B dynamic allocation

The frozen v6 study tested dynamic reproducibility in a four-seed cohort.
All 36 continuations completed, with 180 audited validation observations.
The **preregistered advancement criterion failed**. Mean step-80 differences
for dynamic reproducibility minus fixed reproducibility and rank-4 refit were
−0.00115257 and −0.00263559 nats/token, with lower loss on 2/4 and 3/4 seeds,
respectively. Against full restarted AdamW, the mean gap was +0.04386630
nats/token and all four seeds favored AdamW.

Dynamic reproducibility made 100 rank changes and 143 selected-state resets.
It used 209,088 bytes of persistent optimizer tensors, the same as the two
primary comparators and 70.18% less than restarted full AdamW. The engineering
results establish exact budget accounting and recorded numerical recovery
under the frozen CPU setup. The loss results leave the scientific superiority
hypothesis unconfirmed. [Task 026 assessment](task026_scientific_assessment.md) ·
[Task 025B evidence](evidence/README.md#task-025b-v6-derived-evidence)

## Fixed-subspace mechanism

For each selected weight matrix, calibrate an orthonormal left basis `U`
once at a warm checkpoint. Reproducibility selection pairs principal directions
from the leading left singular subspaces of two training-minibatch gradients
and orthonormalizes their leading midpoint directions. Pooled energy uses the
leading left singular vectors of the two gradients concatenated columnwise.
Random controls use two seeded Gaussian QR bases.

For a clipped gradient `G`, the selected optimizer computes `H = U.T @ G`.
The column-isotropic variant keeps an exponential first moment of `H` and,
for each column `j`, an exponential second moment of
`sum(H[:, j]**2) / r`, where `r` is the fixed rank. With bias-corrected
moments `M_hat` and `s_hat`, its update direction is

```text
U @ (M_hat / (sqrt(s_hat)[None, :] + epsilon))
    + tail_scale * (G - U @ H)
```

Selected weights also receive decoupled weight decay. The coordinatewise
variant maintains one second moment per projected coordinate. Common
parameters in both variants use ordinary AdamW. The residual-only ablation
keeps the same basis and updates the orthogonal component alone. The hybrid
first-order controls use the full clipped gradient for the selected weights
and AdamW for the common parameters. Bases and ranks remain fixed throughout
each continuation. [Optimizer source](../reprocore/optim/fixed_subspace.py) ·
[Selector source](../reprocore/analysis/predictive.py) ·
[First-order controls](../reprocore/optim/strong_baselines_optim.py)

## Historical v0.1.0 evidence

- **Gradient geometry.** On one small model, mean normalized rank-4 subspace
  overlap was 0.5807 at step 80 against a mean of 0.0572 for the matched
  isotropic null. These correlated matrix and minibatch measurements establish
  non-isotropic overlap under the selected null. On the original three
  checkpoints, rank-2 held-out gradient-energy capture improved by 4.959
  percentage points on one frozen validation design, by 1.676 on the crossed
  validation design, and by 0.713 on the historical official test design
  (one negative seed). These are historical results and use a different
  outcome from optimizer continuation loss. [Prior research assessment](task017_research_assessment.md#gradient-geometry-and-prediction)
- **Matched optimizer design.** Task 018 used a 2-layer decoder Transformer
  with 87,616 unique FP32 parameters, width 64, four heads, a 64-token context,
  and a 257-token UTF-8 byte vocabulary. It used 64 capped articles per
  permitted split from pinned WikiText-2, 119,040 validation target tokens,
  legacy warm starts from three Task 016 initializations, two train-only
  calibration plans, one 80-update schedule, and rank 4 on 12 matrices.
  There were 48 unique continuations. The two random draws, three first-order
  rates, and restarted AdamW were shared across plans within each seed.
  [Frozen design configuration](../configs/wikitext2_strong_baselines_v1.json) ·
  [Unique run endpoints](evidence/task018_unique_runs.csv)
- **Validation loss.** At step 80, reproducibility minus pooled energy was
  **−0.003224 nats/token** (4/6 blocks favored reproducibility) and
  reproducibility minus the mean of two random draws was **−0.005706**
  (5/6 blocks). All three seed means favored reproducibility in both
  comparisons. Against restarted full AdamW, the gap was **+0.063951**
  and all six matched blocks favored full AdamW. The selected adaptive
  component yielded a **−0.016631** gap against its residual-only ablation,
  which jointly measures projected direction coverage and adaptive scaling.
  At step 40 the pooled and random-average gaps were smaller (−0.000866 and
  −0.000352), and two residual-only blocks favored the ablation.
  [Paired endpoints](evidence/task018_matched_deltas.csv) ·
  [Seed and endpoint summaries](evidence/task018_loss_summary.csv)
- **Persistent storage.** Projected adaptive state used **209,088 bytes**
  including bases, versus **701,072 bytes** for full AdamW, a **70.18%**
  reduction in optimizer tensor storage. Model parameters occupy 350,464
  additional bytes under each method. Model parameters plus optimizer tensors
  occupy 559,552 versus 1,051,536 bytes, a **46.79%** reduction in these two
  categories combined. Tail-only and hybrid first-order used 191,072 and
  176,736 bytes of optimizer storage. Peak training memory by method was
  unavailable. [Memory accounting](evidence/optimizer_memory_comparison.csv)
- **Compute.** Joint learned calibration took 0.241 seconds over six cells.
  Six random basis bundles took 0.0125 seconds to construct in total.
  Reproducibility averaged 1.185 ms per optimizer call, compared with
  0.835 ms for full AdamW. Its measured update compute was slower than
  the pooled, repeated-random average and AdamW references. With the recorded
  timing differential, compute-only amortization against the random average
  has no finite break-even. The 121-second study peak was 348 MiB of process
  RSS across sequential runs. [Timing data](evidence/task018_compute.csv) ·
  [Timing assumptions and resource scope](evidence/task018_compute_context.json)
- **Tradeoff.** The descriptive step-80 memory–loss frontier includes full
  AdamW, reproducibility, and the hybrid first-order control at rate 0.030.
  Within each matched block, the lowest loss among equal-state adaptive
  selectors varied. The 0.030 hybrid used less state and finished lower than
  each tail-only selector in the measured blocks. The two objectives support
  a memory–validation-loss frontier for this design. Comparable time to a
  quality target and isolated peak RSS are unavailable.
  [Matched and descriptive Pareto results](evidence/task018_pareto_step80.csv)

![Task 018 memory versus validation loss. Nondominated descriptive points are hybrid first order at 176,736 bytes, reproducibility at 209,088 bytes, and full AdamW at 701,072 bytes.](figures/task019_memory_loss_frontier.png)

## Limits and future work

The measured storage reduction is exact for the recorded tensor layouts.
Selector effects are exploratory. Only three previously studied model
initializations, one architecture and corpus, short continuation from
checkpoints, and one Task 018 training schedule support the final-loss
comparison. Tasks 015 and 016 reported noticeably different pooled-energy
effect sizes and different cohorts and schedules. The column-isotropic
update is rotation equivariant in exact arithmetic under equivalent
initialization. Task 015 passed its FP32 loss gates and failed its FP32
parameter-level gates. Full AdamW had better loss at both Task 018 endpoints.
There is no evidence here of lower end-to-end compute, broader optimizer
superiority, or production performance. [Task 015 FP32 results](task015_column_isotropic_optimizer.md) ·
[Task 016 independent-seed results](task016_independent_seed_study.md)

The experimental dynamic implementation adds allocation, basis refresh, exact
state accounting, and checkpoint recovery on the recorded CPU stack. The
evaluated policy resets changed selected state. Four seeds, the same tiny
architecture, and the 80-update continuation constrain comparisons. A future
preregistered study could measure reset effects, test longer schedules and more
model and corpus families, and control timing and peak-memory measurements. [Task 019 audit and release decision](task019_tradeoff_and_release_readiness.md) ·
[Public evidence guide](evidence/README.md)
