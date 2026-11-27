# Task 015 · Column-isotropic projected AdamW

Paths marked **local-only** refer to the original experiment archive. The
public release excludes the original experiment data.

All 36 continuations completed. The update is orientation-invariant in exact
arithmetic. In FP32, all 24 rotated-arm validation shifts and all 12
rotation-induced changes in the selection comparison passed their frozen
limits. All 24 rotated-arm comparisons exceeded both frozen parameter-distance
limits. Reproducibility selection finished lower in all six canonical pairs. The
canonical equal-seed mean Δ was **−0.006484444765207191 nats/token** and the sample
SD across the three seed-level means was **0.004543975704641072**. Δ is
reproducibility minus pooled energy.

Scientific report with all 36 final losses and exact signed shifts (local-only, `../results/task015_column_isotropic_study/run/report.md`) ·
Machine-readable results (local-only, `../results/task015_column_isotropic_study/run/raw_results.json`) ·
Five plots (local-only, `../results/task015_column_isotropic_study/run/plots/`)

## Optimizer and proof

For a selected matrix $W\in\mathbb R^{m\times n}$ and a fixed orthonormal
left basis $U\in\mathbb R^{m\times r}$, let $G$ be the clipped full gradient.
Store the projected first moment $M\in\mathbb R^{r\times n}$ and the second
moment $s\in\mathbb R^n$. Both start at zero.

```text
H = U.T @ G
M = beta1 * M + (1 - beta1) * H
s = beta2 * s + (1 - beta2) * H.square().sum(dim=0) / r
Mhat = M / (1 - beta1**t)
shat = s / (1 - beta2**t)
D_projected = U @ (Mhat / (sqrt(shat)[None, :] + eps))
D_tail = tail_scale * (G - U @ H)
W = (1 - lr * weight_decay) * W - lr * (D_projected + D_tail)
```

Dividing by $r$ forms the **mean squared projected coordinate** within a
column. The squared norm sums $r$ projected coordinates. The square root
of the bias-corrected EMA is an exponentially weighted RMS over coordinates
and gradient history. The normalization preserves squared-gradient units
and gives the coordinatewise rule at rank one in exact arithmetic.

Let $Q\in\mathbb R^{r\times r}$ be orthogonal and $U'=UQ$. Then
$H'=U'^\top G=Q^\top H$ and $\lVert H'_{:j}\rVert_2^2
=H_{:j}^\top QQ^\top H_{:j}=\lVert H_{:j}\rVert_2^2$. The two second
moments are equal at zero and receive the same EMA input at every step.
For the first moment, $M'_0=Q^\top M_0=0$. If $M'_{t-1}=Q^\top M_{t-1}$,
then $M'_t=\beta_1 Q^\top M_{t-1}+(1-\beta_1)Q^\top H_t=Q^\top M_t$.
Bias correction is a scalar at each step and preserves both relationships.
Writing $A=\operatorname{diag}((\sqrt{\widehat s}+\epsilon)^{-1})$ for the
shared right-hand scaling, the reconstructed direction is
$U'\widehat M'A=UQQ^\top\widehat M A=U\widehat M A$. Also
$U'U'^\top=UQQ^\top U^\top=UU^\top$, so the residual tail is invariant.
Starting from equal weights, identical gradients at each step give equal
updates, including decoupled decay. Ordinary AdamW receives identical
gradients and states on the common parameters under the same assumptions.

The optimizer keeps CPU FP32 state and disables autocast on its update
path. Standard AdamW owns each unique common parameter once. Missing
gradients skip update and decay, while present zeros advance the counter.
The shared snapshot container stores model tensors, RNG and optimizer
state. Its projected optimizer payload uses `format_version=2` with
`exp_avg_sq` shaped `(n,)`. Existing coordinatewise snapshots keep
`format_version=1` and `(r,n)`. The loaders reject cross-variant payloads
even at rank one. Both frozen replay arms at seed 180, plan A, Haar A
restored from update 20 and reproduced final model, optimizer and numerical
metrics exactly through update 40. [Optimizer](../reprocore/optim/fixed_subspace.py) ·
Replay audit (local-only, `../results/task015_column_isotropic_study/run/replay.json`)

## Frozen inputs and execution

Tasks 012–014 motivated this exploratory mechanism control. The clean
checkout on `main` was at `d114e8521edf091e97ea27e2611761cca5c32e4b`
(Task 014). The supplied `d141e85` revision did not resolve locally. The
freeze records the actual HEAD and SHA-256 for every Python source under
`reprocore/` and `scripts/`, including the uncommitted implementation.

The verified Task 008 step-80 models used initialization/shuffle seeds
180/181, 182/183 and 184/185. The run pinned checkpoint and training
manifests, model tensor hashes, the byte tokenizer, and cached official
WikiText-2 raw train and validation shards at revision
`b08601e04326c79dfdd32d625aee71d232d685c3`. The continuation kept the
two-layer, width-64 model, tied embedding and zero dropout. The official
test shard stayed unopened. Each arm cloned the same checkpoint weights
for its seed and initialized fresh optimizer state.

Plans A and B use archived Task 013 seeds 220 and 221. Calibration
re-extracted the two train-only gradients for each seed and plan. Canonical
and rotated basis tensors, training gradient hashes, and selector and
rotation diagnostics matched Task 014 exactly in all six cells. The
eligible matrices are the Q, K, V and output projection weights and
the MLP up and down weights in both blocks. Candidate rank is 8 and
selected rank is 4. The same parameter-specific sign-corrected Haar
rotations use seeds 240 and 241. Rotation follows subspace selection.
The largest FP32-basis projector entry difference was
`4.938244191343699e-08`, the largest oriented Gram error was
`8.208317301416912e-07`, and the largest captured-energy fraction difference
was `3.888029420640038e-08`.

Schedule 1 uses the exact archived seed-230 batches and SHA-256
`21dd4578ae178a90e2254b90232ec9ddb86c6e8c81eb3bc0b1f191425a6bb156`.
All 36 arms advanced 40 updates at batch size 8, context 64, CPU FP32,
learning rate 0.003, weight decay 0.01, betas (0.9, 0.999), epsilon
`1e-8`, clipping 1.0, and tail scale 1.0. Each evaluation included
119,040 validation targets at steps 0, 10, 20, 30 and 40. The endpoint was
step 40. The two plans were averaged within each seed at the canonical
orientation first, then the three seed means were weighted equally.
Rotations provide diagnostics within each seed and plan.

The sealed protocol SHA-256 is
`aad247bd8aa6602e45b24e36178422819704f54db132422fccbb39295847010d`.
The versioned config SHA-256 is
`38265bd328df86f2b02b88c0ea928e2906bc4dcc9dc9218ee2a2ddb1158ac486`.
Plan A is pinned at
`7330199e46086ee106793ffb8e67ce7611940184c4a0c3a4dac05f38c95e9c71`
and plan B at
`91daddd4de732a2436826651aec19ad7be8b02f303d32e4090eabd2977254b3f`.
Two initial preflight attempts rejected a truncated Task 013 results hash.
The corrected hash matched the historical runtime manifest. No training
occurred during the rejected attempts.
Frozen protocol (local-only, `../results/task015_column_isotropic_study/protocol.json`) ·
[Versioned config](../configs/wikitext2_column_isotropic_study_v1.json) ·
Checkpoint provenance (local-only, `../results/task015_column_isotropic_study/checkpoint_verification.json`) ·
Basis audit (local-only, `../results/task015_column_isotropic_study/run/basis_verification.json`) ·
Rejected preflight (local-only, `../results/task015_column_isotropic_study_preflight_failed/failure.json`)

The archive audit verified 36 final snapshots, two interruption snapshots,
six frozen basis bundles, 1,440 training rows, and 180 validation rows. A
post-run export revision improved marker visibility and plot axes using
the sealed study's measured results. The export revision records both
source hashes, the data hashes, and the revised PNG hashes.
Archive audit (local-only, `../results/task015_column_isotropic_study/archive_verification.json`) ·
Plot export revision (local-only, `../results/task015_column_isotropic_study/export_revision/plot_export_revision.json`)

The synthetic profile preceded training. Its five analytic fixtures covered
identity, signed permutation, both general rotations, and a rank-one
reflection over six updates. Maximum reconstructed direction error was
`4.172325134277344e-07`. The coordinatewise general-rotation positive control
differed by `0.003220289945602417` in weights after one step. The synthetic
storage measurement was 240 versus 300 bytes, matching
$4(r-1)n$ bytes saved. The direct FP64 equation test separately checks the
moments, corrections, placement of epsilon, residual, decay and tied
parameters. Synthetic profile (local-only, `../results/task015_column_isotropic_study/profile/profile.json`) ·
[Optimizer tests](../tests/test_column_isotropic_optimizer.py) ·
[Tiny CLI and aggregation tests](../tests/test_column_isotropic_study.py)

To reproduce from this revision and the pinned local archives, use a
fresh output directory for all three phases.

```sh
PYTHONPATH="$PWD" .venv/bin/python scripts/run_column_isotropic_study.py freeze --output-dir results/task015_reproduction
PYTHONPATH="$PWD" .venv/bin/python scripts/run_column_isotropic_study.py profile --output-dir results/task015_reproduction
PYTHONPATH="$PWD" .venv/bin/python scripts/run_column_isotropic_study.py run --output-dir results/task015_reproduction
```

## FP32 endpoint diagnosis

| Diagnostic | Measured maximum | Frozen limit | Result |
| --- | ---: | ---: | --- |
| Absolute validation-loss shift | 8.496417794212618e-06 | 1e-5 | 24/24 passed |
| Absolute shift in matched Δ | 8.860967492640981e-06 | 2e-5 | 12/12 passed |
| Global maximum absolute parameter difference | 0.0030592058319598436 | 1e-4 | 0/24 passed |
| Global relative L2 parameter difference | 0.00027207279002713333 | 1e-5 | 0/24 passed |

The mean absolute validation-loss shift was `5.920728047651794e-07`
nats/token. The mean absolute change in matched Δ was
`1.1708146782085649e-06`, down from Task 014's
`0.00709311022126106`. The basis computations, projections and reductions
are subject to rounding in finite precision, which can perturb subsequent
gradients in a training trajectory.

The largest individual error in every comparison was
`blocks.0.attn.k_proj.bias`, a common AdamW parameter. The two key biases
accounted for 94.42% to 99.99994% of squared parameter distance. In this
attention implementation, adding a shared key bias adds a query-specific
constant to all visible scores before the softmax. The softmax cancels
that constant in exact arithmetic, giving the bias zero task gradient.
On a fixed scheduled training batch at the two worst endpoints, measured
key-bias gradients were at most `1.34e-9` in FP32 and `3.54e-18` in FP64.
AdamW's `1e-8` denominator floor permits small key-bias gradients to drive
finite updates in this near-zero-gradient regime. Post hoc exchange of
the biases between canonical and rotated endpoints shifted validation by
at most `1.34e-8` nats/token across these two examples, supporting the
functional redundancy explanation. Residual drift outside key biases
also matters for the parameter criterion. Two comparisons still exceeded
both original parameter limits when key biases were excluded in the
diagnostic. The largest error in any selected weight was
`2.5853514671325684e-05`. The original gates and all failures stay in the
record. Post hoc diagnosis (local-only, `../results/task015_column_isotropic_study/run/parameter_drift_diagnosis.json`) ·
Exact per-parameter errors (local-only, `../results/task015_column_isotropic_study/run/parameter_differences.csv`) ·
Failure audit (local-only, `../results/task015_column_isotropic_study/run/failure_audit.json`)

## Selection, storage and next experiment

The canonical seed-level Δ values for seeds 180, 182 and 184 were
−0.006464787452451493, −0.01103821723691878 and −0.0019503296062513
nats/token. Orientation changes produced zero winner reversals, compared
with four in Task 014. Reproducibility selection was favorable under the
new update at this horizon. Both
methods improved from the warm start on every arm. Canonical mean loss
was 2.8316851344 for reproducibility and 2.8381695792 for pooled energy.
Matched historical canonical coordinatewise means were 2.8288435951 and
2.8352297691, respectively. Verified restarted full AdamW averaged
2.8048417235. Its archived step-40 runs matched the checkpoint weights,
schedule, Adam hyperparameters and evaluation. No new full AdamW runs
were required.

Each new arm allocated **209,088 bytes** of persistent optimizer tensors.
The historical allocations were **219,840 bytes** for coordinatewise and
**701,072 bytes** for full AdamW. The savings were 10,752 bytes (4.891%)
and 491,984 bytes (70.176%), respectively. Weights, gradients, activations
and temporary calibration and optimizer tensors are outside these
totals. Projected methods pay for calibration and projection products,
while full AdamW has no basis calibration. Total optimization and
training costs depend on backpropagation, calibration, the update rule
and the runtime. The full Task 015 phase took 88.924 s wall time and
peaked at 360,759,296 bytes (344.0 MiB) process RSS. Six joint calibrations
took 0.272 s in aggregate and the mean optimizer step was about 1.2 ms
per arm. Memory audit (local-only, `../results/task015_column_isotropic_study/run/state_accounting.csv`) ·
Runtime (local-only, `../results/task015_column_isotropic_study/run/runtime.json`) ·
Matched full AdamW (local-only, `../results/task015_column_isotropic_study/full_adamw_reference.json`)

The smaller rotation-induced loss changes isolate one coordinate effect.
Changing the adaptive statistic also changes the optimization dynamics
and state budget, so differences across optimizer types combine these
effects. Selector performance is conditional on this optimizer, model,
data and schedule. A follow-up could compare additional independent warm
starts and continuation schedules at the same new-method state budget.
It could freeze a functional equivalence check alongside raw parameter
distance to measure drift in softmax-redundant parameters explicitly.
