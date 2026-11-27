# Task 012 · Fixed-subspace optimizer pilot

Paths marked **local-only** refer to the original experiment archive. The
public release excludes the original experiment data.

In one warm-started CPU run, the reproducibility-selected and pooled-energy-selected
optimizers finished at **2.801799** and **2.811579** validation nats/token,
respectively, a paired difference of **−0.009780**. Both used **219,840 bytes** of
persistent optimizer tensor storage. Restarted full AdamW reached **2.756677**
with **701,072 bytes** of optimizer storage. These are descriptive results for
one training seed, calibration plan, and continuation schedule.
Raw results (local-only, `../results/task012_fixed_subspace/run/raw_results.json`) ·
Comparison summary (local-only, `../results/task012_fixed_subspace/run/summary.json`)

## Update and parameter partition

For an FP32 matrix $W$ with gradient $G$, the optimizer holds a fixed orthonormal
left basis $U$ and computes

```text
H = U.T @ G
M = beta1 * M + (1 - beta1) * H
V = beta2 * V + (1 - beta2) * H.square()
Mhat = M / (1 - beta1**t)
Vhat = V / (1 - beta2**t)
D = U @ (Mhat / (sqrt(Vhat) + eps)) + tail_scale * (G - U @ H)
W = (1 - lr * weight_decay) * W - lr * D
```

The projected moments start at zero. The tail takes a scaled first-order step
and parameter decay is applied once. A missing gradient skips the parameter's
step, moments, and decay. A present zero gradient advances the state and applies
decay. The projected wrapper rejects nonfinite gradients across both paths before
updating any parameters. All three pilot arms apply the same global clipping
function before the optimizer step.

The 12 selected weights are `blocks.{0,1}.attn.{q_proj,k_proj,v_proj,out_proj}.weight`
and `blocks.{0,1}.mlp.{up_proj,down_proj}.weight`. The remaining 24 trainable
parameters share one ordinary AdamW group in each projected arm. The tied
token embedding and language-model head enter this group once under the
embedding name. The full reference puts all 36 unique trainable parameters
in one AdamW group. Coordinatewise Adam depends on the coordinate system,
so rotating an orthonormal basis within the same span can change the update.
The numerical reference test uses the identity basis.
[Optimizer implementation](../reprocore/optim/fixed_subspace.py)

## Frozen inputs and training

The runner verified the pinned Task 008 seed-180 checkpoint at step 80, its run
and metadata manifests, metric history and model configuration using the existing
checkpoint verification code. The checkpoint SHA-256 is
`45a465b84eea93f9c8bce682184a35687ab4cec958bb5add596109d7ef6bfdd4`.
Each arm cloned its FP32 weights, including the tied embedding, and reset
its optimizer. The higher-memory reference is restarted AdamW. The original
run used initialization seed 180 and shuffle seed 181.

The model is the two-layer, width-64, four-head byte-token Transformer with MLP
ratio 2, a 257-token vocabulary, and zero dropout. The runner reverified the
cached official WikiText-2 train and validation shards against the historical
corpus manifest, with corpus fingerprint
`6870c4d5b8519f0d60abae66425ef5108ec6d1b43ce43318c1bd1fa51bba0b82`.
The Task 008 preprocessing limits of 64 articles and 2,048 bytes per article were
retained. The run opened the train and validation shards. The test shard stayed
unopened.
Initial checkpoint provenance (local-only, `../results/task012_fixed_subspace/run/initial_model_provenance.json`) ·
Dataset manifest (local-only, `../results/task012_fixed_subspace/run/dataset_manifest.json`)

Calibration seed 220 sampled 16 distinct training articles, then one 64-token
window with shifted targets per article. A and B each used eight windows and
shared zero source articles, exact example hashes, or token positions. The two
unclipped FP32 gradient sets came from the same model weights in evaluation mode.
The Task 007 routine fit rank-8 candidate spaces and rank-4 principal-direction
midpoints for reproducibility, and took the leading rank-4 left singular space of
`torch.cat([G_A, G_B], dim=1)` for pooled energy. All bases resolved with no
insufficient-rank or ambiguous-cutoff failures. The runner checks those statuses
for every matrix and stops the configuration on failure. Per-matrix gradient and
basis hashes, diagnostics and the source-window identifiers are saved. The
calibration plan SHA-256 is
`fc562bd28f5691aa597c9a241165afc9f0019800d90886253d368c544e08875f`.
Calibration plan (local-only, `../results/task012_fixed_subspace/run/calibration_plan.json`) ·
Basis provenance (local-only, `../results/task012_fixed_subspace/run/basis_provenance.json`)

Continuation seed 221 sampled 320 windows without replacement from the 1,984
training windows, excluding the exact A/B indices. All three arms consumed this
new immutable schedule. A/B articles could contribute other windows, and the
continuation may revisit windows seen during Task 008. The runner froze the plan
with SHA-256
`91154a9f0ff629d37ffd2eb8fa896cc4ed91cd311a2d6da70c7fa47564fecb50`
before updates. The 40 CPU steps used batch size 8, context length 64,
learning rate 0.003, betas (0.9, 0.999), epsilon 1e-8, decoupled weight decay 0.01,
global clipping at 1.0 and tail scale 1.0 for both projected methods.
Learning-rate and model settings match Task 008. The differences include fresh
moments, the newly seeded window order, 40 continuation steps, validation every
10 steps plus step 0, and an explicit scalar CPU AdamW path (`foreach=False`).
Validation covers all 1,860 windows in the prepared official validation split
and weights the mean by all 119,040 target tokens per evaluation.
[Versioned config](../configs/wikitext2_fixed_subspace_v1.json) ·
Continuation schedule (local-only, `../results/task012_fixed_subspace/run/continuation_schedule.json`)

## Loss and update measurements

Losses are in nats per target token. Training values are means of successive
ten-minibatch blocks before their respective updates.

| Arm | Validation 0 | 10 | 20 | 30 | 40 | Change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Reproducibility | 2.963364 | 2.928181 | 2.879144 | 2.841288 | 2.801799 | −0.161566 |
| Pooled energy | 2.963364 | 2.928505 | 2.884530 | 2.849818 | 2.811579 | −0.151786 |
| Restarted full AdamW | 2.963364 | 2.910047 | 2.858250 | 2.785000 | 2.756677 | −0.206687 |

| Arm | Train 1–10 | 11–20 | 21–30 | 31–40 | Pre-clip grad L2 range | Parameter update L2 range |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Reproducibility | 2.941413 | 2.896563 | 2.863748 | 2.810885 | 0.470–0.853 | 0.140–0.479 |
| Pooled energy | 2.943424 | 2.899851 | 2.871936 | 2.820824 | 0.470–0.818 | 0.139–0.479 |
| Restarted full AdamW | 2.949512 | 2.882985 | 2.843563 | 2.759406 | 0.465–1.388 | 0.193–0.887 |

The global clip activated once for the full reference and zero times for each
projected arm. Update norms include decay. The full reference's final validation
loss was 0.045122 below the reproducibility arm and 0.054902 below pooled energy.
Training metrics (local-only, `../results/task012_fixed_subspace/run/training.csv`) ·
Validation metrics (local-only, `../results/task012_fixed_subspace/run/validation.csv`) ·
Loss plot (local-only, `../results/task012_fixed_subspace/run/plots/loss_trajectories.png`)

## Actual optimizer storage and runtime

The memory check reads initialized tensor shapes, dtypes and owned storage sizes
after step 1 and step 40. The counters are rank-zero tensors. The selected
projected counters are int64 and the ordinary AdamW counters are FP32.

| Arm | Selected moments | Selected counters | Fixed bases | Common AdamW including counters | Total optimizer state | Model parameters |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Reproducibility | 28,672 B | 96 B | 14,336 B | 176,736 B | **219,840 B** | 350,464 B |
| Pooled energy | 28,672 B | 96 B | 14,336 B | 176,736 B | **219,840 B** | 350,464 B |
| Restarted full AdamW | 524,288 B | 48 B | 0 B | 176,736 B | **701,072 B** | 350,464 B |

The common group uses 176,640 bytes for moments and 96 bytes for counters. Each
projected arm saves 481,232 bytes, or **68.6423%** of full AdamW optimizer
storage. At step 0 each projected arm owns 43,104 bytes for its eager bases,
moments and counters. Both projected arms' common AdamW state and the full
reference's state allocate lazily on the first update. Each selected matrix's
states have shapes $m\times r$ and two $r\times n$ moments. Storage totals cover
the optimizer tensors and exclude Python object overhead, transient full-size
gradients and products, temporary diagnostic parameter clones, and model weights.
State memory CSV (local-only, `../results/task012_fixed_subspace/run/state_memory.csv`) ·
Memory plot (local-only, `../results/task012_fixed_subspace/run/plots/optimizer_memory.png`)

| Arm | Mean optimizer step | Mean full training step |
| --- | ---: | ---: |
| Reproducibility | 1.750 ms | 7.439 ms |
| Pooled energy | 1.146 ms | 4.858 ms |
| Restarted full AdamW | 0.963 ms | 5.548 ms |

The full run took 8.621 s wall time and 8.620 s process CPU time. Peak process
RSS across the run was 297,664,512 bytes (283.875 MiB). The shared calibration
cost was 286.2 ms, including 175.5 ms for two gradient extractions, 110.1 ms for
the joint Task 007 selection routine, and 0.6 ms for the per-matrix audit. That
routine also computes the unused average-gradient baseline. The measurement
combines the two selectors. Step timings include batch construction, forward,
backward, clipping and optimizer work. Norm instrumentation and validation are
timed outside those measurements. The projected optimizer timer includes its
gradient checks. The arms ran sequentially, and startup, warm-cache, and system
load effects can influence these descriptive timings. RSS is a process-wide
high-water mark that includes plotting and transient allocations.
Full runtime record (local-only, `../results/task012_fixed_subspace/run/runtime.json`)

## Checkpoints and interpretation

The Task 012 CPU snapshot schema `reprocore.fixed_subspace_pilot.v1` stores
model weights, parameter-group identity, optimizer settings, fixed bases, moments,
per-parameter steps, the completed continuation index, and CPU RNG state. It
uses an atomic write and a restricted weights-only load with a required SHA-256
and matching frozen identity. The programmatic resume path restores into a
fresh arm with the same named parameters and frozen bases, then indexes the same
schedule from the saved step. The bases can be recovered from the saved
`optimizer.selected` tensors after verifying the checkpoint hash. The CLI writes
final snapshots and step-1 profile snapshots. Interruption/resume is exercised
through the Python runner and has a separate format from historical training
checkpoints.

The corrected two-step real-data profile restored all three step-1 snapshots and
reproduced their step-2 weights, optimizer tensors and non-timing metrics exactly.
It took 26.523 s wall time including font-cache creation, with peak RSS of
279,216,128 bytes. The projected full runtime estimate was 30.763 s and both
profile limits passed. A separate check matched the full run's first two
training steps against the profile, verified all final checkpoint hashes and
counters, and verified the frozen basis hashes against the saved optimizer
tensors. All three final snapshots also restored their exact saved model
hashes and optimizer storage in fresh arms using the serialized bases. Tiny
synthetic tests exercise independent interruption and resume.
The first profile stopped before a completed arm result because its replay
comparison included a timing field. The corrected comparison excludes elapsed
times, with the frozen protocol and inputs carried forward.
Profile runtime (local-only, `../results/task012_fixed_subspace/profile/runtime.json`) ·
Preserved failed profile (local-only, `../results/task012_fixed_subspace/profile_failed_timing_comparison/failure.json`)

Earlier tasks measured held-out gradient-energy capture. This pilot measures
training with fixed subspaces, persistent optimizer tensor storage and calibration
overhead. Its lower validation loss for the reproducibility-selected arm applies
to this one warm start and schedule. Freezing the bases, starting moments at zero,
using one rank and one calibration pair, and training a small byte-level model on
a bounded corpus limit generalization. The basis coordinates can also affect the
Adam update within a fixed span. The full reference has a different state budget
and update mechanism. The prototype is suitable for a controlled multi-seed
feasibility experiment with prespecified calibration and schedule handling. This
pilot establishes implementation feasibility.

## Executions

```sh
source .venv/bin/activate
PYTHONPATH="$PWD" python scripts/run_fixed_subspace_pilot.py profile
PYTHONPATH="$PWD" python scripts/run_fixed_subspace_pilot.py run
PYTHONPATH="$PWD" python -m pytest -q
python -m ruff check .
python -m ruff format --check .
git diff --check
git status --short
```

The profile command was attempted once before the timing comparison fix, then
completed once before the one-pass 40-step run. Outputs are kept under ignored
`results/task012_fixed_subspace/`. Each phase uses a fresh directory and the
full run requires a successful profile with the same frozen source, inputs and
basis hashes.

The full sandboxed pytest command reported **292 passed and 1 skipped** in
114.70 s. The existing worker-based checkpoint test skipped when the sandbox
restricted PyTorch's shared-memory helper. Its isolated rerun outside the
sandbox **passed** in 10.03 s. Together the executions cover all 262 existing
tests and 31 new tests. Ruff lint, Ruff format (74 files), and Git whitespace
checks passed.
Execution log (local-only, `../results/task012_fixed_subspace/execution_log.json`)
