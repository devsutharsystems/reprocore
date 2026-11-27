# Task 019 · Measured tradeoffs and v1 release readiness

The recorded projected adaptive optimizer used **209,088 bytes** of
persistent state including fixed bases, **70.18% less** than restarted
full AdamW. The model-plus-optimizer tensor reduction was **46.79%**.
Reproducibility selection improved mean step-80 loss against state-matched
pooled and repeated-random controls, but AdamW finished **0.063951
nats/token lower** and won every matched block. Mean update compute was
slower for reproducibility than for the pooled, average-random and AdamW
references. The fixed-state results support a scoped research-engineering
release after packaging, rights and reproducibility documentation are
closed out. They support keeping the optimizer fixed.

## Starting state and source integrity

The working tree started clean on `main` at
`04aefa6bc92aa15267819dd7b3977fbdd53d2832` with the Task 018 changes
committed. The machine reported Apple M2 and 8 GB memory. The local runtime
was Python 3.12.16, PyTorch 2.15.0 and arm64. Baseline Ruff lint and format
checks passed. Pytest collected 365 tests. In the sandbox, 364 passed and
one checkpoint loader-worker case skipped because `torch_shm_manager`
could not use shared memory. The archived Task 018 full-suite logs record
the same skip. [Versioned configuration](../configs/wikitext2_strong_baselines_v1.json) ·
[Checkpoint worker test](../tests/test_checkpoint.py)

| Source | Verification and scope |
| --- | --- |
| Task 018 protocol and sidecars | Protocol SHA-256 `c2e7a0bd840e0c9995759f21096a2b3c2f1c9e42c424f8a846f9d38fa1bbdd24`. All nine frozen artifacts and the versioned config matched. |
| Freeze revision and source files | Freeze started at `6721a636a6c907159f0d607440477dc84d13e534`, an ancestor of Task 019's starting HEAD. Task 018 code was being added at that freeze, so the file fingerprints identify the actual measured implementation. Runtime records report no source changes during execution. The current Task 018 plotting module differs from the frozen copy and matches the separately recorded figure-review hash. All other fingerprinted sources match the freeze. |
| Task 008 and 016 historical inputs | Verified locks, recipe, three Task 016 step-80 checkpoint files and model tensors, training metadata and metrics, checkpoint counters and data cursor. Initialization/shuffle pairs were 186/187, 188/189 and 190/191. Earlier studies provide historical context. |
| Dataset, tokenizer, and sampling | Reconstructed the pinned train and validation partitions from verified Parquet bytes and verified the local UTF-8 byte tokenizer fingerprint. Regenerated only the input-window schedule and calibration plan records from frozen sampling rules. Plans A/B (222/223) selected two batches of eight training windows each. Schedule 234 contains 80 batches of eight unique windows, excluding the 32 exact calibration windows. Nearby or overlapping text can still be correlated. The official test shard stayed unopened. |
| Frozen bases | Verified 12 bundles, six learned cells and six random seeds-by-draw bundles. R1/R2 identifiers are 250/251. Checked the saved FP32 basis identities, eligible shapes, content hashes and orthogonality without regenerating random bases or calibration gradients. Recorded worst absolute Gram errors were `1.13e-6` for learned and `4.17e-7` for random bases. |
| Raw results and unique execution manifest | Raw JSON SHA-256 `540d5d88a19af1d46c33f0ad12df6c7f8e7383801afdf96d0fe4783f65fbe393` matches the archived figure-review record. The sealed design, 48 attempts and individual result JSONs agree. The 3,840 training rows and 240 validation rows match their CSV exports. Each warm start had identical initial loss across arms, and each validation row covers 119,040 target tokens. Failure audit recorded no failed runs or phase issues. |
| Checkpoint state and replay | Verified the hashes, run identities, counters, optimizer tensor accounting and stored bases in 48 step-80 and six replay-boundary step-40 snapshots. The six saved replay records report exact restoration and equality of endpoint tensors, RNG, and numerical trajectories. Task 019 audited those records and snapshots without executing replays. |
| Timing and historical exports | Re-summed timing fields from training and validation rows, and read the frozen basis timings, profile, runtime and full execution records. The prior figure review also cross-checked the hashes of six original and reviewed Task 018 figures. |

The audit records original relative paths and SHA-256 values in ignored
`results/task019_tradeoff/source_inventory.json`. The public provenance
includes a curated source index and checksums of derived exports. Some
hashes match frozen or saved expected values. Other records were
cross-checked by content or inventoried with their observed hashes.
Local agreement establishes consistency with the archived evidence.
Independent freeze chronology and remote archive authenticity were
unavailable. [Public provenance](evidence/evidence_provenance.json) ·
[Archive audit tool](../scripts/audit_memory_accuracy_tradeoff.py)

## Matched losses

Task 018 restarted optimizer state from the same weights within each seed.
It used a small 87,616-parameter FP32 two-layer decoder Transformer, rank 4
on 12 attention and MLP matrices, CPU, learning rate 0.003 for adaptive
and common AdamW updates, and fixed tail scale 1.0. The inputs were
article-local next-byte prediction windows from capped WikiText-2.
Calibration depends on the warm model and plan. Each seed has eight
plan-specific runs (two learned selectors × two modes × two plans) and
eight shared runs (two random bases × two modes, three first-order rates
and full AdamW). Thus six comparison blocks reference 72 arm instances
from **48 distinct executions**, including 18 adaptive, 18 tail-only, nine
first-order and three AdamW. Only the three model seeds contribute to
between-initialization variation. [Study design](task018_strong_baselines.md) ·
[Unique runs](evidence/task018_unique_runs.csv)

Validation loss is reported cross-entropy summed over target tokens and
divided by the number of target tokens. At each endpoint, subtract the
matched comparator loss from reproducibility loss. Average R1 and R2
losses within seed before taking the random-average difference. Average
plans A and B equally within each model seed, then average the three seed
means. Sample SD uses `n - 1 = 2`. Block signs and extrema describe the
six paired plan comparisons, with no ties or missing blocks here. Loss
parity and timing significance were outside the design. A complete mean
requires all of its underlying pairs. [Matched loss rows](evidence/task018_matched_deltas.csv) ·
[Plan, seed and cohort summaries](evidence/task018_loss_summary.csv)

| Comparator | Step 80 mean Δ | Seed SD | Blocks Δ < 0 / Δ > 0 | Best to worst Δ | Step 40 mean Δ | Seed SD | Blocks Δ < 0 / Δ > 0 | Best to worst Δ |
| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | --- |
| Pooled energy | −0.003224 | 0.002208 | 4 / 2 | −0.011527 to +0.000208 | −0.000866 | 0.000345 | 6 / 0 | −0.001717 to −0.000213 |
| Random R1 | −0.004717 | 0.006116 | 5 / 1 | −0.014641 to +0.001833 | −0.000242 | 0.001106 | 4 / 2 | −0.001504 to +0.001416 |
| Random R2 | −0.006695 | 0.007129 | 5 / 1 | −0.017756 to +0.000090 | −0.000463 | 0.000317 | 5 / 1 | −0.000992 to +0.000359 |
| Repeated random mean | −0.005706 | 0.006622 | 5 / 1 | −0.016198 to +0.000961 | −0.000352 | 0.000712 | 5 / 1 | −0.001248 to +0.000888 |
| Reproducibility tail-only | −0.016631 | 0.012288 | 6 / 0 | −0.033595 to −0.007650 | −0.003374 | 0.005454 | 4 / 2 | −0.008662 to +0.002904 |
| First-order 0.003 | −0.016375 | 0.012125 | 6 / 0 | −0.033145 to −0.007455 | −0.003258 | 0.005332 | 4 / 2 | −0.008496 to +0.002838 |
| First-order 0.010 | −0.015863 | 0.011443 | 6 / 0 | −0.031905 to −0.006814 | −0.002815 | 0.004884 | 4 / 2 | −0.007745 to +0.002725 |
| First-order 0.030 | −0.013584 | 0.011046 | 6 / 0 | −0.029012 to −0.005213 | −0.001948 | 0.004028 | 4 / 2 | −0.006120 to +0.002653 |
| Restarted full AdamW | +0.063951 | 0.015340 | 0 / 6 | +0.046834 to +0.079564 | +0.023985 | 0.017146 | 0 / 6 | +0.011206 to +0.043716 |

All differences are in nats/token. Step 80 was the primary endpoint,
and step 40 was the prespecified secondary endpoint. Seed 190 contributed
the largest step-80 gains over the random average and the largest loss
gap behind AdamW. The pooled mean was −0.000794 for plan A and −0.005653
for B at step 80. The smaller secondary effects and the seed-188
reversals against tail-only and first-order controls matter when
interpreting fixed-horizon benefits. At step 80, five of six prespecified
advancement gates passed. The compute gate failed. [Decision context](task018_strong_baselines.md#results-and-decision) ·
[Loss summary CSV](evidence/task018_loss_summary.csv)

| Step | Comparator | Seed 186 | Seed 188 | Seed 190 |
| ---: | --- | ---: | ---: | ---: |
| 80 | Pooled energy | −0.001353 | −0.002659 | −0.005660 |
| 80 | Repeated random mean | −0.001217 | −0.002590 | −0.013311 |
| 80 | Reproducibility tail-only | −0.007991 | −0.011203 | −0.030698 |
| 80 | First-order 0.030 | −0.005297 | −0.009332 | −0.026124 |
| 80 | Restarted full AdamW | +0.046917 | +0.068258 | +0.076676 |
| 40 | Pooled energy | −0.000653 | −0.000681 | −0.001264 |
| 40 | Repeated random mean | −0.000447 | +0.000402 | −0.001012 |
| 40 | Reproducibility tail-only | −0.004115 | +0.002414 | −0.008419 |
| 40 | First-order 0.030 | −0.002126 | +0.002167 | −0.005884 |
| 40 | Restarted full AdamW | +0.011248 | +0.017226 | +0.043480 |

The full seed and plan means and raw paired loss rows are in the CSVs.
The ablation removes the adaptive projected directions entirely. The
contrast measures both coverage of those directions and adaptive
transformation, so it cannot isolate moment quality. [Both endpoint differences](figures/task019_paired_endpoints.png) ·
[Matched step-80 losses](figures/task019_matched_step80.png)

## Memory and measured Pareto assessment

Persistent state is the sum of backing tensor storage owned by the
optimizer after update 80. The checkpoint schema and state accounting
separate first and second moments, bases, and counters. Common AdamW
keeps 88,320 bytes in each moment plus 96 bytes in counters. Model
parameter storage counts the tied embedding/output storage once.
Runtime Python objects, allocator overhead, gradients, activations and
temporary projection workspace are outside that accounting.

| Mode | Selected first moment | Selected second moment | Selected counters | Bases | Common AdamW | Optimizer total | Model parameters | Combined |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Full AdamW | 262,144 | 262,144 | 48 | 0 | 176,736 | 701,072 | 350,464 | 1,051,536 |
| Projected adaptive | 14,336 | 3,584 | 96 | 14,336 | 176,736 | 209,088 | 350,464 | 559,552 |
| Residual tail-only | 0 | 0 | 0 | 14,336 | 176,736 | 191,072 | 350,464 | 541,536 |
| Hybrid first-order | 0 | 0 | 0 | 0 | 176,736 | 176,736 | 350,464 | 527,200 |

All quantities are bytes. No other persistent optimizer tensor category
was recorded. The adaptive arm saves 491,984 bytes versus AdamW on both
the state and combined measures. Relative savings divide that difference
by the corresponding AdamW total. Process RSS peaked at 364,822,528
bytes (347.92 MiB) as a cumulative high-water mark. Isolated per-method
RSS, temporary gradient storage, activations and workspace measurements
are unavailable. [Memory data](evidence/optimizer_memory_comparison.csv) ·
[Memory figure](figures/task019_optimizer_state.png) ·
[Process-level resource data](evidence/task018_compute_context.json)

Dominance here means loss and bytes no worse on both axes and strictly
better on at least one. Compare absolute losses only within matched
blocks. For the descriptive aggregate, each method gets the same
equal-plan and equal-seed weights. The repeated controls are averaged
within seed and mode, with a separate per-draw Pareto view in the local
export. This preserves the observed lower budgets for the tail and
first-order controls. [Pareto CSV](evidence/task018_pareto_step80.csv) ·
[Aggregate frontier](figures/task019_memory_loss_frontier.png)

| Scope | Nondominated adaptive selector | Lower- and higher-state frontier points |
| --- | --- | --- |
| 186 A, 186 B, 188 B, 190 B | Reproducibility | First-order 0.030 and full AdamW |
| 188 A | Random mean (R1 with draws separate) | First-order 0.030 and full AdamW |
| 190 A | Pooled energy | First-order 0.030 and full AdamW |
| Equal-seed descriptive aggregate | Reproducibility | First-order 0.030 and full AdamW |

The three aggregate frontier losses are 2.818706, 2.805122 and 2.741171
nats/token at 176,736, 209,088 and 701,072 bytes, respectively. Reproducibility
dominates pooled and the repeated-random mean in the aggregate. Both have
individual blocks that beat reproducibility at equal state. The 0.030
hybrid dominates every tail-only comparator in these six matched blocks
and on the aggregate, also when random draws are kept separate. It saves
32,352 additional bytes versus the reproducibility adaptive arm at the
cost of 0.013584 nats/token at step 80. Tail-only saves 18,016 bytes
versus adaptive and remains useful as a matched ablation. No method
dominates all the others within this measured design. General dominance
and a three-axis compute frontier remain unestablished.

## Compute, calibration and amortization

The recorded calibration jobs totaled 0.082233 s for gradient
extraction (A 0.063774 s, B 0.018459 s), 0.155962 s for joint SVD and
basis selection, and 0.002456 s for the selection audit. Those six
shared learned jobs totaled 0.240650 s. The joint selection call also
computed the average-gradient diagnostic internally. The recorded time
cannot isolate incremental work for either learned selector. Adaptive
and tail-only variants reuse the corresponding basis. The six distinct
random bundles totaled 0.012507 s, or 0.002085 s per draw and seed.
[Calibration timing data](evidence/task018_compute.csv) ·
[Calibration code](../reprocore/optim/pilot.py)

| Mode | Unique runs | Optimizer ms/update | Forward/backward seconds (sum) | Evaluation seconds (sum) | Wall seconds summed, replay excluded |
| --- | ---: | ---: | ---: | ---: | ---: |
| Full AdamW | 3 | 0.835 | 0.829 | 4.657 | 5.928 |
| Projected adaptive | 18 | 1.165 | 4.912 | 28.789 | 37.547 |
| Tail-only | 18 | 0.959 | 5.226 | 25.990 | 34.360 |
| Hybrid first-order | 9 | 0.737 | 2.423 | 13.792 | 17.430 |

Optimizer time includes the actual call and its internal checks.
Update compute is the sum of forward/backward, clipping and optimizer
call times. Summing this field over unique runs for each method and
dividing by its original update count yields 4.831 ms for
reproducibility, 4.729 for pooled, 4.443 for R1, 5.072 for R2, 4.758 for
the equally weighted random average and 4.490 for AdamW. Reproducibility's
optimizer call alone averaged 1.185 ms. The mode totals describe
different run counts, with validation, diagnostics and I/O contributing
to wall time. Validation totals include step 0 and four subsequent
evaluations. The sequential run order, CPU warm-up and shared host
conditions can affect differences of this size. No randomized timing
replicates or matched-time quality search were recorded.
[Per-method timing](evidence/task018_compute.csv) ·
[Timing figure](figures/task019_compute.png)

The full Task 018 process took 120.954 wall seconds, including exports,
versus 103.557 seconds through measurement and a 292.654-second
synthetic preflight projection with a safety allowance. CPU time was
137.399 seconds. RSS refers to the whole process through measurement or
completion. This accounting supports a single recorded equal-step
schedule. Equal update counts alone do not establish equal computation.
[Execution and preflight context](evidence/task018_compute_context.json)

For an extrapolated compute-only break-even, define per-update saving
`s = time_comparator − time_repro` and incremental setup `C`. Net
seconds saved at update count `T` is `T × s − C`. When `C > 0`
and `s > 0` the break-even is `ceil(C / s)`. Against random, charge
reproducibility the full joint learned job per cell (0.040108 s) and
subtract the mean random job cost (0.002085 s). The pooled case assigns
zero incremental setup because its measured calibration was already
shared. AdamW has no basis setup.

| Comparator | Incremental setup (s) | Comparator minus repro (ms/update) | Net saved at 80 (s) | Break-even |
| --- | ---: | ---: | ---: | --- |
| Repeated random mean | 0.038024 | −0.073836 | −0.043931 | No finite break-even |
| Pooled energy | 0.000000 | −0.102191 | −0.008175 | No finite break-even at any positive horizon |
| Full AdamW | 0.040108 | −0.341629 | −0.067439 | No finite break-even |

These projections assume the observed average update times stay constant.
They exclude evaluation, diagnostics, checkpointing and differences in the
loss achieved. No end-to-end compute advantage was demonstrated.
[Amortization data](evidence/task018_compute_context.json)

## Public artifacts and missing evidence

The derived public evidence contains the five validation endpoints for
every unique run, all 108 matched deltas, seed and plan means, components
of persistent state, timing and Pareto data. Because it omits raw training
rows, tensors and inputs, it is a summary of the local archive. The five
compact PNG figures are generated from those CSVs and record the exact
input and output hashes. PNG rendering was visually checked for legibility
and for the disclosed zoomed loss axes. [Public evidence index](evidence/README.md) ·
[Figure checksums and source mappings](figures/task019_figure_sources.json)

The archive lacks the full calibration gradient tensors, token-level
validation logits, and independently saved final replay payloads. It
contains their available identity, loss or replay records instead.
Recorded validation losses can be audited through the matching raw run
records without rerunning inference. Missing measurements include
selector-only calibration time, isolated peak RSS, gradients, activations,
temporary workspace, controlled throughput, and time to matched quality.
The evidence covers three previously studied initializations, one
architecture, one dataset and one short schedule. Tasks 015–016 show
sensitivity to cohort and schedule, and Task 015's FP32 parameter checks
failed despite very small loss differences under rotation.
[Earlier assessment](task017_research_assessment.md) ·
[Task 015 invariance results](task015_column_isotropic_optimizer.md)

## Release-readiness checklist

| Item | Status | Evidence and minimal release action |
| --- | --- | --- |
| Install and package creation | PASS | The existing `0.1.0` metadata built a local 233 kB wheel with installed setuptools. Installed that wheel to a separate target and ran the synthetic projected optimizer smoke using that target. The wheel contained the Python package and metadata, without private artifacts. Preserve the CPU procedure and verify the final versioned distribution. |
| Fresh isolated installation | NOT VERIFIED | The wheel check used the existing Python/PyTorch dependencies and disabled dependency resolution. Run one clean-environment install and smoke against the chosen release artifact. |
| Python and PyTorch compatibility | NOT VERIFIED | Metadata declares Python 3.11–3.12 and PyTorch 2.4–2.x. This audit exercised Python 3.12.16 and PyTorch 2.15.0. Verify and document a narrow supported matrix, or narrow the declared bounds to the environment actually supported. |
| CPU instructions and smoke | PASS | README commands, the existing tiny inline-document AdamW config and the new no-download deterministic projected update provide CPU entry points. The latter checks the projected, residual and common paths and the 52-byte state total. |
| MPS capability | NOT VERIFIED | The generic trainer exposes device routing and has a historical MPS smoke log. The fixed-subspace classes require FP32 CPU. Accelerator training and exact resume are outside the verified claim. Keep these scopes explicit. |
| Dataset acquisition and scope | PASS | The WikiText loader requires externally obtained pinned shards and checks their hashes. The historical README has a manual download command, including the test shard for historical workflows. Task 018 needs only the cached train and validation shards plus the historical corpus manifest. Keep these paths explicit in the Level 3 recipe. |
| Configuration documentation | NEEDS WORK | Versioned full Task 018 JSON and earlier YAML exist. Provide one release-facing map of backend, configs, expected outputs and prerequisite archives. |
| Checkpoint compatibility | PASS | Existing AdamW and fixed-subspace snapshot tests, saved Task 018 replays and hash-bound inputs cover the documented CPU scopes. Document version tags and exact-restore assumptions in the release-facing API section. |
| CLI and optimizer API | NEEDS WORK | Source commands are functional and the projected classes expose step, zero-grad, memory, and state-dict methods. No installed console scripts are declared. State that the release exposes a Python research API and source-checkout CLIs, and add a short usage example for fixed bases, dense CPU FP32 and matched state restore. |
| Project license and public reuse | NEEDS WORK | No project license file or license field was tracked. Obtain an explicit owner decision on source, documentation and public evidence licensing before public packaging. No project license was selected in this audit. |
| Dependency and dataset notices | NEEDS WORK | Installed notices identify PyTorch's BSD-style root notice and bundled notices, NumPy's BSD-style root notice and bundled notices, PyYAML MIT, PyArrow Apache 2.0 with NOTICE, Matplotlib's own license, and MIT notices for pytest and Ruff. The pinned WikiText card lists CC BY-SA 3.0 and GFDL. Record attribution and rights scope for the exact release contents. |
| Weight and dataset distribution | NOT APPLICABLE | The proposed package and public evidence exclude datasets and weights. Any later distribution of trained weights, text, or shards requires a separate rights review. |
| Research artifact access | NEEDS WORK | Derived tables and figures are readable from a fresh clone. The ignored raw archives and pinned prerequisite records are local. Describe how an authorized researcher can obtain them, or state that the release supports Levels 1 and 2 plus public derived evidence. |
| Ignore rules and package contents | PASS | Data, results, checkpoints, canonical dotenv and model snapshot patterns are ignored. No such artifacts were staged or found in the tested wheel. Review common local environment variants and remove the duplicate egg-info rule in release cleanup. |
| Credentials and absolute paths | PASS | Targeted patterns found no common credential signatures or personal absolute paths in the tracked source and proposed public evidence. Local ignored runtime records contain machine paths. Apply a final release-content scan before publication. |
| Public links and instructions | NEEDS WORK | New public links point to checked-in relative content. Some older study links point into ignored archives and are unavailable from a fresh clone. Mark them explicitly as local-only and add the public evidence link where relevant. |
| Tracked file size | PASS | The largest starting tracked file was about 53 kB. Task 019 adds only compact figures and small derived data. Maintain this boundary when selecting the distribution. |
| Scientific claims | PASS | The new README and summary tie claims to persistent tensor bytes, matched CPU loss, observed timing and the actual fixed-state implementation. Keep proposed dynamic allocation and strict FP32 invariance outside feature and performance claims. |

Dataset licensing comes from the pinned publisher's card. Version ranges in
the checklist come from the repository metadata. The archived MPS log
establishes historical execution of the generic trainer only.
[Pinned WikiText dataset card](https://huggingface.co/datasets/Salesforce/wikitext/blob/b08601e04326c79dfdd32d625aee71d232d685c3/README.md) ·
[Packaging metadata](../pyproject.toml) ·
[Fixed-subspace API source](../reprocore/optim/fixed_subspace.py)

## Reproduction levels

| Level | Support | Inputs and checks |
| --- | --- | --- |
| 1 · Unit-level verification | PASS on the audited CPU runtime | Install development dependencies and run the pytest suite. The tests use small synthetic inputs. The historical shared-memory worker case may skip in restricted sandboxes. |
| 2 · Engineering smoke test | PASS locally and against the installed wheel | Run `scripts/smoke_fixed_subspace.py` from a source checkout. It applies a single fixed-subspace update to explicit synthetic gradients, checks the changed parameters and validates its state bytes. This exercises the API without a corpus download, model training or written checkpoint. |
| 3 · Research-result reproduction | Conditional on the historical archives | Task 019's audit verifies and recomputes measured results with local artifacts. A new numerical reproduction of Task 018 would require the pinned Task 007 corpus manifest, Task 008 recipe inputs, Task 016 archive with model checkpoints, Task 018 configuration and frozen schedules, pinned CPU runtime, and train/validation shards. The Task 018 CLI and its documentation specify source paths and resume/restore assumptions. A fresh clone lacks historical inputs. Task 019 did not repeat the runs. |

```sh
PYTHONPATH="$PWD" .venv/bin/python -m pytest -q
PYTHONPATH="$PWD" .venv/bin/python scripts/smoke_fixed_subspace.py
PYTHONPATH="$PWD" .venv/bin/python scripts/audit_memory_accuracy_tradeoff.py --check-public
```

The first two commands are fresh-clone verification paths after install.
The third checks the historical inputs, archived measurements and
recomputed exports. Source-checkout CLI checks use `PYTHONPATH="$PWD"`.
In the audit environment, direct script invocation omitted the repository
root from Python's import path and failed to import `reprocore`. With the
checkout on the path, both the training and Task 018 CLIs displayed help.
The wheel exposes importable modules and has no installed console entry
points. [Task 018 local reproduction instructions](task018_strong_baselines.md#reproduce-the-local-study) ·
[Public evidence instructions](evidence/README.md)

An exact historical runner invocation also needs the original source layout.
Its freeze preflight requires HEAD `6721a63` with the applicable Task 018
implementation files present at their frozen fingerprints. Those files
were committed later in `04aefa6`, and the archived freeze copy restores the
plot module fingerprint. The published historical command cannot freeze
directly at `04aefa6` under the original configuration. The read-only
Task 019 verifier works at the current revision with the local archives.
Level 3 remains conditional on supplying the frozen source layout and the
local paths below. [Freeze preflight](../reprocore/optim/strong_baselines_inputs.py) ·
[Task 018 CLI paths](../scripts/run_strong_baselines.py)

| Historical input | Default local path |
| --- | --- |
| Pinned continuation design | `configs/wikitext2_strong_baselines_v1.json` |
| Task 007 full-corpus manifest | `results/task007_predictive/dataset_manifest.json` |
| Task 008 recipe and metadata | `results/task008_multiseed/` |
| Task 016 input lock, plans and warm starts | `results/task016_independent_seed_study/` |
| Pinned WikiText-2 train and validation shards | `data/wikitext-2-raw-v1/` |
| Task 018 frozen protocol, basis bundles, schedules, and measured results for audit | `results/task018_strong_baselines/` |

## Task 019 verification

The final suite reported **375 passed and one sandbox skip**. The skipped
checkpoint worker test passed in a targeted run outside the sandbox,
covering all 376 collected cases across both runs. Ruff lint and format
checks and Git's whitespace check passed. The read-only audit reproduced
every public CSV and JSON byte for byte from the archived records. The
five PNGs and their manifest regenerated byte for byte from the
hash-checked CSVs in the audited rendering environment. The revised
public Markdown links and anchors resolve. A before-and-after SHA-256
inventory verified the contents of all 1,409 files in the historical
results directories. Git HEAD remained at `04aefa6` and the index was
empty of changes.

## Decision and Task 020 scope

A research-engineering v1 is achievable without new optimizer experiments.
Release readiness is conditional on the owner resolving project release
rights, a final compatibility and packaging check, and a clear
archive-access statement. The verified results justify featuring the
fixed-state implementation, its exact tensor storage reduction and the
matched CPU validation tradeoff. Selector improvements remain
exploratory. The observed gap to AdamW, compute results, and failed FP32
parameter gate belong alongside the favorable findings.

Task 020 should be a release-candidate pass. Record the approved project
license and dataset attribution, verify a clean CPU install and the
supported Python/PyTorch matrix, smoke the source and final wheel, and
finish one release-facing API and reproduction page with archive access,
pinned inputs and explicit local-only links. Regenerate and check the
evidence and figures, check final package contents and run the existing
tests. Broader baselines, stress tests across scales, method-isolated
profiling, and research into adaptive ranks, refresh and state transport
belong to a later scientific phase.
