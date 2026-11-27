# ReproCore

ReproCore studies recurrent gradient directions and implements two CPU
fixed-subspace optimizer prototypes. The basis and selected rank stay fixed
during training. Dynamic optimizer-state allocation, basis refresh and state
transport remain research proposals.

In a short CPU WikiText-2 continuation study,
projected adaptive updates used **70.18% fewer persistent optimizer tensor
bytes** than full AdamW. Reproducibility selection had lower mean validation
loss than state-matched pooled and random alternatives. Restarted full AdamW
finished **0.063951 nats/token lower** than reproducibility on average and had
lower recorded update compute. The measurements apply to one small model
architecture and three warm-start initializations.
[Research summary](docs/research_summary.md) ·
[Public evidence](docs/evidence/README.md) ·
[Task 019 tradeoff report](docs/task019_tradeoff_and_release_readiness.md)

## Install and verify on CPU

From the checkout root, use a new Python 3.12 virtual environment. Installation
uses your configured package source for any missing dependencies. The smoke
uses one deterministic synthetic update and needs only the installed package
and its runtime dependencies.

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install .
.venv/bin/python -I -m reprocore.smoke_fixed_subspace
```

Expected smoke output is `{"device": "cpu", "optimizer_state_bytes": 52, "updates": 1, "status": "ok"}`.
The verified combination is Python 3.12.16 and PyTorch 2.15.0 on macOS arm64
(Apple M2). The fixed-subspace optimizers use dense FP32 CPU tensors.

- [Installation, dependencies and tested compatibility](docs/installation.md)
- [Fixed-subspace optimizer API and CPU example](docs/optimizer_api.md)
- [Unit verification, synthetic smoke and historical reproduction](docs/reproducibility.md)
- [Task 020 release checklist and owner decisions](docs/task020_release_audit.md)
- [Dataset and dependency attribution](docs/attribution.md)

## Development and historical commands

The sections below record repository workflows and the original commands
for Tasks 001–011. Paths under `data/` and `results/` are **local-only**
inputs or outputs. Later reports keep their original artifact references
with the same convention. See the reproducibility guide before attempting
research commands.

## Development data pipeline

`ByteTokenizer` encodes UTF-8 bytes as IDs 0–255 and reserves ID 256 for
end of document (EOD), for a vocabulary of 257. `encode(text, add_eod=True)`
appends that token. Pass `skip_special_tokens=True` to `decode` to omit EOD
tokens. Decoding validates IDs and uses strict UTF-8, so a window that cuts
through a multibyte character may raise `UnicodeDecodeError`. The tokenizer
works locally and is intended for debugging.

`create_dataloaders` takes an ordered sequence of text documents. It assigns
train and validation membership before tokenizing. The validation count is the
floor of the fraction of distinct texts, with a minimum of one. Identical
texts stay together, so the fraction of document occurrences may differ from
the requested ratio. Each split preserves the documents' original relative
order and builds its own stream with EOD after every document, including empty
documents.

Each example covers `context_length` adjacent next-token transitions. Windows
advance by `context_length` tokens, so the last target of one window is the
first input of the next. Windows can span document boundaries through EOD.
The dataset drops trailing transitions that cannot fill a window and raises if
either split is too short for one window.

```python
from reprocore.data import ByteTokenizer, DataConfig, create_dataloaders
from reprocore.models.transformer import Transformer, TransformerConfig

documents = ["First example.", "Second example.", "Third example."]
config = DataConfig(context_length=4, batch_size=2, validation_ratio=0.33, seed=7)
train_loader, validation_loader = create_dataloaders(documents, config)
model = Transformer(
    TransformerConfig(
        vocab_size=ByteTokenizer.vocab_size, context_length=config.context_length
    )
)
input_ids, targets = next(iter(train_loader))
logits, loss = model(input_ids, targets)
```

The loaders return CPU `torch.long` tensors shaped `[batch, context_length]`.
The dataset already shifts targets by one token. Both loaders keep a smaller
final batch when needed and default to zero worker processes.

Fresh loaders reproduce split membership and batch order for identical ordered
documents, settings, runtime versions, and iteration patterns. Training uses
its own seeded PyTorch generator, which advances between iterations.
Validation always follows dataset order. Python or PyTorch version changes may
change split membership or training shuffle order, respectively. These
guarantees cover data order only.

## AdamW smoke experiment

From the repository root, with the project installed in the virtual environment,
run the tiny byte-tokenized experiment with its inline synthetic documents.

```bash
PYTHONPATH="$PWD" .venv/bin/python scripts/train.py --config configs/adamw_tiny.yaml --output-dir results/adamw_tiny
```

The YAML sets the model, data split, batch size, AdamW hyperparameters, and
optimizer-step budget. It selects CPU for the smoke run. Set `training.device`
to `mps`, `cuda`, or `auto` to select another device. `auto` tries CUDA, MPS,
then CPU. The data seed controls the split and shuffle. The training seed
controls model initialization and stochastic operations in the training loop.
CPU repeatability is tested with matching initial parameters, seeds, and data
order at relative tolerance `1e-6` and absolute tolerance `1e-7`. Elapsed time
varies between runs. Device and runtime version changes can affect results.

`metadata.json` records the full configuration, including the documents, plus
runtime information and the selected device. `metrics.jsonl` contains one row
per optimizer update. Existing run files are protected from overwrite. Training
loss is the batch cross-entropy before the update. If clipping is enabled, the
logged gradient norm is the global L2 norm before clipping. AdamW uses one
parameter group. Validation runs after the updates at `eval_interval` and on
the final step, consumes all validation batches, and reports cross-entropy per
target token and `exp(validation_loss)`. `log_interval` controls console
progress alongside reports at the first step and at validation steps.

Elapsed time measures the training loop, including validation and prior
logging, using synchronized wall-clock readings on MPS and CUDA. Throughput
profiling and comprehensive memory accounting are future tasks.

## Checkpoint and resume

Checkpoint writing is opt-in. Add these optional keys under `training` in the
experiment YAML to save every five updates and at the final update.

```yaml
checkpoint_interval: 5
checkpoint_dir: checkpoints
save_final_checkpoint: true
```

The interval defaults to disabled and `save_final_checkpoint` defaults to
`false`. The default checkpoint directory is `checkpoints` inside the run
directory. Relative `checkpoint_dir` paths are relative to the run directory.
An absolute path can be used for a dedicated checkpoint directory elsewhere.
Files are named `step-XXXXXXXX.pt` using the completed optimizer step. Each
file is published atomically on a filesystem that supports hard links, and
existing checkpoint files are protected from overwrite.

Use `--stop-after` to pause at a global optimizer step and save immediately,
even with checkpoint writing disabled in the YAML. The pause respects the
normal validation and console logging intervals. To resume, point `--resume`
at the checkpoint and use the same run directory.

```bash
PYTHONPATH="$PWD" .venv/bin/python scripts/train.py --config configs/adamw_tiny.yaml --output-dir results/example --stop-after 7
PYTHONPATH="$PWD" .venv/bin/python scripts/train.py --config configs/adamw_tiny.yaml --output-dir results/example --resume results/example/checkpoints/step-00000007.pt
```

`training.resume_checkpoint` is the YAML equivalent of `--resume`. Relative
resume paths are resolved from the current working directory. Change the final
step with `--max-steps` or in YAML, keeping it greater than the checkpoint's
completed step. A completed run can be extended when its last validation fell
on the regular evaluation interval. To preserve numerical metric equivalence,
resuming rejects a final checkpoint that already recorded off-interval
validation. Pause before the configured final step when planning to extend.

Only load checkpoints from trusted sources. Format version 1 uses PyTorch's
restricted `weights_only=True` loader with CPU mapping. It stores model and
AdamW state dictionaries, the completed step, the full experiment configuration
and resolved device, RNG snapshots, the training loader's epoch and batch
cursor, the validation generator state, cumulative elapsed time, and hashes of
metadata and metrics. The experiment constructs the model, optimizer, and data
loaders before applying the saved state.

The training loader restores its private generator to the current epoch's
starting state and replays the consumed batches through the deterministic
dataset and collate function. It verifies the generator at the saved cursor,
including when the previous update consumed a partial last batch. Replay takes
time proportional to the consumed portion of that epoch. The experiment then
restores the global Python, NumPy, and PyTorch CPU RNGs, and the CUDA or MPS RNGs
when running on that backend and supported by PyTorch.

Exact CPU continuation requires the same code, software, hardware, runtime
settings, model, ordered dataset, batching, seeds, optimizer and clipping
settings, and validation and logging intervals. The tests compare batches,
numerical metrics, parameters, and AdamW state exactly, including with dropout.
Timing varies by session. Accelerator and cross-platform exactness are outside
this guarantee. The training process must control its global RNGs throughout
the run.

Resume appends to `metrics.jsonl` and preserves `metadata.json`. The existing
metrics must end at the checkpoint step, with one matching row for every update.
A crash between logging a step and publishing its checkpoint can leave the
history ahead. In that case resume fails and preserves the files. Use a matching
checkpoint and history from the same step. On checkpoint-enabled runs,
`elapsed_seconds` accumulates active training-loop time across sessions and
`session_elapsed_seconds` measures the current session. Both exclude downtime
and setup, including loader replay before training resumes.

## Gradient subspace sanity check

Run a small FP32 CPU analysis on the synthetic train split. The analysis
reconstructs the split from the YAML and samples the dataset directly.

```bash
PYTHONPATH="$PWD" .venv/bin/python scripts/analyze_gradients.py --config configs/adamw_tiny.yaml \
  --output results/gradient_sanity/task005.json --rank 2 --pairs 4 --batch-size 2 \
  --sampling-seed 19 --null-seed 23 --null-draws 1024
```

Repeat `--rank` to compare several candidate ranks in one run. The fresh model
uses the YAML training seed. To analyze saved weights, pass `--checkpoint`
with a trusted ReproCore training checkpoint. The analysis YAML must match the
checkpoint's model configuration, tokenizer, dataset source, ordered documents,
split seed, validation ratio, and context length. Analysis batching is
configurable independently. The JSON report records the saved training-data
settings, including the original training batch size. The analysis reads the
weights onto CPU and leaves checkpoint and training files untouched. Choose a
new report path for each run.

For every pair, a local RNG draws two ordered minibatches uniformly without
replacement from the fixed set of window indices. Subsequent pairs draw
afresh and can reuse windows. The batches within a pair have disjoint indices.
Because adjacent windows share a token at the input/target boundary and
documents can repeat text, the batches can still be statistically dependent.
The report records the indices and counts shared boundary positions across
the two batches.

Each forward uses evaluation mode and the Transformer’s mean next-token
cross-entropy on the dataset’s already shifted targets. A separate autograd
graph yields gradients for the six attention and MLP projection weights per
block at the same fixed parameters. The analysis preserves the model’s
buffers, existing `.grad` fields, and training flags. It performs no optimizer
steps or clipping.

Each gradient has shape `[out_features, in_features]`. Its left singular
vectors describe output directions of the gradient as a linear map, so the
row count sets the ambient dimension. A reduced SVD provides the spectrum
and the fraction of squared singular-value energy captured by the retained
vectors. The effective rank is the smaller of the candidate rank and the
number of singular values above `max(shape) * eps(FP32) * sigma_max`.
Zero gradients have no resolved subspace and undefined captured energy.
The report flags near-tied singular values at the truncation boundary, where
the selected subspace can be sensitive to floating-point perturbations.

The singular values of `U_A.T @ U_B` are the principal-angle cosines. The
report clamps these to `[0, 1]` and computes angles in radians. The sum of
squared cosines is the squared projection overlap. Dividing by the smaller
effective rank gives a similarity of one when the smaller subspace is
contained in the larger. Chordal distance is the Frobenius distance between
the two orthogonal projectors divided by `sqrt(2)`.

The null uses independent Gaussian matrices with reduced QR to generate
uniform random subspaces. Each null distribution matches the ambient dimension
and effective ranks and is shared across comparisons with that geometry.
The report records the mean, sample standard deviation, linear empirical
quantiles at 50%, 95%, and 99%, and theoretical mean squared overlap
`r_A * r_B / ambient_dimension`. The empirical upper-tail probability is
`(1 + count(null >= observed)) / (draws + 1)` on the squared-overlap scale.
The null calibrates overlap against random geometry. Repeated text and
structure shared across model gradients can also produce overlap. Treat
the synthetic measurements as a check of the analysis pipeline.

## WikiText-2 reproducibility pilot

Task 006 uses Salesforce WikiText-2 raw at revision
`b08601e04326c79dfdd32d625aee71d232d685c3`. Download only the three official
shards (7,747,362 bytes total). The loader validates each shard's SHA-256 and row
count. Both data and results stay in Git-ignored directories.

```bash
.venv/bin/python -m pip install -e '.[pilot]'
mkdir -p data/wikitext-2-raw-v1
curl -fLSs --output-dir data/wikitext-2-raw-v1 --remote-name-all \
  'https://huggingface.co/datasets/Salesforce/wikitext/resolve/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-2-raw-v1/{train,validation,test}-00000-of-00001.parquet'

PYTHONPATH="$PWD" .venv/bin/python scripts/run_wikitext_pilot.py \
  --config configs/wikitext2_pilot.yaml --corpus-dir data/wikitext-2-raw-v1 \
  --output-dir results/wikitext2_profile --profile
PYTHONPATH="$PWD" .venv/bin/python scripts/run_wikitext_pilot.py \
  --config configs/wikitext2_pilot.yaml --corpus-dir data/wikitext-2-raw-v1 \
  --output-dir results/wikitext2_pilot
```

Profile mode runs four AdamW updates, two checkpoint stages, and two pairs with
the same model, data, and null geometry. The full configuration specifies
80 updates with snapshots at steps 40 and 80 and 12 matched pairs. The CLI
uses two PyTorch intra-op threads and one inter-op thread by default. Use a new
output directory for each run.

Article boundaries come from blank-framed top-level headings. The loader
tracks each article by split and source title row, keeps nested headings with
their articles, and preserves official partition membership. It screens exact
full texts and retained prefixes in test, validation, train priority before
applying the per-split quota. The checked-in config takes up to 64 usable
articles per split in source order and keeps up to 2,048 UTF-8 bytes each.
Truncated articles omit the EOD marker. Each 64-transition example spans
65 token positions within one article. Those positions are disjoint from
every other example in the article. The shuffle seed affects training order.
The synthetic validation ratio is carried in checkpoint settings for
compatibility and has no role in official split assignment.

The default analysis draws four distinct validation articles per pair, one
uniform window per article and two windows per minibatch. Each pair is a fresh
seeded draw from the fixed pool. Article or window reuse across pairs is
possible, and the saved plan records both along with exact-content hashes.
`disjoint_windows` samples windows directly and allows different windows from
the same article. Analysis loads FP32 checkpoints on CPU in evaluation mode,
applies the saved indices at each step, and uses candidate ranks 2, 4, and 8 for
all attention and MLP projections. Validation supplies both the loss and the
analysis windows. The test split is used for the duplicate screen and dataset
manifest.

- `dataset_manifest.json` contains the shard hashes, preprocessing, per-split
  counts, and the fingerprint bound to each checkpoint.
- `training_manifest.json` contains optimizer settings, step and token counts,
  losses, and checkpoint paths and hashes. `training/` holds the snapshots,
  metadata, and per-step metrics.
- `analysis_config.json` contains the seeded sampling plan written before
  training. `raw_pairs.json` contains principal-angle cosines, normalized
  overlaps, captured energy, ranks, and the isotropic null results.
- `summary.json` and the three CSV tables contain descriptive distributions
  and matched checkpoint and projection-family differences. The four figures
  in `plots/` come from the recorded summary. `runtime.json` records phase
  timings and process peak RSS.

Pair quantiles describe variation among the sampled pairs. The Monte Carlo
standard error describes the simulated null mean. Shared articles, repeated
language patterns, and a shared model can correlate gradients from distinct
examples. Above-null overlap against an isotropic reference is an exploratory
measurement. A stronger test would require replication across seeds and
corpora, initialization and data-matched null controls, and a prespecified
multiple-comparison analysis.

## Held-out gradient predictive validity

Task 007 tests whether cross-minibatch alignment selects output directions that
capture more energy in an unseen gradient than the top singular directions of
the average selection gradient. It reuses the saved Task 006 corpus and
checkpoints. The checked-in configuration fixes steps 40 and 80, ranks 2 and 4,
candidate rank 8, two windows per minibatch, 12 triplets, all attention and MLP
projection matrices, and 32 random draws per observation. The runner uses CPU
with two intra-op threads and one inter-op thread by default.

```bash
PYTHONPATH="$PWD" .venv/bin/python scripts/run_predictive_pilot.py \
  --config configs/wikitext2_predictive.yaml --corpus-dir data/wikitext-2-raw-v1 \
  --checkpoint-dir results/task006_final/training/checkpoints \
  --output-dir results/task007_profile --profile

PYTHONPATH="$PWD" .venv/bin/python scripts/run_predictive_pilot.py \
  --config configs/wikitext2_predictive.yaml --corpus-dir data/wikitext-2-raw-v1 \
  --checkpoint-dir results/task006_final/training/checkpoints \
  --output-dir results/task007_predictive
```

Use a fresh output directory. Profile mode measures the first two triplets of
the same full plan and skips plotting. Both runs read local artifacts and fail
if a required artifact is missing or the checkpoint is incompatible with the
prepared corpus.

Each triplet draws six distinct articles from the official validation
partition, then one uniform article-local window per article. The plan records
split-qualified article IDs, indices, half-open token ranges including the
last shifted target, and hashes of both the input context and the full
example. The sampler redraws a triplet with identical input contexts.
Task 006's loader screens exact duplicate full articles and retained prefixes.
Partial text overlap can still occur. The sampler permits article and window
reuse between triplets, including switching roles. The plan records earlier
document roles and window and context reuse. For each triplet, all methods
using selection data share the same A and B. The runner fits every basis
before extracting C. Both checkpoints use the same plan, and each gradient
uses a separate graph at fixed FP32 weights in evaluation mode.

For a matrix with `d` output coordinates, let `U_A` and `U_B` contain the
leading resolved left singular vectors up to the candidate rank. Take the
thin SVD `U_A.T @ U_B = L diag(cosines) R.T`. The corresponding principal
directions are `a_i = U_A @ L[:, i]` and `b_i = U_B @ R[:, i]`. Each pair has
inner product `cosines[i]`, and the sums `a_i + b_i` are mutually orthogonal.
For a resolved positive cosine, the sum is an eigenvector of
`U_A @ U_A.T + U_B @ U_B.T` with eigenvalue `1 + cosines[i]`. Thus the
leading `k` sums maximize the trace of the two candidate projectors over
rank-`k` prediction projectors. Reduced QR returns an orthonormal basis for
their span. A joint sign flip leaves the span invariant, and any joint
rotation within an entirely selected tied block also leaves it invariant.

The gradient SVD resolves singular values above
`max(shape) * eps(FP32) * sigma_max`. The method uses the effective candidate
ranks when fewer than the configured number of directions are resolved. It
records a failure when fewer than `k` aligned directions are available, the candidate cutoff
cuts a tied gradient singular block, a selected cosine is at or below
`d * eps(FP32)`, or the cosine gap across `k` is at or below that tolerance.
This avoids assigning the result to an arbitrary orientation in a degenerate
block. The energy baseline uses the leading `k` resolved left singular
directions of `(G_A + G_B) / 2`, with the same SVD and gradient tie checks.
The optional A-only diagnostic uses the leading directions of `G_A`.
The geometric control averages scores of seeded Gaussian reduced-QR bases
with expected capture `k / d`. It reuses the same random bases for a given
triplet, matrix, and rank across checkpoints.

For any selected basis `U`, the score is
`||U.T @ G_C||_F^2 / ||G_C||_F^2`. This is the fraction of the held-out
gradient's squared energy in the span of `U`. Zero or nonfinite held-out
gradients yield null scores with a recorded reason. The primary matched
difference subtracts the average-gradient energy baseline from the
reproducibility score for the same checkpoint, triplet, matrix, and rank.

The output includes the corpus manifest, experiment and sampling plan,
checkpoint hashes, raw observations in JSON and CSV, matched summary tables
in JSON and CSV, four figures, and timing and peak RSS. The raw records keep
selection failures, gradient ranks and norms, A/B capture and alignment,
and the individual held-out scores and differences. The summaries group by
rank, checkpoint, projection type, layer, and full matrix name. Groups
average over their fixed matrix set within each triplet and require valid
matches for that entire group. Checkpoint changes match the same triplets
and matrices first. The sample SD and empirical 10th–90th percentiles
describe triplet variation.

These measurements are exploratory. All three roles use validation windows,
articles can recur across triplets, and both checkpoints are from one
training run. The results measure within-partition gradient prediction.
Independent training runs and a prespecified test partition would be needed
for confirmatory evidence. Optimizer performance would require a separate
intervention experiment.

### Pooled-gradient energy comparison

After reviewing the initial exploratory results, Task 007 added a pooled-energy
baseline. It takes the leading rank-`k` left singular space of the FP32 matrix
`torch.cat([G_A, G_B], dim=1)`. This gives the leading eigenspace of
`G_A @ G_A.T + G_B @ G_B.T` and preserves energy from opposite-signed gradients.
It uses the same A/B minibatches, rank budget, numerical-rank rule, and SVD
cutoff checks as the other energy methods. If one gradient is zero, the other
can supply the basis. Nonfinite gradients, insufficient pooled rank, and tied
cutoffs are recorded as selection failures. C supplies the held-out score.

`pooled_paired_difference` is reproducibility's score minus pooled energy's
score on the same observation. The `pooled_by_checkpoint` and
`pooled_checkpoint_comparisons` tables use the corresponding pairwise cohort.
The original average-gradient tables retain their original cohort. All summaries
are descriptive and use the original validation triplets.

```bash
PYTHONPATH="$PWD" .venv/bin/python scripts/run_predictive_pilot.py \
  --config configs/wikitext2_predictive.yaml --corpus-dir data/wikitext-2-raw-v1 \
  --checkpoint-dir results/task006_final/training/checkpoints \
  --sampling-plan results/task007_predictive/sampling_plan.json \
  --output-dir results/task007_predictive_pooled
```

## Multi-seed predictive validity

Task 008 repeats the held-out gradient study on three fresh CPU AdamW models.
The versioned protocol in `configs/wikitext2_multiseed_v1.json` fixes initialization
and shuffle pairs (180, 181), (182, 183), and (184, 185). Each run trains on
40,960 target tokens and saves steps 40 and 80. The primary outcome is the
step-80, rank-2 difference in held-out capture between reproducibility and
pooled energy. The Task 007 results informed the protocol. Its seed is
historical evidence outside the new seed-level summary.

From the repository root, use the local cached WikiText-2 corpus and the Task
007 pooled pilot artifacts. Each phase publishes into a fresh directory and
fails if the frozen inputs or checkpoint provenance differ.

```bash
common=(--corpus-dir data/wikitext-2-raw-v1
        --historical-dir results/task007_predictive_pooled
        --output-dir results/task008_multiseed)

.venv/bin/python -m scripts.run_multiseed_predictive prepare \
  --protocol configs/wikitext2_multiseed_v1.json "${common[@]}"
.venv/bin/python -m scripts.run_multiseed_predictive profile "${common[@]}"
.venv/bin/python -m scripts.run_multiseed_predictive run "${common[@]}"
```

Preparation reconstructs the train and validation partitions from their pinned
shards and verifies their records against the historical dataset manifest.
The test shard stays unopened. The frozen validation plan prioritizes articles
unused in Task 007 and records later article reuse. Its overlap screen rejects
sampled windows sharing 32 contiguous source bytes. A, B, and C come from six
distinct articles per triplet. All training seeds, checkpoints, and methods
reuse the frozen plan.

The profile runs two steps and two triplets with the full architecture. The
full experiment averages paired matrix scores within each complete triplet,
then averages the valid triplets for each training seed. The across-seed mean
and sample standard deviation use equal seed weights. Triplet quantiles
describe the frozen plan's variation. The full output contains per-seed
training and checkpoint manifests, raw records, JSON and CSV summaries, five
plots, and resource measurements under the ignored results directory.

## Frozen official test evaluation

Task 009 uses the Task 008 checkpoints from initialization and shuffle seed
pairs 180/181, 182/183, and 184/185. Task 008 selected and scored directions
with validation text. Task 009 selects directions with validation gradients
A and B, then scores them against official test gradient C. Earlier work
accessed test bytes for corpus manifests and duplicate checks. Test gradient
outcomes were held back during method development. The validation findings
informed this frozen evaluation, which has no independent formal
preregistration and measures predictive gradient energy.

The [versioned protocol](configs/wikitext2_heldout_test_v1.json) fixes step 80,
selected rank 2, candidate rank 8, and the signed comparison of
reproducibility-aligned selection minus pooled-gradient energy. It also fixes
rank 4 at step 80 and ranks 2 and 4 at step 40 as descriptive analyses. The
paired primary score gives equal weight to all 12 attention and MLP projection
matrices in a complete triplet, to each complete triplet within one seed, and
to the three training seeds. An invalid primary matrix pair makes its whole
triplet incomplete. The reported SD is the sample SD across training seeds.

The plan uses two article-local windows per minibatch. A and B draw from
four distinct validation articles in each triplet, and C draws from two
distinct test articles. It records article IDs, split and article window
indices, token ranges including shifted targets, content hashes, retry
reasons, and article reuse. The overlap screen compares sampled source
fragments across all roles and triplets. The corpus remains the same pinned
WikiText-2 preprocessing, which caps the sample pools by article count and
retained bytes.

The three commands use cached shards and existing checkpoints. Preparation
writes the protocol, plan, corpus, checkpoint verification, and source hashes
before any gradient scoring. The profile uses the first two Task 008
validation-only triplets at the first saved checkpoint for seed 180 and
writes resource measurements. The canonical run reserves its experiment
directory before scoring and saves raw JSON shards per checkpoint, their
hash index, JSON and CSV summaries, timing and peak RSS, and five plots.

```bash
common=(--corpus-dir data/wikitext-2-raw-v1
        --task008-dir results/task008_multiseed
        --reference-dir results/task007_predictive_pooled
        --output-dir results/task009_heldout_test)

.venv/bin/python -m scripts.run_heldout_test prepare \
  --protocol configs/wikitext2_heldout_test_v1.json "${common[@]}"
.venv/bin/python -m scripts.run_heldout_test profile "${common[@]}"
.venv/bin/python -m scripts.run_heldout_test run "${common[@]}"
```

The canonical run completed all 36 primary triplets and all 432 matrix
comparisons. The frozen plan used 48 validation articles and 24 test
articles, without retries or article reuse. Primary results are percentage
points of test gradient energy captured by reproducibility minus pooled energy.

| Initialization / shuffle seed | Task 009 validation → test | Task 008 validation → validation |
| --- | ---: | ---: |
| 180 / 181 | −1.73 | +3.98 |
| 182 / 183 | +0.59 | +7.84 |
| 184 / 185 | +3.28 | +3.05 |
| Equal-seed mean | +0.71 | +4.96 |
| Sample SD across seeds | 2.51 | 2.54 |

At step 80 and rank 2, the mean captured fractions were 68.88% for
reproducibility, 68.16% for pooled energy, 65.67% for average energy, 63.36%
for A-only energy, and 2.86% for random bases. All methods shared the complete
primary triplets. The primary advantage was much smaller on test, with a
negative result for one seed. The same three trained models and different
held-out sampling protocols make this a descriptive transfer check. The
primary result alone provides insufficient evidence to start optimizer
development.

The test run took 26.84 seconds and reached 249.36 MiB peak process RSS on
CPU. The validation-only profile took 1.34 seconds and reached 188.58 MiB.
Protocol and plan hashes are in `results/task009_heldout_test/frozen_inputs.json`.
The seed table, triplet distributions, diagnostic counts, and secondary
comparisons are in `results/task009_heldout_test/experiment/summary.json`.

### Task 010 · Sampling-protocol sensitivity

Task 010 measures how the original Task 008 and Task 009 validation A/B plans
affect the reproducibility-minus-pooled-energy advantage when both evaluate the
same newly sampled validation C gradients. The primary comparison uses step 80,
rank 2, and candidate rank 8 across the three original training seeds. Run from
the repository root with the pilot dependencies and existing cached artifacts.

```bash
python -m scripts.run_sampling_sensitivity prepare
python -m scripts.run_sampling_sensitivity profile
python -m scripts.run_sampling_sensitivity run
```

The runner verifies the original plans and checkpoints, and freezes a 12-triplet
validation C plan before the two-triplet profile. It saves the protocol, hashes,
window records, and provenance in `results/task010_sampling_sensitivity/`. The
`experiment/` subdirectory contains raw measurements, paired comparisons,
seed aggregates, failure diagnostics, plots, and runtime. The new matched
comparison gives equal weight to all prespecified matrices within each complete
triplet, then to triplets within each seed, and then to training seeds. The
historical Task 008 validation and Task 009 frozen test summaries are included
for context. A/B plans and C pools both differed between those studies, so
their comparison cannot identify a causal distribution-shift effect.

### Task 011 · Multi-plan gradient predictive robustness

Task 011 crosses three A/B selection plans with three held-out C plans
using only official WikiText-2 validation gradients and the original Task 008
checkpoints. At step 80 and rank 2, reproducibility captured **1.676 pp**
more held-out energy on average than pooled-gradient energy (seed sample SD
**2.061 pp**). It led in 22 of 27 seed–plan combinations, with sign changes
across both sampling dimensions and a negative mean for one seed.

The [Task 011 report](docs/task011_multiplan_predictive_robustness.md) records
the frozen protocol, provenance, crossed results, validity sensitivity,
secondary diagnostics, and reproduction commands. Artifacts are under
`results/task011_multiplan_predictive/`.
