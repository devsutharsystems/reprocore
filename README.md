# ReproCore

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
.venv/bin/python scripts/train.py --config configs/adamw_tiny.yaml --output-dir results/adamw_tiny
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
.venv/bin/python scripts/train.py --config configs/adamw_tiny.yaml --output-dir results/example --stop-after 7
.venv/bin/python scripts/train.py --config configs/adamw_tiny.yaml --output-dir results/example --resume results/example/checkpoints/step-00000007.pt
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
.venv/bin/python scripts/analyze_gradients.py --config configs/adamw_tiny.yaml \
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
