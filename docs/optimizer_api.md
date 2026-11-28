# Fixed-subspace optimizer API

The dense FP32 CPU research interfaces in
`reprocore.optim.fixed_subspace` are:

| Class | Selected first moment | Selected second moment |
| --- | --- | --- |
| `FixedSubspaceAdamW` | `(r, n)` exponential average of `H` | `(r, n)` exponential average of each squared coordinate |
| `ColumnIsotropicProjectedAdamW` | `(r, n)` exponential average of `H` | `(n,)` exponential average of the mean squared coordinates per column |

Supply a model, a nonempty mapping from trainable parameter names to basis
tensors, a `TrainingConfig` and a finite nonnegative `tail_scale` keyword.
All trainable parameters must be FP32 CPU tensors. Each selected
parameter is a matrix `W` of shape `(m, n)`. Its basis `U` is a dense
FP32 CPU tensor of shape `(m, r)`, with `1 <= r <= m` and
`U.T @ U` equal to the identity to the implementation's numerical
tolerance. Names come from `model.named_parameters()`. A tied parameter
can be selected through a single alias and is counted once. The optimizer
clones each basis on construction and holds it fixed, with its rank,
throughout the run. Basis selection and any gradient clipping are the
caller’s responsibility.

For gradient `G`, the selected path computes `H = U.T @ G`, updates its
bias-corrected moments, and maps the adaptively scaled direction back
through `U`. It adds the first-order residual
`tail_scale * (G - U @ H)`, which uses no persistent moment. Set
`tail_scale=0` to omit the residual. Weight decay is decoupled from the
gradient update and applies to the entire selected matrix. Unselected
trainable parameters use PyTorch AdamW with the same configured learning
rate, betas, epsilon and weight decay. Missing gradients skip the step and
decay for that parameter. Present zero gradients advance its counter.

Column-isotropic scaling uses one scalar denominator across all `r`
coordinates of each column. With matching subspaces and equivalently
initialized moments, an orthogonal change of basis gives the same lifted
update in exact arithmetic. Task 015 passed its FP32 loss gates and failed
its FP32 model-parameter-level gates. Refresh, rank adaptation and state
transport are outside the implemented prototypes. These classes expose
`step`, `zero_grad`, `state_dict`, `load_state_dict` and `memory` as
research interfaces. They are wrapper classes rather than subclasses of
`torch.optim.Optimizer`. [Source](../reprocore/optim/fixed_subspace.py) ·
[Task 015](task015_column_isotropic_optimizer.md)

## CPU example

The example performs an autograd step, checks that both parameters changed,
and restores a copy of the resulting state into a matching optimizer.

```python
from copy import deepcopy

import torch
from torch import nn

from reprocore.optim.fixed_subspace import ColumnIsotropicProjectedAdamW
from reprocore.training.config import TrainingConfig

model = nn.Linear(2, 2, device="cpu", dtype=torch.float32)
with torch.no_grad():
    model.weight.fill_(0.5)
    model.bias.zero_()
bases = {"weight": torch.tensor([[1.0], [0.0]], device="cpu", dtype=torch.float32)}
settings = TrainingConfig(learning_rate=0.01, weight_decay=0.0, device="cpu")
optimizer = ColumnIsotropicProjectedAdamW(model, bases, settings, tail_scale=1.0)

before = deepcopy(model.state_dict())
optimizer.zero_grad()
inputs = torch.tensor([[1.0, 2.0]], device="cpu", dtype=torch.float32)
model(inputs).square().mean().backward()
optimizer.step()
for name, parameter in model.named_parameters():
    assert torch.isfinite(parameter).all() and not torch.equal(parameter, before[name])
assert optimizer.memory()["total_state_bytes"] == 52

restored_model = nn.Linear(2, 2, device="cpu", dtype=torch.float32)
restored_model.load_state_dict(model.state_dict())
restored = ColumnIsotropicProjectedAdamW(
    restored_model, bases, settings, tail_scale=1.0
)
restored.load_state_dict(deepcopy(optimizer.state_dict()))
assert restored.memory() == optimizer.memory()
```

## State and restoration

`memory()` reports backing storage bytes by tensor and parameter path.
The total includes the cloned bases, selected moment tensors, common
AdamW moment tensors and per-parameter step counters. Selected state is
allocated on construction. Common AdamW state is allocated when its
parameters first receive gradients. The accounting covers persistent
optimizer tensors. Model weights, gradients, activations, temporary
workspace, allocator overhead and process memory require separate measurements.

`state_dict()` exposes live tensor references. Serialize immediately or
make a deep copy when retaining a snapshot in memory. Recreate the same
variant with the same model parameter partition and order, settings,
tail scale and exactly matching bases before loading. Restore model state
separately. The coordinatewise and column-isotropic state formats are
versioned separately. The [historical snapshot helper](../reprocore/optim/checkpoint.py)
also checks the run identity, parameter order, completed step and SHA-256.
It uses `torch.load(..., weights_only=True, map_location="cpu")` and restores
the model and the Python, NumPy and PyTorch CPU RNG states. Use artifacts
from trusted sources. Matching CPU replay has local evidence. Cross-version
checkpoint compatibility remains unverified.

## Experimental dynamic optimizer

`reprocore.optim.dynamic_subspace.DynamicColumnIsotropicProjectedAdamW`
accepts a dense FP32 CPU model, canonical matrix specifications, owned initial
bases, training options, a persistent byte budget, and a refresh schedule.
`refresh()` installs ranks and bases at a scheduled update boundary. When the
rank and basis bytes are unchanged, it preserves selected state. Changed
directions or ranks reset both selected moments and their age. Common AdamW
state continues across refreshes.

Use `memory()` for the persistent tensor ledger and the versioned dynamic
checkpoint interface for recovery. The recorded real-data study used the pinned
CPU stack and five designated step-40 recovery receipts. The Task 025B
advancement criterion failed. [Dynamic API and checkpoint contract](task024_dynamic_optimizer_and_recovery.md) ·
[Scientific assessment](task026_scientific_assessment.md)
