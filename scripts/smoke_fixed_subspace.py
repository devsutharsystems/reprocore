"""Exercise both branches of one CPU fixed-subspace update with synthetic gradients."""

import json

import torch
from torch import nn

from reprocore.optim.fixed_subspace import ColumnIsotropicProjectedAdamW
from reprocore.training.config import TrainingConfig


def main():
    model = nn.Module()
    model.register_parameter(
        "weight", nn.Parameter(torch.ones((2, 2), dtype=torch.float32))
    )
    model.register_parameter("bias", nn.Parameter(torch.zeros(2, dtype=torch.float32)))
    optimizer = ColumnIsotropicProjectedAdamW(
        model,
        {"weight": torch.tensor([[1.0], [0.0]], dtype=torch.float32)},
        TrainingConfig(learning_rate=0.01, weight_decay=0.0, device="cpu"),
        tail_scale=1.0,
    )
    model.weight.grad = torch.tensor([[2.0, -1.0], [0.5, -0.5]], dtype=torch.float32)
    model.bias.grad = torch.tensor([3.0, -3.0], dtype=torch.float32)
    optimizer.step()
    torch.testing.assert_close(
        model.weight, torch.tensor([[0.99, 1.01], [0.995, 1.005]])
    )
    torch.testing.assert_close(model.bias, torch.tensor([-0.01, 0.01]))
    memory = optimizer.memory()["total_state_bytes"]
    if memory != 52:
        raise ValueError(f"unexpected smoke optimizer tensor storage: {memory} bytes")
    print(
        json.dumps(
            {
                "device": "cpu",
                "optimizer_state_bytes": memory,
                "updates": 1,
                "status": "ok",
            }
        )
    )


if __name__ == "__main__":
    main()
