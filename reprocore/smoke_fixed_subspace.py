"""Exercise both branches of one CPU fixed-subspace update with synthetic gradients."""

import json

import torch
from torch import nn

from reprocore.optim.fixed_subspace import ColumnIsotropicProjectedAdamW
from reprocore.training.config import TrainingConfig


def main() -> None:
    model = nn.Module()
    model.register_parameter(
        "weight", nn.Parameter(torch.ones((2, 2), dtype=torch.float32, device="cpu"))
    )
    model.register_parameter(
        "bias", nn.Parameter(torch.zeros(2, dtype=torch.float32, device="cpu"))
    )
    optimizer = ColumnIsotropicProjectedAdamW(
        model,
        {"weight": torch.tensor([[1.0], [0.0]], dtype=torch.float32, device="cpu")},
        TrainingConfig(learning_rate=0.01, weight_decay=0.0, device="cpu"),
        tail_scale=1.0,
    )
    model.weight.grad = model.weight.new_tensor([[2.0, -1.0], [0.5, -0.5]])
    model.bias.grad = model.bias.new_tensor([3.0, -3.0])
    optimizer.step()

    if any(not torch.isfinite(parameter).all() for parameter in model.parameters()):
        raise FloatingPointError("nonfinite smoke model parameter after optimizer step")
    torch.testing.assert_close(
        model.weight, model.weight.new_tensor([[0.99, 1.01], [0.995, 1.005]])
    )
    torch.testing.assert_close(model.bias, model.bias.new_tensor([-0.01, 0.01]))

    memory = optimizer.memory()
    parameters = memory["parameters"]
    paths = {name: record["path"] for name, record in parameters.items()}
    if paths != {"weight": "selected", "bias": "common"}:
        raise ValueError(f"unexpected smoke optimizer parameter coverage: {paths}")
    expected_shapes = {
        "weight": {"basis": [2, 1], "exp_avg": [1, 2], "exp_avg_sq": [2], "step": []},
        "bias": {"exp_avg": [2], "exp_avg_sq": [2], "step": []},
    }
    for name, record in parameters.items():
        shapes = {key: tensor["shape"] for key, tensor in record["tensors"].items()}
        if shapes != expected_shapes[name]:
            raise ValueError(
                f"unexpected smoke optimizer state shapes for {name}: {shapes}"
            )
    if memory["total_state_bytes"] != 52:
        raise ValueError(
            f"unexpected smoke optimizer tensor storage: {memory['total_state_bytes']} bytes"
        )
    print(
        json.dumps(
            {
                "device": "cpu",
                "optimizer_state_bytes": memory["total_state_bytes"],
                "updates": 1,
                "status": "ok",
            }
        )
    )


if __name__ == "__main__":
    main()
