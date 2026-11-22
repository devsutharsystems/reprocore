"""Extract unclipped projection gradients from the next-token loss."""

import torch
from torch import Tensor
from torch.func import functional_call

from reprocore.models.transformer import Transformer

Batch = tuple[Tensor, Tensor]

_PROJECTION_SUFFIXES = (
    ".attn.q_proj.weight",
    ".attn.k_proj.weight",
    ".attn.v_proj.weight",
    ".attn.out_proj.weight",
    ".mlp.up_proj.weight",
    ".mlp.down_proj.weight",
)


def projection_weights(model: Transformer) -> dict[str, Tensor]:
    """Identify attention and MLP weight matrices by their full parameter names."""
    weights = {
        name: parameter
        for name, parameter in model.named_parameters()
        if name.endswith(_PROJECTION_SUFFIXES)
    }
    if not weights:
        raise ValueError("model has no attention or MLP projection weights")
    for name, weight in weights.items():
        if weight.ndim != 2 or min(weight.shape) == 0:
            raise ValueError(f"expected a nonempty weight matrix for {name}")
        if not weight.requires_grad:
            raise ValueError(f"missing gradient for {name}: weight is frozen")
    return weights


def extract_gradients(
    model: Transformer, batch: Batch, *, allow_nonfinite: bool = False
) -> dict[str, Tensor]:
    """Return detached FP32 gradient matrices keyed by full parameter name.

    Use a fresh graph and the already shifted targets for each minibatch. The
    Transformer reads the original parameters. Forward buffer writes, if any,
    go to private copies. The caller must keep the model free of concurrent
    updates during analysis. Callers recording per-matrix failures can opt in
    to receiving nonfinite matrices if the scalar loss was finite.
    """
    weights = projection_weights(model)
    device = next(iter(weights.values())).device
    for name, parameter in model.named_parameters():
        if parameter.dtype != torch.float32 or parameter.device != device:
            raise ValueError(f"expected an FP32 parameter on {device} for {name}")
    if torch.is_inference_mode_enabled():
        raise ValueError("gradient extraction requires inference mode to be disabled")

    input_ids, targets = batch
    original_modes = [(module, module.training) for module in model.modules()]
    try:
        model.eval()
        with (
            torch.enable_grad(),
            torch.autocast(device_type=device.type, enabled=False),
        ):
            buffers = {
                name: buffer.detach().clone() for name, buffer in model.named_buffers()
            }
            _, loss = functional_call(
                model, buffers, (input_ids.to(device), targets.to(device))
            )
            if loss is None or loss.ndim != 0 or loss.dtype != torch.float32:
                raise ValueError("analysis requires a scalar FP32 next-token loss")
            if not torch.isfinite(loss):
                raise FloatingPointError(
                    "analysis produced a nonfinite next-token loss"
                )
            if not loss.requires_grad:
                raise ValueError("missing gradients: next-token loss is detached")
            gradients = torch.autograd.grad(
                loss, tuple(weights.values()), allow_unused=True
            )
    finally:
        for module, was_training in original_modes:
            module.training = was_training

    result = {}
    for (name, weight), gradient in zip(weights.items(), gradients, strict=True):
        if gradient is None:
            raise ValueError(
                f"missing gradient for {name}: loss does not use the weight"
            )
        if gradient.dtype != torch.float32 or gradient.shape != weight.shape:
            raise ValueError(f"unexpected gradient dtype or shape for {name}")
        if not allow_nonfinite and not torch.isfinite(gradient).all():
            raise FloatingPointError(f"nonfinite gradient for {name}")
        result[name] = gradient.detach()
    return result
