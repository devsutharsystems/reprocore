"""Optimizer-step training and full validation for next-token batches."""

import math
import time
from collections.abc import Callable, Iterable

import torch
from torch import Tensor, nn
from torch.optim import Optimizer

from reprocore.models.transformer import Transformer

from .config import TrainingConfig
from .metrics import StepMetrics, ValidationMetrics

Batch = tuple[Tensor, Tensor]


def _batch_loss(
    model: Transformer, batch: Batch, device: torch.device, phase: str
) -> tuple[Tensor, float]:
    """Pass already shifted targets through and read the scalar cross-entropy."""
    input_ids, targets = batch
    _, loss = model(input_ids.to(device), targets.to(device))
    if loss is None or loss.ndim != 0:
        raise ValueError(f"{phase} must return a scalar loss")
    value = loss.detach().item()
    if not math.isfinite(value):
        raise FloatingPointError(f"{phase} produced a nonfinite loss: {value}")
    if value < 0:
        raise ValueError(f"{phase} produced a negative cross-entropy: {value}")
    return loss, value


def evaluate(
    model: Transformer, validation_loader: Iterable[Batch], device: torch.device
) -> ValidationMetrics:
    """Evaluate every validation batch and restore the model's original mode."""
    original_modes = [(module, module.training) for module in model.modules()]
    loss_sum = 0.0
    token_count = 0
    try:
        model.eval()
        with torch.inference_mode():
            for batch_index, batch in enumerate(validation_loader, 1):
                _, batch_loss = _batch_loss(
                    model, batch, device, f"validation batch {batch_index}"
                )
                batch_tokens = batch[1].numel()
                loss_sum += batch_loss * batch_tokens
                token_count += batch_tokens
    finally:
        for module, was_training in original_modes:
            module.training = was_training

    if token_count == 0:
        raise ValueError("validation loader yielded no target tokens")
    average_loss = loss_sum / token_count
    if not math.isfinite(average_loss):
        raise FloatingPointError("validation average loss is nonfinite")
    try:
        perplexity = math.exp(average_loss)
    except OverflowError as exc:
        raise FloatingPointError("validation perplexity is nonfinite") from exc
    return ValidationMetrics(average_loss, perplexity)


def _check_gradients(
    model: Transformer, max_norm: float | None, step: int
) -> float | None:
    """Reject invalid gradients and optionally clip their global L2 norm."""
    parameters = [
        parameter for parameter in model.parameters() if parameter.grad is not None
    ]
    if not parameters:
        raise RuntimeError(f"training step {step} produced no parameter gradients")
    if max_norm is not None:
        try:
            norm = nn.utils.clip_grad_norm_(
                parameters, max_norm, error_if_nonfinite=True
            )
        except RuntimeError as exc:
            raise RuntimeError(
                f"training step {step} gradient clipping failed: {exc}"
            ) from exc
        return norm.item()

    finite = torch.stack(
        [torch.isfinite(parameter.grad).all() for parameter in parameters]
    )
    if not finite.all().item():
        raise FloatingPointError(f"training step {step} produced nonfinite gradients")
    return None


def _synchronize(device: torch.device) -> None:
    """Wait for queued accelerator work before reading the wall clock."""
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def train(
    model: Transformer,
    optimizer: Optimizer,
    train_loader: Iterable[Batch],
    validation_loader: Iterable[Batch],
    config: TrainingConfig,
    *,
    device: torch.device,
    on_step: Callable[[StepMetrics], None] | None = None,
    completed_step: int = 0,
    elapsed_before: float = 0.0,
    stop_after: int | None = None,
) -> list[StepMetrics]:
    """Train from a completed update through max_steps or an intentional pause.

    The caller constructs and restores the model, optimizer, RNGs, and loader
    before a resume. A fresh training iterator starts when the current one is
    exhausted. Validation runs at the configured interval and at max_steps.
    """
    if train_loader is validation_loader:
        raise ValueError("training and validation require separate loaders")
    if not 0 <= completed_step < config.max_steps:
        raise ValueError("completed_step must be less than max_steps and nonnegative")
    if stop_after is None:
        stop_after = config.max_steps
    if (
        type(stop_after) is not int
        or not completed_step < stop_after <= config.max_steps
    ):
        raise ValueError(
            "stop_after must exceed the completed step and be at most max_steps"
        )

    model.train()
    _synchronize(device)
    started = time.perf_counter()
    train_batches = iter(train_loader)
    history: list[StepMetrics] = []

    for step in range(completed_step + 1, stop_after + 1):
        batch = next(train_batches, None)
        if batch is None:
            train_batches = iter(train_loader)
            batch = next(train_batches, None)
            if batch is None:
                raise ValueError(f"training loader yielded no batches at step {step}")
        optimizer.zero_grad(set_to_none=True)
        loss, train_loss = _batch_loss(model, batch, device, f"training step {step}")
        loss.backward()
        gradient_norm = _check_gradients(model, config.grad_clip_norm, step)
        learning_rate = float(optimizer.param_groups[0]["lr"])
        optimizer.step()

        validation = None
        if step % config.eval_interval == 0 or step == config.max_steps:
            validation = evaluate(model, validation_loader, device)

        _synchronize(device)
        session_elapsed = time.perf_counter() - started
        metrics = StepMetrics(
            step=step,
            train_loss=train_loss,
            validation_loss=validation.loss if validation else None,
            validation_perplexity=validation.perplexity if validation else None,
            learning_rate=learning_rate,
            gradient_norm=gradient_norm,
            elapsed_seconds=elapsed_before + session_elapsed,
            session_elapsed_seconds=session_elapsed,
        )
        history.append(metrics)
        if on_step is not None:
            on_step(metrics)

    return history
