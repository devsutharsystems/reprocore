"""Scalar training and validation metrics and their JSONL representation."""

import json
from dataclasses import asdict, dataclass
from typing import TextIO


@dataclass(frozen=True)
class ValidationMetrics:
    """Cross-entropy per target token and the corresponding perplexity."""

    loss: float
    perplexity: float


@dataclass(frozen=True)
class StepMetrics:
    """Measurements for a completed optimizer step and its optional validation."""

    step: int
    train_loss: float
    validation_loss: float | None
    validation_perplexity: float | None
    learning_rate: float
    gradient_norm: float | None
    elapsed_seconds: float


def write_metrics(stream: TextIO, metrics: StepMetrics) -> None:
    """Append and flush one JSONL record using null for unavailable metrics."""
    stream.write(json.dumps(asdict(metrics), allow_nan=False) + "\n")
    stream.flush()
