"""Scalar training and validation metrics and their JSONL representation."""

import json
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from pathlib import Path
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
    session_elapsed_seconds: float | None = None


def write_metrics(
    stream: TextIO, metrics: StepMetrics, *, include_session_elapsed: bool = False
) -> str:
    """Append and flush one JSONL record and return the written line."""
    row = asdict(metrics)
    if not include_session_elapsed:
        del row["session_elapsed_seconds"]
    line = json.dumps(row, allow_nan=False) + "\n"
    stream.write(line)
    stream.flush()
    return line


def check_metrics_history(
    path: Path,
    completed_step: int,
    elapsed_seconds: float,
    *,
    allow_later_steps: bool = False,
) -> Iterator[bytes]:
    """Read complete, consecutive rows through the checkpoint's last step."""
    last_step = 0
    with path.open("rb") as stream:
        for index, line in enumerate(stream, 1):
            if index > completed_step:
                if allow_later_steps:
                    break
                raise ValueError(
                    f"metrics history is ahead of checkpoint step {completed_step}; "
                    "use a checkpoint and run history ending at the same step"
                )
            try:
                row = json.loads(line)
                if (
                    not line.endswith(b"\n")
                    or type(row["step"]) is not int
                    or row["step"] != index
                ):
                    raise ValueError("expected a complete, consecutive step")
                if (
                    index == completed_step
                    and row["elapsed_seconds"] != elapsed_seconds
                ):
                    raise ValueError("elapsed time differs from the checkpoint")
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(
                    f"invalid metrics history at row {index}: {exc}"
                ) from exc
            last_step = index
            yield line
    if last_step != completed_step:
        raise ValueError(
            f"metrics history ends at step {last_step}, behind checkpoint step {completed_step}"
        )
