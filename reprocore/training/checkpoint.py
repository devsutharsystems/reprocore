"""Versioned training snapshots. Load checkpoints only from trusted sources."""

import math
import os
import pickle
import random
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch import Tensor
from torch.optim import AdamW

from reprocore.models.transformer import Transformer

from .config import CHECKPOINT_SETTINGS, ExperimentConfig

FORMAT_VERSION = 1


@dataclass(frozen=True)
class Checkpoint:
    """Serialized values and state dictionaries for an already completed update."""

    completed_step: int
    config: dict
    device: str
    model_state: dict
    optimizer_state: dict
    rng_state: dict
    sampler_state: dict
    validation_rng: Tensor
    elapsed_seconds: float
    metadata_sha256: str
    metrics_sha256: str


def save_checkpoint(path: Path, checkpoint: Checkpoint) -> None:
    """Publish a complete snapshot atomically without replacing an existing file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_file = tempfile.mkstemp(
        dir=path.parent, prefix=".checkpoint-"
    )
    try:
        with os.fdopen(descriptor, "wb") as stream:
            torch.save({"format_version": FORMAT_VERSION, **vars(checkpoint)}, stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temporary_file, path)
    finally:
        Path(temporary_file).unlink()


def load_checkpoint(path: Path, *, mmap: bool = False) -> Checkpoint:
    """Read state onto CPU with the restricted weights-only unpickler."""
    with path.open("rb") as stream:
        try:
            # Analysis can map saved storage and read only the model tensors.
            payload = torch.load(
                path if mmap else stream,
                map_location="cpu",
                weights_only=True,
                mmap=mmap,
            )
        except (
            pickle.UnpicklingError,
            RuntimeError,
            EOFError,
            ValueError,
            TypeError,
            IndexError,
        ) as exc:
            raise ValueError(f"invalid checkpoint at {path}: {exc}") from exc

    try:
        if not isinstance(payload, dict):
            raise TypeError("expected a state mapping")
        version = payload.pop("format_version", None)
        if type(version) is not int or version != FORMAT_VERSION:
            raise ValueError(f"unsupported checkpoint format version {version!r}")
        checkpoint = Checkpoint(**payload)
        _validate_payload(checkpoint)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"invalid checkpoint at {path}: {exc}") from exc
    return checkpoint


def _validate_payload(checkpoint: Checkpoint) -> None:
    if type(checkpoint.completed_step) is not int or checkpoint.completed_step <= 0:
        raise ValueError("completed_step must be a positive integer")
    for name in (
        "config",
        "model_state",
        "optimizer_state",
        "rng_state",
        "sampler_state",
    ):
        if not isinstance(getattr(checkpoint, name), dict):
            raise TypeError(f"{name} must be a state mapping")
    if not isinstance(checkpoint.validation_rng, Tensor):
        raise TypeError("validation_rng must be a tensor")
    elapsed = checkpoint.elapsed_seconds
    if type(elapsed) not in (int, float) or not math.isfinite(elapsed) or elapsed < 0:
        raise ValueError("elapsed_seconds must be finite and nonnegative")
    for name in ("device", "metadata_sha256", "metrics_sha256"):
        if not isinstance(getattr(checkpoint, name), str):
            raise TypeError(f"{name} must be a string")


def validate_resume(
    checkpoint: Checkpoint, config: ExperimentConfig, device: torch.device
) -> None:
    """Reject changes to inputs, optimizer settings, device, and metric cadence."""
    current = asdict(config)
    try:
        saved = asdict(ExperimentConfig.from_mapping(checkpoint.config))
    except (TypeError, ValueError, RuntimeError) as exc:
        raise ValueError(f"invalid checkpoint configuration: {exc}") from exc
    for section in ("model", "data", "dataset", "tokenizer"):
        if saved[section] != current[section]:
            raise ValueError(f"checkpoint {section} configuration is incompatible")
    if checkpoint.device != str(device):
        raise ValueError("checkpoint device is incompatible with the current device")

    saved_training = saved["training"]
    overridable = {"max_steps", "device", *CHECKPOINT_SETTINGS}
    for name, value in current["training"].items():
        if name not in overridable and saved_training[name] != value:
            raise ValueError(f"checkpoint training.{name} is incompatible")

    completed = checkpoint.completed_step
    if completed > saved_training["max_steps"]:
        raise ValueError("invalid checkpoint step exceeds its saved max_steps")
    if completed >= config.training.max_steps:
        raise ValueError("max_steps must exceed the checkpoint's completed step")
    if (
        completed == saved_training["max_steps"]
        and completed % config.training.eval_interval
    ):
        raise ValueError(
            "cannot extend a checkpoint with off-interval final validation; "
            "use --stop-after to pause before max_steps"
        )


def _has_mps_rng() -> bool:
    return hasattr(torch.mps, "get_rng_state") and hasattr(torch.mps, "set_rng_state")


def capture_rng(device: torch.device) -> dict:
    """Capture global RNGs using only primitives and tensors for serialization."""
    algorithm, keys, position, has_gaussian, gaussian = np.random.get_state()
    return {
        "python": random.getstate(),
        "numpy": (algorithm, keys.tolist(), position, has_gaussian, gaussian),
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": torch.cuda.get_rng_state_all() if device.type == "cuda" else None,
        "torch_mps": (
            torch.mps.get_rng_state()
            if device.type == "mps" and _has_mps_rng()
            else None
        ),
    }


def restore_rng(state: dict, device: torch.device) -> None:
    """Restore global RNGs after construction, state loading, and iterator replay."""
    try:
        random.setstate(state["python"])
        algorithm, keys, position, has_gaussian, gaussian = state["numpy"]
        np.random.set_state(
            (
                algorithm,
                np.asarray(keys, dtype=np.uint32),
                position,
                has_gaussian,
                gaussian,
            )
        )
        torch.set_rng_state(state["torch_cpu"])
        if device.type == "cuda":
            cuda_states = state["torch_cuda"]
            if (
                not isinstance(cuda_states, list)
                or len(cuda_states) != torch.cuda.device_count()
            ):
                raise ValueError(
                    "CUDA RNG state count differs from the visible devices"
                )
            torch.cuda.set_rng_state_all(cuda_states)
        if device.type == "mps" and _has_mps_rng():
            torch.mps.set_rng_state(state["torch_mps"])
    except (KeyError, TypeError, ValueError, RuntimeError, OverflowError) as exc:
        raise ValueError(f"invalid checkpoint RNG state: {exc}") from exc


def restore_training_state(
    checkpoint: Checkpoint, model: Transformer, optimizer: AdamW
) -> None:
    """Restore into freshly built objects and check AdamW state before training."""
    try:
        model.load_state_dict(checkpoint.model_state, strict=True)
        expected_groups = [
            {key: value for key, value in group.items() if key != "params"}
            for group in optimizer.param_groups
        ]
        optimizer.load_state_dict(checkpoint.optimizer_state)
        for group, expected in zip(
            optimizer.param_groups, expected_groups, strict=True
        ):
            if {
                key: value for key, value in group.items() if key != "params"
            } != expected:
                raise ValueError(
                    "AdamW parameter group settings differ from the configuration"
                )
            for parameter in group["params"]:
                state = optimizer.state[parameter]
                step = state["step"]
                if step.numel() != 1 or step.item() != checkpoint.completed_step:
                    raise ValueError("AdamW step differs from the completed step")
                for key in ("exp_avg", "exp_avg_sq"):
                    if state[key].shape != parameter.shape:
                        raise ValueError(
                            f"AdamW {key} shape differs from its parameter"
                        )
    except (KeyError, TypeError, ValueError, RuntimeError, AttributeError) as exc:
        raise ValueError(f"invalid checkpoint model or optimizer state: {exc}") from exc
