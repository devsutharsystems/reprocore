"""Atomic CPU snapshots for the fixed-plan optimizer pilot."""

import os
import tempfile
from hashlib import sha256
from pathlib import Path

import torch
from torch import Tensor
from torch.optim import AdamW

from reprocore.data.wikitext import sha256_file
from reprocore.training.checkpoint import capture_rng, restore_rng

from .fixed_subspace import FixedSubspaceAdamW, restore_adamw

CPU = torch.device("cpu")
FORMAT = "reprocore.fixed_subspace_pilot.v1"


def tensor_sha256(value: Tensor) -> str:
    """Hash contiguous CPU tensor values in native byte order."""
    return sha256(value.detach().contiguous().numpy().tobytes()).hexdigest()


def model_hashes(model) -> dict[str, str]:
    return {name: tensor_sha256(value) for name, value in model.state_dict().items()}


def save_snapshot(path: Path, arm, identity: dict, completed_step: int) -> str:
    """Publish a snapshot without replacing an existing checkpoint."""
    payload = {
        "format": FORMAT,
        "identity": identity,
        "completed_step": completed_step,
        "parameter_names": tuple(arm.parameters),
        "model": arm.model.state_dict(),
        "optimizer": arm.optimizer.state_dict(),
        "rng": capture_rng(CPU),
    }
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".checkpoint-") as stream:
        torch.save(payload, stream)
        stream.flush()
        os.fsync(stream.fileno())
        os.link(stream.name, path)
    return sha256_file(path)


def restore_snapshot(
    path: Path,
    arm,
    identity: dict,
    expected_sha256: str,
    *,
    max_steps: int,
    restore_optimizer=None,
) -> int:
    """Restore into a fresh arm with the same frozen settings and named partition."""
    if sha256_file(path) != expected_sha256:
        raise ValueError("pilot checkpoint SHA-256 mismatch")
    saved = torch.load(path, map_location=CPU, weights_only=True)
    if sha256_file(path) != expected_sha256:
        raise ValueError("pilot checkpoint changed during load")
    if (
        saved["format"] != FORMAT
        or saved["identity"] != identity
        or saved["parameter_names"] != tuple(arm.parameters)
    ):
        raise ValueError("pilot checkpoint format or run identity differs")
    step = saved["completed_step"]
    if type(step) is not int or not 0 <= step <= max_steps:
        raise ValueError("invalid pilot checkpoint step")

    expected_model = arm.model.state_dict()
    if expected_model.keys() != saved["model"].keys() or any(
        value.shape != expected_model[name].shape
        or value.dtype != expected_model[name].dtype
        or not torch.isfinite(value).all()
        for name, value in saved["model"].items()
    ):
        raise ValueError("invalid pilot model tensor")
    # A tied parameter appears under multiple names in a model state dict.
    canonical = {}
    for name, p in arm.model.named_parameters(remove_duplicate=False):
        first = canonical.setdefault(id(p), name)
        if first != name and not torch.equal(
            saved["model"][first], saved["model"][name]
        ):
            raise ValueError(f"inconsistent tied model parameter {name}")

    if restore_optimizer is None:
        _restore_optimizer(arm, saved["optimizer"], step)
    else:
        restore_optimizer(saved["optimizer"], step)
    arm.model.load_state_dict(saved["model"], strict=True)
    arm.optimizer.zero_grad(set_to_none=True)
    restore_rng(saved["rng"], CPU)
    return step


def _restore_optimizer(arm, optimizer, step):
    if isinstance(arm.optimizer, FixedSubspaceAdamW):
        groups = (optimizer["selected"], (optimizer["common"] or {}).get("state", {}))
    elif isinstance(arm.optimizer, AdamW):
        groups = (optimizer["state"],)
    else:
        raise TypeError("unsupported pilot optimizer")
    if any(state["step"].item() > step for group in groups for state in group.values()):
        raise ValueError("optimizer step exceeds the completed pilot step")

    if isinstance(arm.optimizer, FixedSubspaceAdamW):
        arm.optimizer.load_state_dict(optimizer)
    else:
        restore_adamw(arm.optimizer, arm.parameters, optimizer)


def same_state(a, b) -> bool:
    """Compare checkpointable values exactly, including the tensor dtype."""
    if type(a) is not type(b):
        return False
    if isinstance(a, Tensor):
        return a.dtype == b.dtype and a.shape == b.shape and torch.equal(a, b)
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(same_state(a[key], b[key]) for key in a)
    if isinstance(a, (tuple, list)):
        return len(a) == len(b) and all(
            same_state(x, y) for x, y in zip(a, b, strict=True)
        )
    return a == b
