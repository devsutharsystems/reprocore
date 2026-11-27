"""Restricted CPU snapshots and no-overwrite boundary manifests for Task 024."""

import errno
import io
import json
import math
import os
import pickle
import platform
import random
import tempfile
from collections.abc import Callable
from contextlib import suppress
from dataclasses import asdict, dataclass
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn

from reprocore.data.wikitext import sha256_file
from reprocore.training.checkpoint import capture_rng, restore_rng
from reprocore.training.config import TrainingConfig

from .checkpoint import CPU, same_state
from .dynamic_allocation import MatrixSpec
from .dynamic_candidates import CALIBRATION_SCHEME, STREAM_SCHEME
from .dynamic_subspace import (
    RESEARCH_REFRESH_STEPS,
    DynamicColumnIsotropicProjectedAdamW,
    _is_digest,
    _json_record,
    _steps,
)
from .fixed_subspace import adamw_options

FORMAT = "reprocore.dynamic_allocation.v1"
MANIFEST_FORMAT = "reprocore.dynamic_boundary.v1"
RESEARCH_EVALUATION_STEPS = (0, 20, 40, 60, 80)


def _json_bytes(value):
    return json.dumps(
        value, allow_nan=False, sort_keys=True, separators=(",", ":")
    ).encode()


def record_sha256(value) -> str:
    """Hash canonical JSON metadata, independent of whitespace and timings."""
    return sha256(_json_bytes(value)).hexdigest()


def runtime_identity() -> dict:
    return {
        "python": platform.python_version(),
        "python_implementation": platform.python_implementation(),
        "torch": str(torch.__version__),
        "numpy": np.__version__,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "torch_build_sha256": sha256(torch.__config__.show().encode()).hexdigest(),
        "threads": torch.get_num_threads(),
        "interop_threads": torch.get_num_interop_threads(),
        "deterministic": torch.are_deterministic_algorithms_enabled(),
        "deterministic_warn_only": torch.is_deterministic_algorithms_warn_only_enabled(),
        "mkldnn": torch.backends.mkldnn.enabled,
        "default_dtype": str(torch.get_default_dtype()),
        "matmul_precision": torch.get_float32_matmul_precision(),
        "cpu_capability": torch.backends.cpu.get_cpu_capability(),
    }


@dataclass(frozen=True)
class RunSpec:
    """Expected configuration and caller-provided frozen input provenance.

    Provenance requires a run ID, protocol and code hashes, a nonempty mapping
    of named input hashes, and the local stream configuration. Extra JSON
    fields can identify an arm, seed, warm start and corpus manifests.
    """

    settings: TrainingConfig
    matrices: tuple[MatrixSpec, ...]
    budget_bytes: int
    tail_scale: float
    provenance: dict
    refresh_steps: tuple[int, ...] = RESEARCH_REFRESH_STEPS
    evaluation_steps: tuple[int, ...] = RESEARCH_EVALUATION_STEPS
    dense: bool = True
    validation_generator: bool = False

    def __post_init__(self):
        refresh = _steps(self.refresh_steps, minimum=1)
        evaluations = _steps(self.evaluation_steps, minimum=0)
        if (
            not evaluations
            or evaluations[0] != 0
            or evaluations[-1] != self.settings.max_steps
            or (refresh and refresh[-1] >= self.settings.max_steps)
            or type(self.dense) is not bool
            or type(self.validation_generator) is not bool
        ):
            raise ValueError("invalid dynamic run schedule or policy")
        if (
            type(self.budget_bytes) is not int
            or self.budget_bytes <= 0
            or type(self.tail_scale) not in (int, float)
            or not math.isfinite(self.tail_scale)
            or self.tail_scale < 0
            or self.settings.device not in {"cpu", "auto"}
        ):
            raise ValueError("invalid dynamic CPU settings")
        provenance = _json_record(self.provenance)
        if (
            type(provenance) is not dict
            or not {
                "run_id",
                "protocol_sha256",
                "code_sha256",
                "input_sha256",
                "streams",
            }
            <= provenance.keys()
            or type(provenance["run_id"]) is not str
            or not provenance["run_id"]
            or not all(
                _is_digest(provenance[key])
                for key in ("protocol_sha256", "code_sha256")
            )
            or type(provenance["input_sha256"]) is not dict
            or not provenance["input_sha256"]
            or not all(
                _is_digest(digest) for digest in provenance["input_sha256"].values()
            )
            or type(provenance["streams"]) is not dict
            or not provenance["streams"]
        ):
            raise ValueError(
                "dynamic run requires explicit frozen input and stream provenance"
            )
        object.__setattr__(self, "refresh_steps", refresh)
        object.__setattr__(self, "evaluation_steps", evaluations)
        object.__setattr__(
            self, "matrices", tuple(sorted(self.matrices, key=lambda spec: spec.name))
        )
        object.__setattr__(self, "provenance", provenance)

    def optimizer(self, model, bases):
        return DynamicColumnIsotropicProjectedAdamW(
            model,
            self.matrices,
            bases,
            self.settings,
            budget_bytes=self.budget_bytes,
            tail_scale=self.tail_scale,
            refresh_steps=self.refresh_steps,
        )

    def identity(self, model):
        return {
            "provenance": _json_record(self.provenance),
            "runtime": runtime_identity(),
            "model_type": f"{type(model).__module__}.{type(model).__qualname__}",
            "model_config": asdict(model.config),
            "training": asdict(self.settings),
            "matrices": tuple(asdict(matrix) for matrix in self.matrices),
            "budget_bytes": self.budget_bytes,
            "tail_scale": float(self.tail_scale),
            "refresh_steps": self.refresh_steps,
            "evaluation_steps": self.evaluation_steps,
            "dense": self.dense,
            "validation_generator": self.validation_generator,
            "calibration_scheme": CALIBRATION_SCHEME,
            "key_scheme": STREAM_SCHEME,
            "moment_policy": "reset_both_on_changed_basis_bytes.v1",
        }


@dataclass(frozen=True)
class Recovered:
    model: nn.Module
    optimizer: DynamicColumnIsotropicProjectedAdamW
    metrics: tuple[dict, ...]
    validation_generator: torch.Generator | None

    @property
    def completed_updates(self) -> int:
        return self.optimizer.completed_updates


def _aliases(items):
    seen = {}
    return {name: seen.setdefault(id(value), name) for name, value in items}


def _named_buffers(model):
    return dict(model.named_buffers(remove_duplicate=False))


def _model_signature(model):
    parameters = dict(model.named_parameters(remove_duplicate=False))
    buffers = _named_buffers(model)
    return {
        "parameter_aliases": _aliases(parameters.items()),
        "buffer_aliases": _aliases(buffers.items()),
        "trainable_names": tuple(
            name for name, p in parameters.items() if p.requires_grad
        ),
    }


def _tensor_bytes(tensor):
    return tensor.detach().contiguous().reshape(-1).view(torch.uint8)


def _validate_model_tensors(saved, expected, aliases):
    if type(saved) is not dict or saved.keys() != expected.keys():
        raise ValueError("model tensor names differ")
    for name, reference in expected.items():
        tensor = saved[name]
        if (
            not isinstance(tensor, Tensor)
            or tensor.device.type != "cpu"
            or tensor.layout != torch.strided
            or tensor.shape != reference.shape
            or tensor.dtype != reference.dtype
            or tensor.requires_grad
            or not torch.isfinite(tensor).all()
        ):
            raise ValueError(f"invalid model tensor {name}")
    for name, canonical in aliases.items():
        if (
            name != canonical
            and name in saved
            and canonical in saved
            and not torch.equal(
                _tensor_bytes(saved[name]), _tensor_bytes(saved[canonical])
            )
        ):
            raise ValueError(f"inconsistent tied model tensor {name}")


def _model_payload(model):
    values = dict(model.state_dict())
    buffers = {name: tensor.detach() for name, tensor in _named_buffers(model).items()}
    signature = _model_signature(model)
    _validate_model_tensors(values, values, signature["parameter_aliases"])
    _validate_model_tensors(buffers, buffers, signature["buffer_aliases"])
    return {
        "state": values,
        "buffers": buffers,
        "signature": signature,
        "modes": {name: module.training for name, module in model.named_modules()},
    }


@torch.no_grad()
def _restore_model(model, saved):
    if type(saved) is not dict or saved.keys() != {
        "state",
        "buffers",
        "signature",
        "modes",
    }:
        raise ValueError("invalid dynamic model schema")
    signature = _model_signature(model)
    if not same_state(signature, saved["signature"]):
        raise ValueError("model parameter partition or tied aliases differ")
    buffers = _named_buffers(model)
    _validate_model_tensors(
        saved["state"], dict(model.state_dict()), signature["parameter_aliases"]
    )
    _validate_model_tensors(saved["buffers"], buffers, signature["buffer_aliases"])
    for name in buffers.keys() & saved["state"].keys():
        if not torch.equal(
            _tensor_bytes(saved["state"][name]), _tensor_bytes(saved["buffers"][name])
        ):
            raise ValueError(f"inconsistent saved model buffer {name}")
    modes = saved["modes"]
    modules = dict(model.named_modules())
    if modes.keys() != modules.keys() or any(
        type(mode) is not bool for mode in modes.values()
    ):
        raise ValueError("invalid saved module modes")
    model.load_state_dict(saved["state"], strict=True)
    for name, buffer in buffers.items():
        buffer.copy_(saved["buffers"][name])
    for name, module in modules.items():
        module.training = modes[name]


def _cpu_generator(state):
    if (
        not isinstance(state, Tensor)
        or state.device.type != "cpu"
        or state.layout != torch.strided
        or state.dtype != torch.uint8
        or state.ndim != 1
        or not state.is_contiguous()
    ):
        raise ValueError("invalid CPU generator state")
    generator = torch.Generator(device=CPU)
    generator.set_state(state)
    if not torch.equal(generator.get_state(), state):
        raise ValueError("incompatible CPU generator state encoding")
    return generator


def _validate_rng(state):
    if (
        type(state) is not dict
        or state.keys() != {"python", "numpy", "torch_cpu", "torch_cuda", "torch_mps"}
        or state["torch_cuda"] is not None
        or state["torch_mps"] is not None
    ):
        raise ValueError("invalid CPU RNG schema")
    py_version, py_keys, py_gaussian = state["python"]
    if (
        type(state["python"]) is not tuple
        or type(py_version) is not int
        or py_version != random.Random.VERSION
        or type(py_keys) is not tuple
        or len(py_keys) != 625
        or not all(type(n) is int and 0 <= n < 2**32 for n in py_keys)
        or not 0 <= py_keys[-1] <= 624
        or not any(py_keys[:-1])
        or (
            py_gaussian is not None
            and (type(py_gaussian) is not float or not math.isfinite(py_gaussian))
        )
    ):
        raise ValueError("invalid Python RNG state")
    random.Random(0).setstate(state["python"])
    algorithm, keys, position, has_gaussian, gaussian = state["numpy"]
    if (
        type(state["numpy"]) is not tuple
        or algorithm != "MT19937"
        or type(keys) is not list
        or len(keys) != 624
        or not all(type(key) is int and 0 <= key < 2**32 for key in keys)
        or not any(keys)
        or type(position) is not int
        or not 0 <= position <= 624
        or type(has_gaussian) is not int
        or has_gaussian not in (0, 1)
        or type(gaussian) is not float
        or not math.isfinite(gaussian)
    ):
        raise ValueError("invalid NumPy RNG state")
    np.random.RandomState(0).set_state(
        (algorithm, np.asarray(keys, dtype=np.uint32), position, has_gaussian, gaussian)
    )
    _cpu_generator(state["torch_cpu"])


def _progress(spec, optimizer, metrics):
    step = optimizer.completed_updates
    if not 0 <= step <= spec.settings.max_steps:
        raise ValueError("completed step exceeds frozen horizon")
    evaluated = tuple(
        boundary for boundary in spec.evaluation_steps if boundary <= step
    )
    if type(metrics) is not tuple or len(metrics) != step + 1:
        raise ValueError(
            "metrics prefix must cover steps zero through completed update"
        )
    for index, row in enumerate(metrics):
        if (
            type(row) is not dict
            or row.keys()
            != {
                "step",
                "train_loss",
                "gradient_norm",
                "validation_loss",
                "validation_perplexity",
            }
            or type(row["step"]) is not int
            or row["step"] != index
        ):
            raise ValueError("invalid metrics prefix row")
        expected = {
            "train_loss": index > 0,
            "gradient_norm": index > 0 and spec.settings.grad_clip_norm is not None,
            "validation_loss": index in evaluated,
            "validation_perplexity": index in evaluated,
        }
        for key, present in expected.items():
            value = row[key]
            if (
                present
                and (type(value) is not float or not math.isfinite(value) or value < 0)
            ) or (not present and value is not None):
                raise ValueError(f"invalid metrics prefix field {key}")
        if index in evaluated and row["validation_perplexity"] != math.exp(
            row["validation_loss"]
        ):
            raise ValueError("inconsistent validation metrics")
    return {
        "completed_updates": step,
        "next_batch_index": step,
        "refresh_cursor": optimizer.refresh_cursor,
        "last_evaluated_step": evaluated[-1],
        "metrics_sha256": record_sha256(metrics),
    }


def _sync_directory(directory):
    fd = os.open(directory, os.O_RDONLY)
    try:
        try:
            os.fsync(fd)
        except OSError as exc:
            if exc.errno not in {errno.EINVAL, errno.ENOTSUP, errno.EBADF}:
                raise
    finally:
        os.close(fd)


def _atomic_publish(path, write):
    """Flush, verify and link a new file. Keep failed temporaries for audit."""
    with tempfile.NamedTemporaryFile(
        dir=path.parent, prefix=f".{path.name}-", delete=False
    ) as stream:
        temporary = Path(stream.name)
        write(stream)
        stream.flush()
        os.fsync(stream.fileno())
    digest = sha256_file(temporary)
    os.link(temporary, path)
    if sha256_file(path) != digest:
        raise ValueError(f"published file digest differs for {path.name}")
    _sync_directory(path.parent)
    with suppress(OSError):
        temporary.unlink()
    return digest


def _checkpoint_directory(directory):
    directory = Path(directory)
    missing = []
    parent = directory
    while not parent.exists():
        missing.append(parent)
        parent = parent.parent
    directory.mkdir(parents=True, exist_ok=True)
    for created in reversed(missing):
        _sync_directory(created.parent)
    return directory


def _publish_manifest(path, entry):
    return _atomic_publish(path, lambda stream: stream.write(_json_bytes(entry)))


def publish_checkpoint(
    directory, spec, model, optimizer, metrics, validation_generator=None
):
    """Publish a checkpoint and then its immutable commit entry."""
    optimizer.validate_boundary(dense=spec.dense)
    progress = _progress(spec, optimizer, metrics)
    step = progress["completed_updates"]
    directory = _checkpoint_directory(directory)
    path = directory / f"step-{step:08d}.pt"
    manifest = path.with_suffix(".json")
    if path.exists() or manifest.exists():
        raise FileExistsError(f"checkpoint or manifest already exists for step {step}")
    if (validation_generator is not None) != spec.validation_generator:
        raise ValueError("validation generator does not match frozen policy")
    parameters = {name: p for name, p in model.named_parameters() if p.requires_grad}
    owned_parameters = optimizer.model_parameters
    if parameters.keys() != owned_parameters.keys() or any(
        p is not owned_parameters[name] for name, p in parameters.items()
    ):
        raise ValueError("optimizer does not own the supplied model partition")
    identity = spec.identity(model)
    state = optimizer.state_dict()
    if (
        not same_state(state["matrices"], identity["matrices"])
        or state["budget_bytes"] != spec.budget_bytes
        or state["tail_scale"] != spec.tail_scale
        or state["refresh_steps"] != spec.refresh_steps
        or not same_state(state["options"], adamw_options(spec.settings))
    ):
        raise ValueError("optimizer configuration differs from frozen run")
    validation_rng = (
        validation_generator.get_state() if validation_generator is not None else None
    )
    rng = capture_rng(CPU)
    _validate_rng(rng)
    if validation_rng is not None:
        _cpu_generator(validation_rng)
    payload = {
        "format": FORMAT,
        "identity": identity,
        "model": _model_payload(model),
        "optimizer": state,
        "progress": progress,
        "metrics": metrics,
        "rng": rng,
        "validation_rng": validation_rng,
    }
    digest = _atomic_publish(path, lambda stream: torch.save(payload, stream))
    entry = {
        "format": MANIFEST_FORMAT,
        "checkpoint": path.name,
        "sha256": digest,
        "step": step,
        "metrics_sha256": progress["metrics_sha256"],
    }
    _publish_manifest(manifest, entry)
    return manifest


def latest_manifest(directory) -> Path:
    """Find the latest published commit entry, ignoring uncommitted snapshots."""
    paths = [
        path
        for path in Path(directory).glob("step-*.json")
        if path.stem.removeprefix("step-").isascii()
        and path.stem.removeprefix("step-").isdigit()
    ]
    if not paths:
        raise FileNotFoundError("no sealed dynamic checkpoint")
    return max(paths, key=lambda path: int(path.stem.removeprefix("step-")))


def _read_manifest(manifest):
    value = json.loads(manifest.read_bytes())
    if (
        type(value) is not dict
        or value.keys() != {"format", "checkpoint", "sha256", "step", "metrics_sha256"}
        or value["format"] != MANIFEST_FORMAT
        or type(value["step"]) is not int
        or value["step"] < 0
        or manifest.name != f"step-{value['step']:08d}.json"
        or value["checkpoint"] != manifest.with_suffix(".pt").name
        or not _is_digest(value["sha256"])
        or not _is_digest(value["metrics_sha256"])
    ):
        raise ValueError("invalid dynamic checkpoint manifest")
    return value


def restore_checkpoint(
    manifest, spec: RunSpec, model_factory: Callable[[], nn.Module]
) -> Recovered:
    """Validate into privately constructed objects and commit global RNG last."""
    prior_rng = capture_rng(CPU)
    try:
        manifest = Path(manifest)
        entry = _read_manifest(manifest)
        path = manifest.with_name(entry["checkpoint"])
        data = path.read_bytes()
        if sha256(data).hexdigest() != entry["sha256"]:
            raise ValueError("dynamic checkpoint SHA-256 mismatch")
        saved = torch.load(io.BytesIO(data), map_location=CPU, weights_only=True)
        if sha256_file(path) != entry["sha256"] or _read_manifest(manifest) != entry:
            raise ValueError("dynamic checkpoint or manifest changed during load")
        if (
            type(saved) is not dict
            or saved.keys()
            != {
                "format",
                "identity",
                "model",
                "optimizer",
                "progress",
                "metrics",
                "rng",
                "validation_rng",
            }
            or saved["format"] != FORMAT
        ):
            raise ValueError("unsupported dynamic checkpoint schema")
        _validate_rng(saved["rng"])
        if (saved["validation_rng"] is not None) != spec.validation_generator:
            raise ValueError("missing or unexpected validation generator state")
        generator = (
            _cpu_generator(saved["validation_rng"])
            if spec.validation_generator
            else None
        )
        model = model_factory()
        if not same_state(spec.identity(model), saved["identity"]):
            raise ValueError(
                "dynamic checkpoint model, provenance, configuration or runtime differs"
            )
        _restore_model(model, saved["model"])
        state = saved["optimizer"]
        bases = {name: row["basis"] for name, row in state["selected"].items()}
        optimizer = spec.optimizer(model, bases)
        optimizer.load_state_dict(state)
        optimizer.validate_boundary(dense=spec.dense)
        metrics = saved["metrics"]
        progress = _progress(spec, optimizer, metrics)
        if (
            not same_state(saved["progress"], progress)
            or entry["step"] != progress["completed_updates"]
            or entry["metrics_sha256"] != progress["metrics_sha256"]
        ):
            raise ValueError(
                "checkpoint cursor or metrics prefix differs from the sealed boundary"
            )
        optimizer.zero_grad()
        recovered = Recovered(model, optimizer, metrics, generator)
        restore_rng(saved["rng"], CPU)
        return recovered
    except (
        RuntimeError,
        TypeError,
        KeyError,
        EOFError,
        AttributeError,
        IndexError,
        OverflowError,
        pickle.UnpicklingError,
    ) as exc:
        restore_rng(prior_rng, CPU)
        raise ValueError(f"invalid dynamic checkpoint: {exc}") from exc
    except BaseException:
        restore_rng(prior_rng, CPU)
        raise
