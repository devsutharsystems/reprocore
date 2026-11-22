"""Set up and record a configured AdamW experiment."""

import json
import os
import platform
import random
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch
from torch.optim import AdamW
from torch.utils.data import DataLoader

from reprocore.data import create_dataloaders
from reprocore.data.dataset import create_split_dataloaders
from reprocore.data.sampling import ResumableBatches
from reprocore.data.wikitext import PreparedCorpus
from reprocore.models.transformer import Transformer

from .checkpoint import (
    Checkpoint,
    capture_rng,
    load_checkpoint,
    restore_rng,
    restore_training_state,
    save_checkpoint,
    validate_resume,
)
from .config import CHECKPOINT_SETTINGS, DeviceName, ExperimentConfig, TrainingConfig
from .metrics import StepMetrics, check_metrics_history, write_metrics
from .trainer import train


def resolve_device(requested: DeviceName) -> torch.device:
    """Select the requested device or prefer CUDA, MPS, then CPU for auto."""
    if requested == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    if requested == "cuda" and not torch.cuda.is_available():
        raise ValueError("requested device cuda is unavailable")
    if requested == "mps" and not torch.backends.mps.is_available():
        raise ValueError("requested device mps is unavailable")
    return torch.device(requested)


def run_experiment(
    config: ExperimentConfig,
    output_dir: Path,
    *,
    on_progress: Callable[[StepMetrics], None] | None = None,
    stop_after: int | None = None,
    corpus: PreparedCorpus | None = None,
) -> list[StepMetrics]:
    """Start or resume an AdamW run, returning the metrics for this session."""
    config = config.bind_corpus(corpus)
    settings = config.training
    device = resolve_device(settings.device)
    checkpoint = (
        load_checkpoint(Path(settings.resume_checkpoint))
        if settings.resume_checkpoint is not None
        else None
    )
    if checkpoint is not None:
        validate_resume(checkpoint, config, device)
    completed_step = checkpoint.completed_step if checkpoint else 0
    if stop_after is not None and (
        type(stop_after) is not int
        or not completed_step < stop_after <= settings.max_steps
    ):
        raise ValueError(
            "stop_after must exceed the completed step and be at most max_steps"
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    with _lock_run(output_dir):
        return _run_session(
            config, output_dir, device, checkpoint, stop_after, on_progress, corpus
        )


@contextmanager
def _lock_run(output_dir: Path) -> Iterator[None]:
    """Hold a process lock for the full session, including history validation."""
    with (output_dir / ".run.lock").open("ab") as lock:
        try:
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise OSError(f"cannot acquire run lock in {output_dir}: {exc}") from exc
        yield


def _runtime() -> dict:
    return {
        "python": platform.python_version(),
        "pytorch": str(torch.__version__),
        "numpy": np.__version__,
        "platform": platform.platform(),
        "torch_num_threads": torch.get_num_threads(),
        "torch_num_interop_threads": torch.get_num_interop_threads(),
        "torch_default_dtype": str(torch.get_default_dtype()),
        "torch_float32_matmul_precision": torch.get_float32_matmul_precision(),
        "torch_deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
    }


def _write_metadata(path: Path, config: ExperimentConfig, metadata: dict) -> None:
    settings = asdict(config)
    defaults = TrainingConfig()
    for name in CHECKPOINT_SETTINGS:
        if settings["training"][name] == getattr(defaults, name):
            del settings["training"][name]
    with path.open("x", encoding="utf-8") as stream:
        json.dump({"config": settings, **metadata}, stream, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


def _build_training_objects(
    config: ExperimentConfig,
    device: torch.device,
    checkpoint: Checkpoint | None,
    corpus: PreparedCorpus | None,
) -> tuple[Transformer, AdamW, ResumableBatches, DataLoader]:
    """Construct fresh training objects and apply saved state if resuming."""
    settings = config.training
    random.seed(settings.seed)
    np.random.seed(settings.seed % 2**32)
    torch.manual_seed(settings.seed)

    if corpus is None:
        train_loader, validation_loader = create_dataloaders(
            config.dataset.documents, config.data
        )
    else:
        train_loader, validation_loader = create_split_dataloaders(
            corpus.datasets["train"], corpus.datasets["validation"], config.data
        )
    model = Transformer(config.model).to(device)
    optimizer = AdamW(
        model.parameters(),
        lr=settings.learning_rate,
        weight_decay=settings.weight_decay,
        betas=settings.betas,
        eps=settings.epsilon,
    )
    batches = ResumableBatches(train_loader)
    if checkpoint is not None:
        restore_training_state(checkpoint, model, optimizer)
        batches.load_state_dict(
            checkpoint.sampler_state, completed_step=checkpoint.completed_step
        )
        try:
            validation_loader.generator.set_state(checkpoint.validation_rng)
        except (TypeError, RuntimeError) as exc:
            raise ValueError(
                f"invalid checkpoint validation loader RNG state: {exc}"
            ) from exc
        restore_rng(checkpoint.rng_state, device)
    return model, optimizer, batches, validation_loader


def _run_session(
    config: ExperimentConfig,
    output_dir: Path,
    device: torch.device,
    checkpoint: Checkpoint | None,
    stop_after: int | None,
    on_progress: Callable[[StepMetrics], None] | None,
    corpus: PreparedCorpus | None,
) -> list[StepMetrics]:
    settings = config.training
    metrics_path = output_dir / "metrics.jsonl"
    metadata_path = output_dir / "metadata.json"
    metrics_hash = sha256()
    runtime = _runtime()
    if checkpoint is not None:
        metadata_bytes = metadata_path.read_bytes()
        metadata_hash = sha256(metadata_bytes).hexdigest()
        if metadata_hash != checkpoint.metadata_sha256:
            raise ValueError("run metadata does not match the checkpoint")
        if json.loads(metadata_bytes)["runtime"] != runtime:
            raise ValueError("current runtime settings do not match the run metadata")
        for line in check_metrics_history(
            metrics_path, checkpoint.completed_step, checkpoint.elapsed_seconds
        ):
            metrics_hash.update(line)
        if metrics_hash.hexdigest() != checkpoint.metrics_sha256:
            raise ValueError("metrics history does not match the checkpoint")
    elif metrics_path.exists() or metadata_path.exists():
        raise FileExistsError(f"metrics or metadata already exist in {output_dir}")

    model, optimizer, batches, validation_loader = _build_training_objects(
        config, device, checkpoint, corpus
    )
    if checkpoint is None:
        _write_metadata(
            metadata_path,
            config,
            {
                "device": str(device),
                "optimizer": "AdamW",
                "parameter_count": sum(
                    parameter.numel() for parameter in model.parameters()
                ),
                "train_windows": len(batches.loader.dataset),
                "validation_windows": len(validation_loader.dataset),
                "runtime": runtime,
            },
        )
        metadata_hash = sha256(metadata_path.read_bytes()).hexdigest()

    checkpoint_dir = output_dir / (settings.checkpoint_dir or "checkpoints")
    interval = settings.checkpoint_interval
    end_checkpoint = stop_after or (
        settings.max_steps if settings.save_final_checkpoint else None
    )
    include_session = (
        checkpoint is not None or interval is not None or end_checkpoint is not None
    )
    mode = "a" if checkpoint is not None else "x"
    with metrics_path.open(mode, encoding="utf-8", newline="\n") as stream:

        def record(metrics: StepMetrics) -> None:
            line = write_metrics(
                stream, metrics, include_session_elapsed=include_session
            )
            metrics_hash.update(line.encode("utf-8"))
            if on_progress is not None and (
                metrics.step == 1
                or metrics.step % settings.log_interval == 0
                or metrics.validation_loss is not None
            ):
                on_progress(metrics)
            if (
                interval is not None and metrics.step % interval == 0
            ) or metrics.step == end_checkpoint:
                os.fsync(stream.fileno())
                save_checkpoint(
                    checkpoint_dir / f"step-{metrics.step:08d}.pt",
                    Checkpoint(
                        completed_step=metrics.step,
                        config=asdict(config),
                        device=str(device),
                        model_state=model.state_dict(),
                        optimizer_state=optimizer.state_dict(),
                        rng_state=capture_rng(device),
                        sampler_state=batches.state_dict(),
                        validation_rng=validation_loader.generator.get_state(),
                        elapsed_seconds=metrics.elapsed_seconds,
                        metadata_sha256=metadata_hash,
                        metrics_sha256=metrics_hash.hexdigest(),
                    ),
                )

        return train(
            model,
            optimizer,
            batches,
            validation_loader,
            settings,
            device=device,
            on_step=record,
            completed_step=checkpoint.completed_step if checkpoint else 0,
            elapsed_before=checkpoint.elapsed_seconds if checkpoint else 0.0,
            stop_after=stop_after,
        )
