"""Set up and record a configured AdamW experiment."""

import json
import platform
import random
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from reprocore.data import create_dataloaders
from reprocore.models.transformer import Transformer

from .config import DeviceName, ExperimentConfig
from .metrics import StepMetrics, write_metrics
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
) -> list[StepMetrics]:
    """Build and train a model, recording the resolved config and step metrics."""
    settings = config.training
    device = resolve_device(settings.device)
    random.seed(settings.seed)
    np.random.seed(settings.seed % 2**32)
    torch.manual_seed(settings.seed)

    train_loader, validation_loader = create_dataloaders(
        config.dataset.documents, config.data
    )
    model = Transformer(config.model).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=settings.learning_rate,
        weight_decay=settings.weight_decay,
        betas=settings.betas,
        eps=settings.epsilon,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = output_dir / "metrics.jsonl"
    if metrics_path.exists():
        raise FileExistsError(f"metrics already exist at {metrics_path}")
    metadata = {
        "config": asdict(config),
        "device": str(device),
        "optimizer": "AdamW",
        "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
        "train_windows": len(train_loader.dataset),
        "validation_windows": len(validation_loader.dataset),
        "runtime": {
            "python": platform.python_version(),
            "pytorch": torch.__version__,
            "platform": platform.platform(),
            "torch_num_threads": torch.get_num_threads(),
            "torch_num_interop_threads": torch.get_num_interop_threads(),
        },
    }
    with (output_dir / "metadata.json").open("x", encoding="utf-8") as stream:
        json.dump(metadata, stream, indent=2, allow_nan=False)
        stream.write("\n")

    with metrics_path.open("x", encoding="utf-8") as stream:

        def record(metrics: StepMetrics) -> None:
            write_metrics(stream, metrics)
            if on_progress is not None and (
                metrics.step == 1
                or metrics.step % settings.log_interval == 0
                or metrics.validation_loss is not None
            ):
                on_progress(metrics)

        return train(
            model,
            optimizer,
            train_loader,
            validation_loader,
            settings,
            device=device,
            on_step=record,
        )
