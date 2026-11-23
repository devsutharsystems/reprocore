"""Run fixed-state gradient comparisons on a deterministic dataset view."""

import json
import os
import platform
import random
import tempfile
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import mean

import torch
from torch.utils.data import Dataset

from reprocore.data import NextTokenDataset, split_documents
from reprocore.models.transformer import Transformer
from reprocore.training.checkpoint import Checkpoint, load_checkpoint
from reprocore.training.config import DatasetSource, ExperimentConfig

from .gradients import Batch, extract_gradients, projection_weights
from .null_model import RandomSubspaceNull, estimate_null
from .principal_angles import compare_subspaces
from .subspace import GradientSubspace, decompose_gradient_ranks


@dataclass(frozen=True)
class AnalysisSettings:
    """Batch sizes, candidate ranks, and dedicated RNG seeds for analysis."""

    batch_size: int
    ranks: tuple[int, ...] = (2,)
    pair_count: int = 4
    sampling_seed: int = 0
    null_seed: int = 1
    null_draws: int = 512

    def __post_init__(self) -> None:
        _validate_sampling(self.batch_size, self.pair_count, self.sampling_seed)
        _validate_seed("null_seed", self.null_seed)
        if type(self.null_draws) is not int or self.null_draws < 2:
            raise ValueError("null_draws must be an integer of at least 2")
        if not self.ranks or any(
            type(rank) is not int or rank < 1 for rank in self.ranks
        ):
            raise ValueError("ranks must be positive integers")
        if len(set(self.ranks)) != len(self.ranks):
            raise ValueError("ranks must be unique")


def _validate_seed(name: str, seed: int) -> None:
    if type(seed) is not int or not 0 <= seed < 2**64:
        raise ValueError(f"{name} must be an integer in [0, 2**64)")


def _validate_sampling(batch_size: int, pair_count: int, seed: int) -> None:
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")
    if type(pair_count) is not int or pair_count < 1:
        raise ValueError("pair_count must be a positive integer")
    _validate_seed("sampling_seed", seed)


def sample_minibatch_pairs(
    window_count: int, *, batch_size: int, pair_count: int, seed: int
) -> list[tuple[list[int], list[int]]]:
    """Draw fresh uniform pairs, without replacement within each pair.

    Pairs are sampled independently conditional on the fixed dataset. Windows
    may recur across pairs. Disjoint indices do not imply independent batches:
    adjacent windows share a boundary token and documents may repeat content.
    """
    _validate_sampling(batch_size, pair_count, seed)
    if type(window_count) is not int or window_count < 2 * batch_size:
        raise ValueError(
            f"disjoint minibatches require at least {2 * batch_size} windows, "
            f"got {window_count}"
        )
    rng = random.Random(seed)
    pairs = []
    for _ in range(pair_count):
        indices = rng.sample(range(window_count), 2 * batch_size)
        pairs.append((indices[:batch_size], indices[batch_size:]))
    return pairs


def _batch(dataset: Dataset, indices: Sequence[int]) -> Batch:
    inputs, targets = zip(*(dataset[index] for index in indices), strict=True)
    return torch.stack(inputs), torch.stack(targets)


def _dataset_provenance(config: ExperimentConfig) -> dict:
    return {
        **asdict(config.dataset),
        "tokenizer": config.tokenizer,
        "split_seed": config.data.seed,
        "validation_ratio": config.data.validation_ratio,
        "context_length": config.data.context_length,
    }


def _load_model(
    config: ExperimentConfig,
    checkpoint_path: Path | None,
    *,
    checkpoint: Checkpoint | None = None,
) -> tuple[Transformer, dict]:
    if torch.get_default_dtype() != torch.float32:
        raise ValueError(
            "model construction requires the default floating dtype to be FP32"
        )
    with torch.random.fork_rng(devices=[]), torch.device("cpu"):
        torch.random.default_generator.manual_seed(config.training.seed)
        model = Transformer(config.model)
    if checkpoint_path is None:
        return model, {
            "source": "fresh_initialization",
            "initialization_seed": config.training.seed,
        }

    if checkpoint is None:
        checkpoint = load_checkpoint(checkpoint_path)
    try:
        saved = ExperimentConfig.from_mapping(checkpoint.config)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"invalid checkpoint configuration: {exc}") from exc
    if saved.model != config.model:
        raise ValueError("checkpoint model configuration is incompatible")
    saved_data = _dataset_provenance(saved)
    analysis_data = _dataset_provenance(config)
    fields = [
        ("tokenizer", "tokenizer"),
        ("source", "dataset.source"),
        ("split_seed", "data.seed (split seed)"),
        ("validation_ratio", "data.validation_ratio"),
        ("context_length", "data.context_length"),
    ]
    if isinstance(config.dataset, DatasetSource):
        fields.insert(2, ("documents", "dataset.documents (ordered)"))
    else:
        if config.dataset.corpus_fingerprint is None:
            raise ValueError("checkpoint analysis requires a bound corpus fingerprint")
        fields.extend(
            (field, f"dataset.{field}")
            for field in (
                "revision",
                "max_documents_per_split",
                "max_bytes_per_document",
                "corpus_fingerprint",
            )
        )
    for field, setting in fields:
        if saved_data[field] != analysis_data[field]:
            raise ValueError(
                f"checkpoint {setting} does not match the analysis configuration"
            )
    for name, value in checkpoint.model_state.items():
        if not isinstance(value, torch.Tensor) or value.dtype != torch.float32:
            raise ValueError(f"checkpoint model tensor {name} must use FP32")
    try:
        model.load_state_dict(checkpoint.model_state, strict=True)
    except RuntimeError as exc:
        raise ValueError(f"invalid checkpoint model state: {exc}") from exc
    return model, {
        "source": "training_checkpoint",
        "checkpoint_path": str(checkpoint_path),
        "completed_step": checkpoint.completed_step,
        "training_device": checkpoint.device,
        "initialization_seed": saved.training.seed,
        "checkpoint_training_data": {
            **saved_data,
            "batch_size": saved.data.batch_size,
        },
    }


def _rank_record(subspace: GradientSubspace) -> dict:
    return {
        "effective_rank": subspace.effective_rank,
        "captured_energy": subspace.captured_energy,
        "near_tied_cutoff": subspace.near_tied_cutoff,
    }


def _compare_parameter(
    gradient_a: torch.Tensor,
    gradient_b: torch.Tensor,
    ranks: tuple[int, ...],
    null_draws: int,
    generator: torch.Generator,
    nulls: dict[str, RandomSubspaceNull],
) -> dict:
    subspaces_a = decompose_gradient_ranks(gradient_a, ranks)
    subspaces_b = decompose_gradient_ranks(gradient_b, ranks)
    ambient_dimension = gradient_a.size(0)
    by_rank = {}
    for rank in ranks:
        a, b = subspaces_a[rank], subspaces_b[rank]
        entry = {"batch_a": _rank_record(a), "batch_b": _rank_record(b)}
        smaller, larger = sorted((a.effective_rank, b.effective_rank))
        if smaller == 0:
            entry.update(comparison=None, status="no_resolved_subspace")
        else:
            null_key = f"{ambient_dimension}:{smaller}:{larger}"
            if null_key not in nulls:
                nulls[null_key] = estimate_null(
                    ambient_dimension,
                    smaller,
                    larger,
                    draws=null_draws,
                    generator=generator,
                )
            angles = compare_subspaces(a.basis, b.basis)
            null = nulls[null_key]
            entry.update(
                status="compared",
                comparison={
                    **asdict(angles),
                    "null_key": null_key,
                    "null_normalized_mean": null.mean / smaller,
                    "null_upper_tail_probability": null.upper_tail_probability(
                        angles.squared_overlap
                    ),
                },
            )
        by_rank[str(rank)] = entry
    a, b = subspaces_a[ranks[0]], subspaces_b[ranks[0]]
    return {
        "gradient_shape": list(gradient_a.shape),
        "batch_a": {
            "singular_values": a.singular_values,
            "numerical_rank": a.numerical_rank,
        },
        "batch_b": {
            "singular_values": b.singular_values,
            "numerical_rank": b.numerical_rank,
        },
        "by_rank": by_rank,
    }


def _aggregate(
    pairs: list[dict], shapes: dict[str, list[int]], ranks: tuple[int, ...]
) -> dict:
    summary = {}
    for name, shape in shapes.items():
        by_rank = {}
        for rank in map(str, ranks):
            rows = [pair["parameters"][name]["by_rank"][rank] for pair in pairs]
            comparisons = [
                row["comparison"] for row in rows if row["comparison"] is not None
            ]
            energies = [
                row[side]["captured_energy"]
                for row in rows
                for side in ("batch_a", "batch_b")
                if row[side]["captured_energy"] is not None
            ]
            by_rank[rank] = {
                "pair_count": len(rows),
                "compared_pair_count": len(comparisons),
                "mean_squared_overlap": mean(
                    row["squared_overlap"] for row in comparisons
                )
                if comparisons
                else None,
                "mean_normalized_overlap": mean(
                    row["normalized_overlap"] for row in comparisons
                )
                if comparisons
                else None,
                "mean_null_normalized_overlap": mean(
                    row["null_normalized_mean"] for row in comparisons
                )
                if comparisons
                else None,
                "mean_captured_energy": mean(energies) if energies else None,
                "captured_energy_count": len(energies),
            }
        summary[name] = {"gradient_shape": shape, "by_rank": by_rank}
    return summary


def measure_pairs(
    model: Transformer,
    dataset: Dataset,
    sampled: Sequence[tuple[Sequence[int], Sequence[int]]],
    settings: AnalysisSettings,
    generator: torch.Generator,
    nulls: dict[str, RandomSubspaceNull],
) -> tuple[list[dict], dict[str, list[int]]]:
    """Measure a fixed plan at one model state using the shared SVD and null code."""
    weights = projection_weights(model)
    max_rank = max(settings.ranks)
    for name, weight in weights.items():
        if max_rank > min(weight.shape):
            raise ValueError(
                f"candidate rank {max_rank} exceeds min(shape) for {name}: {tuple(weight.shape)}"
            )
    shapes = {name: list(weight.shape) for name, weight in weights.items()}
    pairs = []
    for pair_id, (indices_a, indices_b) in enumerate(sampled, start=1):
        gradients_a = extract_gradients(model, _batch(dataset, indices_a))
        gradients_b = extract_gradients(model, _batch(dataset, indices_b))
        pairs.append(
            {
                "pair": pair_id,
                "indices_a": list(indices_a),
                "indices_b": list(indices_b),
                "parameters": {
                    name: _compare_parameter(
                        gradients_a[name],
                        gradients_b[name],
                        settings.ranks,
                        settings.null_draws,
                        generator,
                        nulls,
                    )
                    for name in weights
                },
            }
        )
    return pairs, shapes


def analysis_runtime() -> dict:
    return {
        "device": "cpu",
        "dtype": "float32",
        "python": platform.python_version(),
        "pytorch": str(torch.__version__),
        "platform": platform.platform(),
        "torch_num_threads": torch.get_num_threads(),
        "torch_num_interop_threads": torch.get_num_interop_threads(),
        "torch_float32_matmul_precision": torch.get_float32_matmul_precision(),
        "torch_deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
    }


def run_analysis(
    config: ExperimentConfig,
    settings: AnalysisSettings,
    *,
    checkpoint_path: Path | None = None,
) -> dict:
    """Analyze a fresh or checkpointed FP32 model on CPU with no training iterator."""
    if not isinstance(config.dataset, DatasetSource):
        raise TypeError("use the WikiText-2 pilot runner for document-aware analysis")
    model, model_source = _load_model(config, checkpoint_path)
    train_documents, _ = split_documents(
        config.dataset.documents,
        validation_ratio=config.data.validation_ratio,
        seed=config.data.seed,
    )
    dataset = NextTokenDataset(train_documents, config.data.context_length)
    sampled = sample_minibatch_pairs(
        len(dataset),
        batch_size=settings.batch_size,
        pair_count=settings.pair_count,
        seed=settings.sampling_seed,
    )
    generator = torch.Generator(device="cpu").manual_seed(settings.null_seed)
    nulls: dict[str, RandomSubspaceNull] = {}
    pairs, shapes = measure_pairs(model, dataset, sampled, settings, generator, nulls)
    for pair in pairs:
        set_b = set(pair["indices_b"])
        pair["shared_boundary_token_positions"] = sum(
            (index - 1 in set_b) + (index + 1 in set_b) for index in pair["indices_a"]
        )

    return {
        "schema_version": 1,
        "label": "synthetic sanity-check measurements",
        "model": {"config": asdict(config.model), **model_source},
        "settings": asdict(settings),
        "runtime": analysis_runtime(),
        "dataset": {
            **_dataset_provenance(config),
            "split": "train",
            "window_count": len(dataset),
        },
        "protocol": {
            "sampling": "Uniform ordered draws without replacement within a pair. "
            "Fresh draws across pairs can reuse windows. Disjoint indices do not imply "
            "independent minibatches because adjacent windows share a boundary token "
            "and documents can repeat content.",
            "gradients": "Fixed weights, evaluation mode, batch-mean next-token cross-entropy, "
            "separate autograd graphs, no clipping or optimizer steps.",
            "subspace": "Leading left singular vectors of each matrix; the ambient dimension "
            "is the number of output coordinates.",
            "numerical_rank": "Count singular values above max(matrix shape) * eps(FP32) * sigma_max.",
            "comparison": "Angles are in radians. Normalize squared overlap by the smaller "
            "effective rank. Chordal distance is the Frobenius distance between projectors "
            "divided by sqrt(2).",
            "null": "Independent Gaussian reduced QR bases, reused by ambient dimension "
            "and sorted effective ranks. Null keys are ambient:smaller_rank:larger_rank.",
            "upper_tail_probability": "(1 + count(null squared overlap >= observed)) / (draws + 1)",
        },
        "null_distributions": {
            key: {
                "draws": len(null.sorted_overlaps),
                "mean_squared_overlap": null.mean,
                "sample_standard_deviation": null.standard_deviation,
                "squared_overlap_quantiles": null.quantiles,
                "expected_squared_overlap": null.expected_squared_overlap,
            }
            for key, null in nulls.items()
        },
        "pairs": pairs,
        "summary": _aggregate(pairs, shapes, settings.ranks),
    }


def write_report(path: Path, report: dict) -> None:
    """Publish a complete JSON report atomically without replacing any files."""
    payload = json.dumps(report, indent=2, allow_nan=False) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(
        dir=path.parent, prefix=".gradient-analysis-"
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            stream.write(payload)
        os.link(temporary, path)
    finally:
        Path(temporary).unlink()
