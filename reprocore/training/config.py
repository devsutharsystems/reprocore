"""Validated settings for local language-model experiments."""

import math
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Literal

import yaml

from reprocore.data import ByteTokenizer, DataConfig
from reprocore.data.wikitext import WIKITEXT_VARIANT, PreparedCorpus, WikitextSource
from reprocore.models.transformer import TransformerConfig

DeviceName = Literal["cpu", "mps", "cuda", "auto"]


@dataclass(frozen=True)
class TrainingConfig:
    """AdamW, step intervals, and runtime settings for a small experiment."""

    learning_rate: float = 0.003
    weight_decay: float = 0.01
    betas: tuple[float, float] = (0.9, 0.999)
    epsilon: float = 1e-8
    max_steps: int = 20
    grad_clip_norm: float | None = 1.0
    eval_interval: int = 10
    log_interval: int = 5
    seed: int = 0
    device: DeviceName = "auto"
    checkpoint_interval: int | None = None
    checkpoint_dir: str | Path | None = None
    resume_checkpoint: str | Path | None = None
    save_final_checkpoint: bool = False

    def __post_init__(self) -> None:
        """Reject invalid optimizer and runtime settings before a run starts."""
        positive_fields = ["learning_rate", "epsilon"]
        if self.grad_clip_norm is not None:
            positive_fields.append("grad_clip_norm")
        for name in positive_fields:
            value = getattr(self, name)
            if type(value) not in (int, float):
                raise TypeError(f"{name} must be a number")
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")

        if type(self.weight_decay) not in (int, float):
            raise TypeError("weight_decay must be a number")
        if not math.isfinite(self.weight_decay) or self.weight_decay < 0:
            raise ValueError("weight_decay must be finite and nonnegative")

        if not isinstance(self.betas, (tuple, list)) or len(self.betas) != 2:
            raise ValueError("betas must contain exactly two values")
        for beta in self.betas:
            if type(beta) not in (int, float):
                raise TypeError("betas must contain numbers")
            if not 0 <= beta < 1:
                raise ValueError("betas must be in [0, 1)")
        object.__setattr__(self, "betas", tuple(self.betas))

        for name in ("max_steps", "eval_interval", "log_interval"):
            value = getattr(self, name)
            if type(value) is not int:
                raise TypeError(f"{name} must be an integer")
            if value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if type(self.seed) is not int:
            raise TypeError("seed must be an integer")
        if not 0 <= self.seed < 2**64:
            raise ValueError("seed must be in [0, 2**64)")
        if self.device not in ("cpu", "mps", "cuda", "auto"):
            raise ValueError("device must be cpu, mps, cuda, or auto")
        if self.checkpoint_interval is not None:
            if type(self.checkpoint_interval) is not int:
                raise TypeError("checkpoint_interval must be an integer")
            if self.checkpoint_interval <= 0:
                raise ValueError("checkpoint_interval must be a positive integer")
        for name in ("checkpoint_dir", "resume_checkpoint"):
            value = getattr(self, name)
            if value is not None:
                if not isinstance(value, (str, Path)):
                    raise TypeError(f"{name} must be a path")
                if not str(value).strip():
                    raise ValueError(f"{name} must be a nonempty path")
                object.__setattr__(self, name, str(value))
        if type(self.save_final_checkpoint) is not bool:
            raise TypeError("save_final_checkpoint must be a boolean")


@dataclass(frozen=True)
class DatasetSource:
    """Ordered synthetic documents stored inline in the experiment config."""

    source: Literal["synthetic"]
    documents: tuple[str, ...]

    def __post_init__(self) -> None:
        if self.source != "synthetic":
            raise ValueError("dataset.source must be synthetic")
        if not isinstance(self.documents, (tuple, list)) or any(
            not isinstance(document, str) for document in self.documents
        ):
            raise TypeError("dataset.documents must be a sequence of strings")
        object.__setattr__(self, "documents", tuple(self.documents))


@dataclass(frozen=True)
class ExperimentConfig:
    """Complete configuration for a byte-tokenized Transformer experiment."""

    model: TransformerConfig
    data: DataConfig
    training: TrainingConfig
    dataset: DatasetSource | WikitextSource
    tokenizer: Literal["byte"]

    def __post_init__(self) -> None:
        if self.tokenizer != "byte":
            raise ValueError("tokenizer must be byte")
        if self.model.vocab_size != ByteTokenizer.vocab_size:
            raise ValueError(
                f"byte tokenizer requires vocab_size={ByteTokenizer.vocab_size}"
            )
        if self.data.context_length > self.model.context_length:
            raise ValueError("data.context_length must not exceed model.context_length")

    def bind_corpus(self, corpus: PreparedCorpus | None) -> "ExperimentConfig":
        """Bind real checkpoints to the prepared data while preserving synthetic configs."""
        if isinstance(self.dataset, DatasetSource):
            if corpus is not None:
                raise ValueError(
                    "synthetic experiments do not accept a prepared corpus"
                )
            return self
        if corpus is None:
            raise ValueError("WikiText-2 requires a verified prepared corpus")
        fingerprint = corpus.source.corpus_fingerprint
        if (
            fingerprint is None
            or self.dataset.corpus_fingerprint not in (None, fingerprint)
            or replace(self.dataset, corpus_fingerprint=fingerprint) != corpus.source
            or self.data.context_length != corpus.context_length
        ):
            raise ValueError(
                "prepared corpus does not match the experiment configuration"
            )
        return replace(self, dataset=corpus.source)

    @classmethod
    def from_yaml(cls, path: Path) -> "ExperimentConfig":
        """Load and validate a YAML mapping of experiment settings."""
        return cls.from_mapping(yaml.safe_load(path.read_text(encoding="utf-8")))

    @classmethod
    def from_mapping(cls, settings: dict) -> "ExperimentConfig":
        """Validate serialized settings without changing the input mapping."""
        if not isinstance(settings, dict):
            raise TypeError("experiment configuration must be a mapping")
        settings = settings.copy()
        for name, config_type in (
            ("model", TransformerConfig),
            ("data", DataConfig),
            ("training", TrainingConfig),
            ("dataset", DatasetSource),
        ):
            section = settings.get(name)
            if not isinstance(section, dict):
                raise TypeError(f"{name} configuration must be a mapping")
            if name == "dataset" and section.get("source") == WIKITEXT_VARIANT:
                config_type = WikitextSource
            settings[name] = config_type(**section)
        return cls(**settings)


CHECKPOINT_SETTINGS = (
    "checkpoint_interval",
    "checkpoint_dir",
    "resume_checkpoint",
    "save_final_checkpoint",
)
