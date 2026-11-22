"""In-memory next-token windows and deterministic document splits."""

import random
from collections.abc import Sequence
from dataclasses import dataclass

import torch
from torch import Tensor
from torch.utils.data import DataLoader, Dataset

from .tokenizer import ByteTokenizer


def _validate_integer(name: str, value: int, minimum: int) -> None:
    if type(value) is not int:
        raise TypeError(f"{name} must be an integer")
    if value < minimum:
        raise ValueError(f"{name} must be at least {minimum}")


def _validate_split_options(validation_ratio: float, seed: int) -> None:
    if type(validation_ratio) not in (int, float):
        raise TypeError("validation_ratio must be a number")
    if not 0 < validation_ratio < 1:
        raise ValueError("validation_ratio must be strictly between 0 and 1")
    _validate_integer("seed", seed, 0)
    if seed >= 2**64:
        raise ValueError("seed must be smaller than 2**64")


def _validate_documents(documents: Sequence[str]) -> None:
    if not isinstance(documents, Sequence) or isinstance(documents, (str, bytes)):
        raise TypeError("documents must be an ordered sequence of text strings")
    for index, document in enumerate(documents):
        if not isinstance(document, str):
            raise TypeError(f"document at index {index} must be a string")


@dataclass(frozen=True)
class DataConfig:
    """Settings for document splitting, fixed-length windows, and CPU loading."""

    context_length: int
    batch_size: int = 4
    validation_ratio: float = 0.1
    seed: int = 0
    num_workers: int = 0

    def __post_init__(self) -> None:
        """Validate settings before tokenization or loader allocation."""
        _validate_integer("context_length", self.context_length, 1)
        _validate_integer("batch_size", self.batch_size, 1)
        _validate_integer("num_workers", self.num_workers, 0)
        _validate_split_options(self.validation_ratio, self.seed)


def split_documents(
    documents: Sequence[str], *, validation_ratio: float, seed: int
) -> tuple[list[str], list[str]]:
    """Return training and validation documents in their original relative order.

    Shuffle the distinct texts with a local RNG to select validation groups.
    Use the floor of the requested fraction, with at least one distinct text
    in each split. All occurrences of each identical text stay together.
    """
    _validate_split_options(validation_ratio, seed)
    _validate_documents(documents)
    unique_documents = list(dict.fromkeys(documents))
    if len(unique_documents) < 2:
        raise ValueError("splitting requires at least two distinct documents")

    random.Random(seed).shuffle(unique_documents)
    validation_count = max(1, int(len(unique_documents) * validation_ratio))
    validation_texts = set(unique_documents[:validation_count])

    train, validation = [], []
    for document in documents:
        if document in validation_texts:
            validation.append(document)
        else:
            train.append(document)
    return train, validation


class NextTokenDataset(Dataset[tuple[Tensor, Tensor]]):
    """Pair each input with the next token in an ordered stream of documents.

    Append EOD after every document, including empty and final documents.
    Windows may span EOD boundaries. Each window covers `context_length`
    transitions, with a stride of `context_length`. Drop trailing transitions
    that cannot fill a window. Each returned tensor is a CPU torch.long tensor.
    """

    def __init__(self, documents: Sequence[str], context_length: int) -> None:
        """Build a stream with at least enough tokens for one complete window."""
        _validate_integer("context_length", context_length, 1)
        _validate_documents(documents)

        tokenizer = ByteTokenizer()
        tokens: list[int] = []
        for document in documents:
            tokens.extend(tokenizer.encode(document, add_eod=True))

        required_tokens = context_length + 1
        if len(tokens) < required_tokens:
            raise ValueError(
                f"context_length {context_length} requires at least {required_tokens} "
                f"tokens for one complete window, got {len(tokens)}"
            )
        self._context_length = context_length
        self._tokens = torch.tensor(tokens, dtype=torch.long, device="cpu")

    def __len__(self) -> int:
        """Return the number of complete windows."""
        return (self._tokens.numel() - 1) // self._context_length

    def __getitem__(self, index: int) -> tuple[Tensor, Tensor]:
        """Return a window's input IDs and its targets shifted by one token."""
        if not 0 <= index < len(self):
            raise IndexError(f"window index out of range: {index}")
        start = index * self._context_length
        end = start + self._context_length
        input_ids = self._tokens[start:end].clone()
        targets = self._tokens[start + 1 : end + 1].clone()
        return input_ids, targets


def create_dataloaders(
    documents: Sequence[str], config: DataConfig
) -> tuple[DataLoader, DataLoader]:
    """Split documents before tokenization and return train and validation loaders.

    Fresh loaders with the same inputs, settings, and runtime versions reproduce
    batch order when iterated the same way. The train RNG advances with iteration.
    PyTorch updates may change its shuffled order.
    """
    train_documents, validation_documents = split_documents(
        documents, validation_ratio=config.validation_ratio, seed=config.seed
    )
    train_dataset = NextTokenDataset(train_documents, config.context_length)
    validation_dataset = NextTokenDataset(validation_documents, config.context_length)
    return create_split_dataloaders(train_dataset, validation_dataset, config)


def create_split_dataloaders(
    train_dataset: Dataset, validation_dataset: Dataset, config: DataConfig
) -> tuple[DataLoader, DataLoader]:
    """Build deterministic loaders for datasets whose partitions are already fixed."""
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=config.num_workers,
        generator=torch.Generator(device="cpu").manual_seed(config.seed),
    )
    validation_loader = DataLoader(
        validation_dataset,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=config.num_workers,
        generator=torch.Generator(device="cpu").manual_seed(config.seed),
    )
    return train_loader, validation_loader
