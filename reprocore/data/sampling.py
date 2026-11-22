"""Checkpoint the progress of ReproCore's deterministic training DataLoader."""

from collections.abc import Iterator

import torch
from torch import Tensor
from torch.utils.data import DataLoader

Batch = tuple[Tensor, Tensor]


class ResumableBatches:
    """Replay the current epoch's consumed batches using the loader's private RNG.

    Wrap a fresh shuffled loader from create_dataloaders and use one iterator at
    a time. Its dataset and collation are deterministic, including with worker
    prefetch. Count delivered batches, since the underlying sampler can be ahead
    of the training loop.
    """

    def __init__(self, loader: DataLoader) -> None:
        if loader.generator is None:
            raise ValueError("resumable loading requires a dedicated generator")
        self.loader = loader
        self.generator = loader.generator
        self.epoch = 0
        self.batches_consumed = 0
        self.epoch_rng = self.generator.get_state()
        self._iterator: Iterator[Batch] | None = None

    def __iter__(self) -> Iterator[Batch]:
        """Yield the rest of an epoch, or start a new one after exhaustion."""
        if self._iterator is None:
            self.epoch_rng = self.generator.get_state()
            self._iterator = iter(self.loader)
        for batch in self._iterator:
            self.batches_consumed += 1
            yield batch
        self._iterator = None
        self.epoch += 1
        self.batches_consumed = 0

    def state_dict(self) -> dict:
        """Capture the shuffle before iteration and the RNG at the current cursor."""
        return {
            "epoch": self.epoch,
            "batches_consumed": self.batches_consumed,
            "epoch_rng": self.epoch_rng,
            "sampler_rng": self.generator.get_state(),
        }

    def load_state_dict(self, state: dict, *, completed_step: int) -> None:
        """Rebuild the active iterator, including its pending exhaustion at a boundary."""
        try:
            epoch = state["epoch"]
            consumed = state["batches_consumed"]
            epoch_batches = len(self.loader)
            if (
                type(epoch) is not int
                or epoch < 0
                or type(consumed) is not int
                or not 1 <= consumed <= epoch_batches
                or epoch * epoch_batches + consumed != completed_step
            ):
                raise ValueError("batch position does not match the completed step")
            self.generator.set_state(state["epoch_rng"])
            iterator = iter(self.loader)
            for _ in range(consumed):
                next(iterator)
            if not torch.equal(self.generator.get_state(), state["sampler_rng"]):
                raise ValueError("sampler RNG does not match the replayed position")
        except (KeyError, TypeError, ValueError, RuntimeError, StopIteration) as exc:
            raise ValueError(
                f"invalid checkpoint training loader state: {exc}"
            ) from exc

        self.epoch = epoch
        self.batches_consumed = consumed
        self.epoch_rng = state["epoch_rng"]
        self._iterator = iterator
