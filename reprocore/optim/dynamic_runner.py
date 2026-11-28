"""Frozen-batch CPU continuation shared by the synthetic Task 024 fixtures."""

import math
from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import torch

from reprocore.analysis.gradients import Batch
from reprocore.training.trainer import _batch_loss, _check_gradients, evaluate

from .checkpoint import CPU, tensor_sha256
from .dynamic_allocation import partition_trainable_parameters
from .dynamic_candidates import choose_training_bases, extract_training_triplet
from .dynamic_checkpoint import (
    Recovered,
    RunSpec,
    _publish_manifest,
    publish_checkpoint,
    record_sha256,
    restore_checkpoint,
    runtime_identity,
)
from .dynamic_subspace import _finite_tensors

Triplet = tuple[Batch, Batch, Batch]


def _freeze_batch(batch):
    x, y = batch
    if (
        x.device.type != "cpu"
        or y.device.type != "cpu"
        or x.dtype != torch.int64
        or y.dtype != torch.int64
        or x.ndim != 2
        or x.shape != y.shape
        or not x.numel()
    ):
        raise ValueError("expected a frozen nonempty CPU next-token batch")
    return x.clone(), y.clone()


def _batch_hashes(batches):
    return tuple(
        tuple({"shape": tuple(t.shape), "sha256": tensor_sha256(t)} for t in batch)
        for batch in batches
    )


class FrozenBatches:
    """Own separate ordered training, calibration and evaluation batch tensors."""

    def __init__(
        self,
        training: Sequence[Batch],
        calibration: Mapping[int, Triplet],
        validation: Sequence[Batch],
    ):
        self._training = tuple(map(_freeze_batch, training))
        self._calibration = {
            step: tuple(map(_freeze_batch, batches))
            for step, batches in sorted(calibration.items())
        }
        self._validation = tuple(map(_freeze_batch, validation))
        if (
            not self._training
            or not self._validation
            or any(
                type(step) is not int or step < 0 or len(batches) != 3
                for step, batches in self._calibration.items()
            )
        ):
            raise ValueError("invalid frozen training, evaluation or calibration plan")

    @property
    def hashes(self):
        return {
            "training": record_sha256(_batch_hashes(self._training)),
            "calibration": record_sha256(
                {
                    step: _batch_hashes(batches)
                    for step, batches in self._calibration.items()
                }
            ),
            "validation": record_sha256(_batch_hashes(self._validation)),
        }

    def validate(self, spec):
        if (
            len(self._training) != spec.settings.max_steps
            or not set(self._calibration) >= {0, *spec.refresh_steps}
            or any(
                spec.provenance["input_sha256"].get(role) != digest
                for role, digest in self.hashes.items()
            )
        ):
            raise ValueError("frozen inputs differ from run provenance or schedule")

    def training_batch(self, index):
        return _freeze_batch(self._training[index])

    def calibration_triplet(self, step):
        return tuple(map(_freeze_batch, self._calibration[step]))

    def validation_batches(self):
        return tuple(map(_freeze_batch, self._validation))


@dataclass(frozen=True)
class TrainingSelector:
    """Produce a refresh proposal using the runner's frozen triplet at each event."""

    method: str = "reproducibility"
    candidate_rank: int = 8
    draw_seed: int | None = None
    initialization_seed: int | None = None

    def __call__(self, model, optimizer, step, triplet, timings):
        started = perf_counter()
        gradients = extract_training_triplet(model, triplet)
        timings["extraction"] = perf_counter() - started
        ranks = optimizer.ranks
        return choose_training_bases(
            optimizer.matrices,
            gradients,
            ranks,
            current_bases=optimizer.bases,
            common_elements={
                name: p.numel()
                for name, p in optimizer.model_parameters.items()
                if name not in ranks
            },
            budget_bytes=optimizer.budget_bytes,
            completed_step=step,
            method=self.method,
            candidate_rank=self.candidate_rank,
            draw_seed=self.draw_seed,
            initialization_seed=self.initialization_seed,
            timings=timings,
        )


def fit_initial_bases(
    model, spec: RunSpec, inputs: FrozenBatches, ranks, *, candidate_rank=8
):
    """Fit the shared step-zero reproducibility basis at the specified ranks."""
    inputs.validate(spec)
    _, common = partition_trainable_parameters(model, ranks)
    return choose_training_bases(
        spec.matrices,
        extract_training_triplet(model, inputs.calibration_triplet(0)),
        ranks,
        current_bases=None,
        common_elements={name: p.numel() for name, p in common.items()},
        budget_bytes=spec.budget_bytes,
        completed_step=0,
        candidate_rank=candidate_rank,
    )


class DynamicRunner:
    """Own the batch and evaluation cursors and seal successful boundaries.

    The selector receives only A/B/C from the training calibration plan. A
    custom selector or evaluator is trusted research code and must honor
    the same isolation contract as the built-in adapter. A failed runner
    cannot advance; recover into a new runner from a sealed manifest.
    """

    def __init__(
        self,
        spec: RunSpec,
        inputs: FrozenBatches,
        recovered: Recovered,
        *,
        selector=None,
        evaluation=None,
    ):
        inputs.validate(spec)
        self.spec = spec
        self.inputs = inputs
        self.model = recovered.model
        self.optimizer = recovered.optimizer
        self._completed = recovered.completed_updates
        self._runtime = runtime_identity()
        self.validation_generator = recovered.validation_generator
        if (self.validation_generator is not None) != spec.validation_generator:
            raise ValueError("validation generator does not match frozen run policy")
        if spec.validation_generator and evaluation is None:
            raise ValueError(
                "provide the evaluator using the configured validation generator"
            )
        self._selector = TrainingSelector() if selector is None else selector
        self._evaluation = evaluation
        self._metrics = list(deepcopy(recovered.metrics))
        self._last_checkpoint = self._completed if self._metrics else None
        self._pending_metrics = None
        self._failed = False
        self._active = False
        self._phase = "initialization"
        self.timings = []
        self.memory_samples = {
            (self.completed_updates, "start"): self.optimizer.memory()
        }

    @classmethod
    def start(
        cls, spec, inputs, model, bases, *, validation_generator=None, **callbacks
    ):
        return cls(
            spec,
            inputs,
            Recovered(model, spec.optimizer(model, bases), (), validation_generator),
            **callbacks,
        )

    @classmethod
    def resume(cls, manifest, spec, inputs, model_factory, **callbacks):
        inputs.validate(spec)
        if spec.validation_generator and callbacks.get("evaluation") is None:
            raise ValueError(
                "provide the evaluator using the configured validation generator"
            )
        return cls(
            spec, inputs, restore_checkpoint(manifest, spec, model_factory), **callbacks
        )

    @property
    def completed_updates(self):
        return self._completed

    @property
    def next_batch_index(self):
        return self.completed_updates

    @property
    def metrics(self):
        return tuple(deepcopy(self._metrics))

    @torch.autocast(device_type="cpu", enabled=False)
    def _seal_metrics(self, step, train_loss, gradient_norm, timings):
        result = None
        if step in self.spec.evaluation_steps:
            self._phase = "evaluation"
            started = perf_counter()
            batches = self.inputs.validation_batches()
            if self._evaluation is None:
                result = evaluate(self.model, batches, CPU)
            else:
                result = self._evaluation(
                    self.model, batches, self.validation_generator, step
                )
            timings["evaluation"] = perf_counter() - started
        self._metrics.append(
            {
                "step": step,
                "train_loss": train_loss,
                "gradient_norm": gradient_norm,
                "validation_loss": result.loss if result else None,
                "validation_perplexity": result.perplexity if result else None,
            }
        )

    @torch.autocast(device_type="cpu", enabled=False)
    def _update(self, step, timings):
        if self.optimizer.completed_updates != self._completed:
            raise ValueError("runner and optimizer update cursors differ")
        self.model.train()
        self.optimizer.zero_grad()
        started = perf_counter()
        self._phase = "forward_backward"
        batch = self.inputs.training_batch(self.next_batch_index)
        loss, train_loss = _batch_loss(self.model, batch, CPU, f"training step {step}")
        loss.backward()
        timings["forward_backward"] = perf_counter() - started
        started = perf_counter()
        self._phase = "clipping"
        if self.spec.dense and any(
            p.grad is None for p in self.optimizer.model_parameters.values()
        ):
            raise ValueError(f"missing training gradient at update {step}")
        gradient_norm = _check_gradients(
            self.model, self.spec.settings.grad_clip_norm, step
        )
        timings["clipping"] = perf_counter() - started
        started = perf_counter()
        self._phase = "optimizer"
        self.optimizer.step()
        self._completed = step
        self.optimizer.zero_grad()
        _finite_tensors(self.model.buffers(), "model buffers")
        timings["optimizer"] = perf_counter() - started
        return train_loss, gradient_norm

    def _refresh(self, step, timings):
        self._phase = "candidate_selection"
        self.memory_samples[step, "before_refresh"] = self.optimizer.memory()
        started = perf_counter()
        selection_times = {}
        proposal = self._selector(
            self.model,
            self.optimizer,
            step,
            self.inputs.calibration_triplet(step),
            selection_times,
        )
        # Unattributed adapter time includes input copies and ledger setup.
        selection_elapsed = perf_counter() - started
        if (
            selection_times.keys() - {"extraction", "fit", "score", "allocate"}
            or any(
                not math.isfinite(value) or value < 0
                for value in selection_times.values()
            )
            or sum(selection_times.values()) > selection_elapsed
        ):
            raise ValueError("selector reported invalid phase timings")
        timings.update(selection_times)
        timings["candidate_other"] = selection_elapsed - sum(selection_times.values())
        self._phase = "refresh_transaction"
        started = perf_counter()
        self.optimizer.refresh(
            step, proposal.ranks, proposal.bases, diagnostics=proposal.diagnostics
        )
        timings["refresh_transaction"] = perf_counter() - started
        self.memory_samples[step, "after_refresh"] = self.optimizer.memory()

    def _publish(self, directory, step, timings):
        self._phase = "checkpoint"
        if runtime_identity() != self._runtime:
            raise ValueError("CPU runtime differs from the start of the run")
        started = perf_counter()
        manifest = publish_checkpoint(
            directory,
            self.spec,
            self.model,
            self.optimizer,
            self.metrics,
            self.validation_generator,
        )
        self._last_checkpoint = step
        timings["checkpoint"] = perf_counter() - started
        return manifest

    def advance(self, stop_after=None, *, directory=None, checkpoint_at=()):
        """Advance to a sealed step and publish at requested completed boundaries."""
        if self._failed or self._active:
            raise RuntimeError("runner is active or failed; recover a sealed snapshot")
        if runtime_identity() != self._runtime:
            raise ValueError("CPU runtime differs from the start of the run")
        start = self.completed_updates
        stop = self.spec.settings.max_steps if stop_after is None else stop_after
        checkpoints = set(checkpoint_at)
        if type(stop) is not int or not start <= stop <= self.spec.settings.max_steps:
            raise ValueError("invalid frozen training stop")
        if checkpoints and (
            directory is None
            or any(
                type(step) is not int or not start <= step <= stop
                for step in checkpoints
            )
        ):
            raise ValueError("checkpoint steps must be within the advance interval")
        published = {}
        self._active = True
        try:
            if not self._metrics or start in checkpoints:
                started = perf_counter()
                timings = {"step": start}
                if not self._metrics:
                    self._seal_metrics(0, None, None, timings)
                if start in checkpoints:
                    published[start] = self._publish(directory, start, timings)
                timings["wall"] = perf_counter() - started
                self.timings.append(timings)
            for step in range(start + 1, stop + 1):
                started = perf_counter()
                timings = {"step": step}
                loss, norm = self._update(step, timings)
                self._pending_metrics = {
                    "step": step,
                    "train_loss": loss,
                    "gradient_norm": norm,
                }
                if self.optimizer.next_refresh_step == step:
                    self._refresh(step, timings)
                self._seal_metrics(step, loss, norm, timings)
                self._pending_metrics = None
                if step == 1 or step == self.spec.settings.max_steps:
                    self.memory_samples[step, "update"] = self.optimizer.memory()
                if step in checkpoints:
                    published[step] = self._publish(directory, step, timings)
                timings["wall"] = perf_counter() - started
                self.timings.append(timings)
        except BaseException as exc:
            self._failed = True
            if directory is not None:
                self._record_failure(directory, exc)
            raise
        finally:
            self._active = False
        return published

    def _record_failure(self, directory, exc):
        try:
            directory = Path(directory)
            directory.mkdir(parents=True, exist_ok=True)
            _publish_manifest(
                directory / f"failed-{uuid4().hex}.json",
                {
                    "phase": self._phase,
                    "completed_updates": self.completed_updates,
                    "refresh_cursor": self.optimizer.refresh_cursor,
                    "metrics_rows": len(self._metrics),
                    "last_checkpoint": self._last_checkpoint,
                    "unsealed_metrics": self._metrics[
                        0
                        if self._last_checkpoint is None
                        else self._last_checkpoint + 1 :
                    ],
                    "pending_metrics": self._pending_metrics,
                    "error_type": type(exc).__name__,
                    "message": str(exc),
                },
            )
        except (OSError, ValueError, RuntimeError) as audit_error:
            exc.add_note(f"could not write dynamic failure audit: {audit_error}")
