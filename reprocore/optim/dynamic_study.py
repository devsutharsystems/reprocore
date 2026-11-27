"""Task 025 execution, measurement, checkpoint and independent replay support."""

import json
import math
import os
import random
import shutil
import subprocess
from contextlib import contextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import torch

from reprocore.data.wikitext import sha256_file
from reprocore.training.checkpoint import capture_rng, restore_rng
from reprocore.training.config import TrainingConfig
from reprocore.training.trainer import _batch_loss, _check_gradients, evaluate

from .checkpoint import CPU, tensor_sha256
from .dynamic_allocation import MatrixSpec, validate_basis
from .dynamic_candidates import choose_training_bases, extract_training_triplet
from .dynamic_checkpoint import (
    RunSpec,
    _atomic_publish,
    _model_payload,
    _publish_manifest,
    _restore_model,
    _validate_rng,
    record_sha256,
    restore_checkpoint,
    runtime_identity,
)
from .dynamic_runner import DynamicRunner, FrozenBatches, TrainingSelector
from .dynamic_study_inputs import REFRESH_MODES, model_factory
from .fixed_subspace import restore_adamw
from .optimizer_study import peak_rss_bytes
from .strong_baselines_inputs import all_finite
from .strong_baselines_study import new_arm

RUN_SCHEMA = "reprocore.task025.run.v1"
SNAPSHOT_SCHEMA = "reprocore.task025.static_boundary.v1"
WARM_SCHEMA = "reprocore.task025.warm_lock.v1"
PREFLIGHT_SCHEMA = "reprocore.task025.preflight.v3"
PHASES = (
    "startup",
    "forward_backward",
    "clipping",
    "optimizer",
    "diagnostics",
    "extraction",
    "fit",
    "score",
    "allocate",
    "candidate_other",
    "refresh_transaction",
    "evaluation",
    "checkpoint",
)


class ResourceStop(RuntimeError):
    """The current phase reached a frozen scientific resource ceiling."""


def tree_bytes(path):
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def current_rss_bytes():
    """Use instantaneous RSS when ps is available, independently of high water."""
    try:
        result = subprocess.check_output(
            ["ps", "-o", "rss=", "-p", str(os.getpid())], text=True
        )
        return int(result.strip()) * 1024
    except (OSError, ValueError, subprocess.CalledProcessError):
        return None


@dataclass(frozen=True)
class ResourceBudget:
    root: Path
    limits: dict
    deadline: float

    def check(self, *, publication_bytes=0):
        if perf_counter() >= self.deadline:
            raise ResourceStop("aggregate wall clock ceiling reached")
        if peak_rss_bytes() >= self.limits["rss_bytes"]:
            raise ResourceStop("per-process peak RSS ceiling reached")
        if publication_bytes and (
            tree_bytes(self.root) + publication_bytes > self.limits["artifact_bytes"]
            or shutil.disk_usage(self.root).free < publication_bytes
        ):
            raise ResourceStop(
                "artifact or available disk ceiling reached before publication"
            )

    def check_artifacts(self):
        if tree_bytes(self.root) > self.limits["artifact_bytes"]:
            raise ResourceStop("artifact ceiling exceeded")


def reconcile_timing(rows, elapsed):
    totals = dict.fromkeys(PHASES, 0.0)
    accounted_wall = 0.0
    for row in rows:
        times = {
            key: value for key, value in row.items() if key not in {"step", "wall"}
        }
        if (
            times.keys() - totals.keys()
            or any(
                not math.isfinite(value) or value < 0
                for value in [row["wall"], *times.values()]
            )
            or math.fsum(times.values()) > row["wall"] + 1e-9
        ):
            raise ValueError("invalid disjoint phase ledger")
        accounted_wall += row["wall"]
        for key, value in times.items():
            totals[key] += value
    if not math.isfinite(elapsed) or accounted_wall > elapsed + 1e-9 or elapsed < 0:
        raise ValueError("phase wall clock exceeds inclusive elapsed time")
    return {
        "phase_seconds": totals,
        "elapsed_seconds": elapsed,
        "phase_unattributed_seconds": max(
            0.0, accounted_wall - math.fsum(totals.values())
        ),
        "outside_timed_rows_seconds": max(0.0, elapsed - accounted_wall),
    }


def _bytes(tensors):
    return sum(t.numel() * t.element_size() for t in tensors)


def _norm(tensors):
    value = math.sqrt(
        math.fsum(t.square().sum(dtype=torch.float64).item() for t in tensors)
    )
    if not math.isfinite(value):
        raise FloatingPointError("nonfinite training diagnostic norm")
    return value


def measured_update(
    model, optimizer, batch, settings, step, bases, timings, phase, check
):
    phase("forward_backward")
    started = perf_counter()
    model.train()
    optimizer.zero_grad(set_to_none=True)
    loss, value = _batch_loss(model, batch, CPU, f"training update {step}")
    loss.backward()
    timings["forward_backward"] = perf_counter() - started
    check()
    phase("clipping")
    started = perf_counter()
    parameters = dict(model.named_parameters())
    if any(p.grad is None for p in parameters.values()):
        raise ValueError(f"missing expected training gradient at update {step}")
    norm = _check_gradients(model, settings.grad_clip_norm, step)
    timings["clipping"] = perf_counter() - started
    phase("diagnostics")
    started = perf_counter()
    before = {name: p.detach().clone() for name, p in parameters.items()}
    selected = {name: parameters[name].grad for name in bases}
    projected, residual = [], []
    for name, grad in selected.items():
        basis = bases[name]
        h = basis.T @ grad
        projected.append(h)
        residual.append(torch.addmm(grad, basis, h, alpha=-1))
    row = {
        "step": step,
        "finite": True,
        "train_loss": value,
        "gradient_norm_before_clip": norm,
        "gradient_norm_after_clip": _norm(p.grad for p in parameters.values()),
        "model_parameter_bytes": _bytes(parameters.values()),
        "model_buffer_bytes": _bytes(model.buffers()),
        "gradient_bytes": _bytes(p.grad for p in parameters.values()),
        "weight_diagnostic_bytes": _bytes(before.values()),
        "projected_gradient_norm": _norm(projected) if bases else None,
        "residual_gradient_norm": _norm(residual) if bases else None,
    }
    timings["diagnostics"] = perf_counter() - started
    phase("optimizer")
    started = perf_counter()
    optimizer.step()
    timings["optimizer"] = perf_counter() - started
    phase("diagnostics")
    started = perf_counter()
    if not all_finite(dict(model.state_dict())) or not all_finite(
        dict(model.named_buffers())
    ):
        raise FloatingPointError(f"nonfinite model after update {step}")
    row["parameter_update_norm"] = _norm(
        p.detach() - before[name] for name, p in parameters.items()
    )
    optimizer.zero_grad(set_to_none=True)
    timings["diagnostics"] += perf_counter() - started
    return value, norm, row


def _memory(optimizer, budget, step, *, mode, parameters=None):
    from torch.optim import AdamW

    from .fixed_subspace import adamw_tensors, measure_state

    if isinstance(optimizer, AdamW):
        measured = measure_state({}, adamw_tensors(optimizer, parameters))
    else:
        measured = optimizer.memory()
    records = measured["parameters"]
    selected = [row["tensors"] for row in records.values() if row["path"] == "selected"]
    basis, first, second, age = (
        sum(row.get(key, {}).get("storage_bytes", 0) for row in selected)
        for key in ("basis", "exp_avg", "exp_avg_sq", "step")
    )
    live = measured.get("live_bytes", measured.get("total_state_bytes"))
    common = measured.get("common_live_bytes", measured.get("common_state_bytes"))
    if (
        live != common + basis + first + second + age
        or live > budget
        or (step and live != budget)
        or (not step and common)
        or (mode == "tail_only" and any((first, second, age)))
    ):
        raise ValueError(f"{mode} optimizer tensor budget mismatch at step {step}")
    return {
        "step": step,
        "parameters": records,
        "basis_bytes": basis,
        "selected_first_moment_bytes": first,
        "selected_second_moment_bytes": second,
        "selected_age_bytes": age,
        "common_live_bytes": common,
        "common_reserved_bytes": budget - basis - first - second - age,
        "live_bytes": live,
        "reserved_bytes": budget,
    }


class StudyRunner(DynamicRunner):
    """Use Task 024 refresh and checkpoint boundaries with study observations."""

    def observe(self, check):
        self.check_resources = check
        self.update_observations = []
        self.published = {}
        return self

    def _set_phase(self, phase):
        self._phase = phase

    def _update(self, step, timings):
        if self.optimizer.completed_updates != self.completed_updates:
            raise ValueError("runner and optimizer update cursors differ")
        value, norm, row = measured_update(
            self.model,
            self.optimizer,
            self.inputs.training_batch(self.next_batch_index),
            self.spec.settings,
            step,
            self.optimizer.bases,
            timings,
            self._set_phase,
            self.check_resources,
        )
        self._completed = step
        self.update_observations.append(row)
        self.check_resources()
        return value, norm

    def _refresh(self, step, timings):
        self.check_resources()
        super()._refresh(step, timings)
        self.check_resources()

    def _publish(self, directory, step, timings):
        if hasattr(self, "publication_check"):
            self.publication_check()
        result = super()._publish(directory, step, timings)
        self.published[step] = {"file": result.name, "sha256": sha256_file(result)}
        self.check_resources()
        return result


def _archived(path, expected):
    if sha256_file(path) != expected:
        raise ValueError(f"checkpoint SHA-256 mismatch: {path}")
    payload = torch.load(path, map_location=CPU, weights_only=True)
    if sha256_file(path) != expected:
        raise ValueError(f"checkpoint changed during read: {path}")
    return payload


def exact_equal(left, right):
    if type(left) is not type(right):
        return False
    if isinstance(left, torch.Tensor):
        return (
            left.dtype == right.dtype
            and left.shape == right.shape
            and left.device == right.device
            and tensor_sha256(left) == tensor_sha256(right)
        )
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(
            exact_equal(value, right[key]) for key, value in left.items()
        )
    if isinstance(left, (tuple, list)):
        return len(left) == len(right) and all(
            exact_equal(a, b) for a, b in zip(left, right, strict=True)
        )
    return left == right


def model_digest(payload):
    return record_sha256(
        {
            **payload,
            **{
                key: {name: tensor_sha256(t) for name, t in payload[key].items()}
                for key in ("state", "buffers")
            },
        }
    )


def snapshot(path, identity, model, optimizer, step, metrics=()):
    payload = {
        "schema": SNAPSHOT_SCHEMA,
        "identity": identity,
        "step": step,
        "next_batch_index": step,
        "model": _model_payload(model),
        "optimizer": optimizer.state_dict(),
        "rng": capture_rng(CPU),
        "metrics": tuple(metrics),
    }
    digest = _atomic_publish(path, lambda stream: torch.save(payload, stream))
    return {
        "file": path.name,
        "sha256": digest,
        "model_sha256": model_digest(payload["model"]),
        "step": step,
    }


def restore_warm(path, record, identity, config, batches, *, restore_optimizer):
    """Restore strict model, buffers and RNG, optionally restoring AdamW for replay."""
    saved = _archived(path / record["file"], record["sha256"])
    step = saved["step"]
    if (
        saved["schema"] != SNAPSHOT_SCHEMA
        or not exact_equal(saved["identity"], identity)
        or type(step) is not int
        or not 0 <= step <= len(batches)
        or step != saved["next_batch_index"]
        or step != record["step"]
        or model_digest(saved["model"]) != record["model_sha256"]
    ):
        raise ValueError("warm-start checkpoint provenance or cursor mismatch")
    _validate_rng(saved["rng"])
    arm = warm_arm(config, identity["seed"])
    _restore_model(arm.model, saved["model"])
    common = saved["optimizer"]["state"]
    if (
        (step and len(common) != len(arm.parameters))
        or (not step and common)
        or any(state["step"].item() != step for state in common.values())
    ):
        raise ValueError("warm-start AdamW cursor mismatch")
    # Validate the saved AdamW schema in a disposable optimizer in either path.
    restore_adamw(arm.optimizer, arm.parameters, saved["optimizer"])
    if not restore_optimizer:
        arm = new_arm(
            arm.model,
            {"mode": "adamw"},
            None,
            TrainingConfig(**config["training"]),
            config["tail_scale"],
        )
    restore_rng(saved["rng"], CPU)
    return arm, step


def warm_arm(config, seed):
    # Construct independently from the seed while preserving caller RNG.
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        model = model_factory(config)
    arm = new_arm(
        model,
        {"mode": "adamw"},
        None,
        TrainingConfig(**config["training"]),
        config["tail_scale"],
    )
    arm.selected_names = ()
    return arm


def _seed_training(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.random.default_generator.manual_seed(seed)


def warm_identity(bundle, digest, seed):
    return {
        "kind": "independent_adamw_warm_start",
        "freeze_sha256": digest,
        "seed": seed,
        "batch_sha256": bundle["batch_sha256"]["warm_start_training"],
        "code_sha256": bundle["source"]["sha256"],
        "runtime": runtime_identity(),
    }


def _phase_setter(outcome):
    def set_phase(phase):
        outcome["phase"] = phase

    return set_phase


def run_warm_start(
    bundle, digest, inputs, seed, directory, budget, *, replay_from=None
):
    config = bundle["config"]
    if seed not in config["initialization_seeds"]:
        raise ValueError("seed outside the frozen warm-start cohort")
    started = perf_counter()
    budget.check()
    directory.mkdir()
    identity = warm_identity(bundle, digest, seed)
    set_phase = _phase_setter({})
    settings = TrainingConfig(**config["training"])
    cut = settings.max_steps // 2
    _seed_training(seed)
    arm = warm_arm(config, seed)
    start = 0
    initial_digest = model_digest(_model_payload(arm.model))
    if replay_from is not None:
        source = json.loads((replay_from / "warm.json").read_bytes())
        arm, start = restore_warm(
            replay_from,
            source["midpoint"],
            identity,
            config,
            inputs.warm_start,
            restore_optimizer=True,
        )
        if start != cut:
            raise ValueError("warm replay requires the independent midpoint")
    records, timings = {}, []
    for step in range(start + 1, settings.max_steps + 1):
        budget.check()
        tick = perf_counter()
        row = {"step": step}
        measured_update(
            arm.model,
            arm.optimizer,
            inputs.warm_start[step - 1],
            settings,
            step,
            {},
            row,
            set_phase,
            budget.check,
        )
        if step in (cut, settings.max_steps):
            tick_io = perf_counter()
            budget.check(publication_bytes=2 * 1024 * 1024)
            key = "midpoint" if step == cut else "endpoint"
            records[key] = snapshot(
                directory / f"step-{step:08d}.pt",
                identity,
                arm.model,
                arm.optimizer,
                step,
            )
            row["checkpoint"] = perf_counter() - tick_io
        row["wall"] = perf_counter() - tick
        timings.append(row)
    result = {
        "schema": WARM_SCHEMA,
        "seed": seed,
        "identity": identity,
        "initial_model_sha256": initial_digest,
        **records,
        "timing": reconcile_timing(timings, perf_counter() - started),
        "peak_rss_bytes": peak_rss_bytes(),
    }
    if replay_from is not None:
        left, right = records["endpoint"], source["endpoint"]
        result["exact_replay"] = exact_equal(
            _archived(directory / left["file"], left["sha256"]),
            _archived(replay_from / right["file"], right["sha256"]),
        )
        if not result["exact_replay"]:
            _publish_manifest(directory / "warm.json", result)
            raise ValueError("independent warm-start replay differs")
    _publish_manifest(directory / "warm.json", result)
    budget.check()
    budget.check_artifacts()
    return result


def _bases_record(bases):
    return {
        name: {
            "rank": value.size(1),
            "sha256": tensor_sha256(value),
            "gram_error": validate_basis(value),
        }
        for name, value in bases.items()
    }


def shared_initial(bundle, inputs, model):
    """Fit at the warm weights once, keeping scalar startup accounting."""
    started = perf_counter()
    config, layout = bundle["config"], bundle["layout"]
    timings = {}
    tick = perf_counter()
    gradients = extract_training_triplet(model, inputs.calibration_triplet(0))
    timings["extraction"] = perf_counter() - tick
    proposal = choose_training_bases(
        tuple(MatrixSpec(**row) for row in layout["matrices"]),
        gradients,
        layout["initial_ranks"],
        current_bases=None,
        common_elements=layout["common_elements"],
        budget_bytes=config["projected_budget_bytes"],
        completed_step=0,
        candidate_rank=config["candidate_rank"],
        timings=timings,
    )
    record = {
        "bases": _bases_record(proposal.bases),
        "calibration": proposal.diagnostics,
        "timing": reconcile_timing(
            [{**timings, "wall": perf_counter() - started}], perf_counter() - started
        ),
    }
    return proposal.bases, record


def dynamic_spec(bundle, plan, inputs, warm_sha, freeze_sha, *, pilot=False):
    config, arm = bundle["config"], plan["arm"]
    settings = TrainingConfig(**config["training"])
    if pilot:
        steps = config["preflight"]["updates"]
        settings = replace(settings, max_steps=steps)
    return RunSpec(
        settings,
        tuple(MatrixSpec(**row) for row in bundle["layout"]["matrices"]),
        arm["state_bytes"],
        config["tail_scale"],
        {
            "run_id": plan["id"],
            "protocol_sha256": bundle["protocol_sha256"],
            "code_sha256": bundle["source"]["sha256"],
            "seed": plan["seed"],
            "arm": arm,
            "input_sha256": {
                **inputs.hashes,
                "freeze": freeze_sha,
                "warm_model": warm_sha,
            },
            "streams": {
                "scheme": config["stream_scheme"],
                "refresh_keys": plan["random_streams"],
            },
        },
        refresh_steps=(settings.max_steps - 1,)
        if pilot
        else tuple(config["calibration_steps"][1:]),
        evaluation_steps=(0, settings.max_steps)
        if pilot
        else tuple(config["evaluation_steps"]),
    )


def selector_for(config, plan):
    arm = plan["arm"]
    return TrainingSelector(
        arm["mode"], config["candidate_rank"], arm.get("draw_seed"), plan["seed"]
    )


def validation_evaluator(inputs, check, on_complete=None):
    def validate(model, batches, _generator=None, _step=None):
        def checked():
            count = 0
            for batch in batches:
                check()
                count += batch[1].numel()
                yield batch
            if count != inputs.validation_tokens:
                raise ValueError("validation token count differs from the freeze")

        result = evaluate(model, checked(), CPU)
        if on_complete is not None:
            on_complete(_step)
        return result

    return validate


def _quality_rows(metrics, evaluation_times, inputs, shared_seconds):
    return [
        {
            "step": row["step"],
            "loss_nats_per_token": row["validation_loss"],
            "target_tokens": inputs.validation_tokens,
            "targets_sha256": inputs.validation_targets_sha256,
            "runner_elapsed_seconds": evaluation_times[row["step"]],
            "standalone_elapsed_seconds": evaluation_times[row["step"]]
            + shared_seconds,
        }
        for row in metrics
        if row["validation_loss"] is not None
    ]


def _static_advance(arm, spec, inputs, budget, result, checkpoint, started, *, pilot):
    settings, config = spec["settings"], spec["config"]
    set_phase = _phase_setter(result)
    metrics = result["metrics"]
    optimizer = arm.optimizer
    for step in range(settings.max_steps + 1):
        tick = perf_counter()
        row = {"step": step}
        budget.check()
        loss = norm = validation = None
        if step:
            loss, norm, diagnostic = measured_update(
                arm.model,
                optimizer,
                inputs.continuation.training_batch(step - 1),
                settings,
                step,
                spec["bases"],
                row,
                set_phase,
                budget.check,
            )
            result["updates"].append(diagnostic)
            result["completed_updates"] = step
            if step in (1, settings.max_steps):
                result["memory"].append(
                    {
                        "boundary": "update",
                        **_memory(
                            optimizer,
                            spec["budget"],
                            step,
                            mode=spec["mode"],
                            parameters=arm.parameters,
                        ),
                    }
                )
        if not pilot and step in config["evaluation_steps"]:
            set_phase("evaluation")
            eval_start = perf_counter()
            validation = validation_evaluator(inputs, budget.check)(
                arm.model, inputs.continuation.validation_batches()
            )
            result["evaluation_times"][step] = perf_counter() - started
            row["evaluation"] = perf_counter() - eval_start
        metrics.append(
            {
                "step": step,
                "train_loss": loss,
                "gradient_norm": norm,
                "validation_loss": validation.loss if validation else None,
                "validation_perplexity": validation.perplexity if validation else None,
            }
        )
        if step == settings.max_steps:
            if not all_finite(optimizer.state_dict()):
                raise FloatingPointError("nonfinite terminal optimizer state")
            set_phase("checkpoint")
            io = perf_counter()
            budget.check(publication_bytes=2 * 1024 * 1024)
            result["checkpoints"][step] = snapshot(
                checkpoint, spec["identity"], arm.model, optimizer, step, metrics
            )
            row["checkpoint"] = perf_counter() - io
        row["wall"] = perf_counter() - tick
        result["timing_rows"].append(row)
        budget.check()


def _dynamic_advance(runner, budget, result, directory, *, pilot):
    try:
        runner.publication_check = lambda: budget.check(
            publication_bytes=2 * 1024 * 1024
        )
        runner.advance(0, directory=directory)
        end = runner.spec.settings.max_steps
        for step in range(1, end + 1):
            budget.check()
            cuts = (step,) if not pilot and step in (40, end) else ()
            runner.advance(step, directory=directory, checkpoint_at=cuts)
        if pilot:
            tick = perf_counter()
            budget.check(publication_bytes=2 * 1024 * 1024)
            result["checkpoints"][end] = snapshot(
                directory / "pilot.pt",
                runner.spec.provenance,
                runner.model,
                runner.optimizer,
                end,
                runner.metrics,
            )
            elapsed = perf_counter() - tick
            result["timing_rows"].append(
                {"step": end, "checkpoint": elapsed, "wall": elapsed}
            )
    finally:
        result["phase"] = runner._phase
        result["completed_updates"] = runner.completed_updates
        result["metrics"] = runner.metrics
        result["updates"] = runner.update_observations
        result["timing_rows"].extend(runner.timings)
        result["checkpoints"].update(runner.published)
        result["refresh"] = runner.optimizer.refresh_history
        result["memory"].extend(
            {"step": step, "boundary": boundary, **_normalize_dynamic_memory(record)}
            for (step, boundary), record in runner.memory_samples.items()
            if boundary != "start"
        )
        result["final_bases"] = _bases_record(runner.optimizer.bases)
        if not runner._failed:
            result["final_ages"] = {
                name: row["step"].item()
                for name, row in runner.optimizer.state_dict()["selected"].items()
            }


def _normalize_dynamic_memory(record):
    selected = [
        r["tensors"] for r in record["parameters"].values() if r["path"] == "selected"
    ]
    return {
        **record,
        **{
            out: sum(r[key]["storage_bytes"] for r in selected)
            for key, out in (
                ("basis", "basis_bytes"),
                ("exp_avg", "selected_first_moment_bytes"),
                ("exp_avg_sq", "selected_second_moment_bytes"),
                ("step", "selected_age_bytes"),
            )
        },
    }


def run_arm(
    bundle, freeze_sha, plan, inputs, directory, budget, source, *, pilot=False
):
    """Execute one owned arm in its worker and retain the initial/terminal records."""
    config, arm = bundle["config"], plan["arm"]
    if pilot != (plan["seed"] == config["pilot_seed"]):
        raise ValueError("pilot and cohort seed namespaces differ")
    started = perf_counter()
    directory.mkdir()
    identity = {
        "run_id": plan["id"],
        "freeze_sha256": freeze_sha,
        "seed": plan["seed"],
        "arm": arm,
    }
    _publish_manifest(
        directory / "running.json",
        {"schema": RUN_SCHEMA, "status": "RUNNING", **identity},
    )
    result = {
        "schema": RUN_SCHEMA,
        **identity,
        "phase": "startup",
        "completed_updates": 0,
        "updates": [],
        "metrics": [],
        "evaluation_times": {},
        "memory": [],
        "timing_rows": [],
        "checkpoints": {},
        "refresh": [],
        "pilot": pilot,
    }
    shared = 0.0

    def timestamp(step):
        result["evaluation_times"][step] = perf_counter() - started

    try:
        budget.check()
        model, bases, warm_sha, shared = source()
        if model_digest(_model_payload(model)) != warm_sha:
            raise ValueError("arm did not receive the recorded warm model")
        expected_ranks = (
            bundle["layout"]["initial_ranks"] if arm["shared_basis"] else {}
        )
        if {name: basis.size(1) for name, basis in bases.items()} != expected_ranks:
            raise ValueError("arm did not receive the frozen shared initial ranks")
        result.update(
            warm_model_sha256=warm_sha,
            batch_sha256=inputs.hashes,
            shared_startup_seconds=shared,
            initial_bases=_bases_record(bases),
            baseline_rss_bytes=current_rss_bytes(),
            baseline_high_water_bytes=peak_rss_bytes(),
        )
        mode = arm["mode"]
        settings = TrainingConfig(**config["training"])
        if pilot:
            settings = replace(settings, max_steps=config["preflight"]["updates"])
        if mode in REFRESH_MODES:
            frozen = inputs.continuation
            if pilot:
                boundary = settings.max_steps - 1
                frozen = FrozenBatches(
                    [frozen.training_batch(i) for i in range(settings.max_steps)],
                    {
                        0: frozen.calibration_triplet(0),
                        boundary: frozen.calibration_triplet(20),
                    },
                    frozen.validation_batches(),
                )
            spec = dynamic_spec(bundle, plan, frozen, warm_sha, freeze_sha, pilot=pilot)
            runner = StudyRunner.start(
                spec,
                frozen,
                model,
                bases,
                selector=selector_for(config, plan),
                evaluation=(lambda *_: None)
                if pilot
                else validation_evaluator(inputs, budget.check, timestamp),
            ).observe(budget.check)
            result["memory"].append(
                {
                    "boundary": "start",
                    **_memory(runner.optimizer, arm["state_bytes"], 0, mode=mode),
                }
            )
            elapsed = perf_counter() - started
            result["timing_rows"].append({"startup": elapsed, "wall": elapsed})
            _dynamic_advance(runner, budget, result, directory, pilot=pilot)
        else:
            control = new_arm(model, arm, bases, settings, config["tail_scale"])
            result["memory"].append(
                {
                    "boundary": "start",
                    **_memory(
                        control.optimizer,
                        arm["state_bytes"],
                        0,
                        mode=mode,
                        parameters=control.parameters,
                    ),
                }
            )
            elapsed = perf_counter() - started
            result["timing_rows"].append({"startup": elapsed, "wall": elapsed})
            _static_advance(
                control,
                {
                    "settings": settings,
                    "config": config,
                    "bases": bases,
                    "budget": arm["state_bytes"],
                    "mode": mode,
                    "identity": {
                        **identity,
                        "warm_model_sha256": warm_sha,
                        "batch_sha256": inputs.hashes,
                    },
                },
                inputs,
                budget,
                result,
                directory / "endpoint.pt",
                started,
                pilot=pilot,
            )
        budget.check(publication_bytes=2 * 1024 * 1024)
        result["status"] = "COMPLETE"
        result["phase"] = "complete"
    except (
        OSError,
        ValueError,
        RuntimeError,
        ArithmeticError,
        TypeError,
        KeyError,
    ) as exc:
        result["status"] = (
            "RESOURCE_STOPPED" if isinstance(exc, ResourceStop) else "FAILED"
        )
        result["reason"] = f"{type(exc).__name__}: {exc}"
    result["timing"] = reconcile_timing(result["timing_rows"], perf_counter() - started)
    result["peak_rss_bytes"] = peak_rss_bytes()
    result["quality"] = _quality_rows(
        result["metrics"], result["evaluation_times"], inputs, shared
    )
    _publish_manifest(directory / "result.json", result)
    return result


def replay_dynamic(cut, spec, inputs, factory, selector, evaluator, directory, check):
    """Resume in a fresh worker and write the exact logical endpoint."""
    runner = StudyRunner.resume(
        cut, spec, inputs, factory, selector=selector, evaluation=evaluator
    ).observe(check)
    end = spec.settings.max_steps
    if runner.completed_updates >= end:
        raise ValueError("replay requires a checkpoint before the endpoint")
    for step in range(runner.completed_updates + 1, end + 1):
        check()
        result = runner.advance(
            step, directory=directory, checkpoint_at=(end,) if step == end else ()
        )
    return result[end]


def checkpoint_exact(left, right, spec, factory):
    # Restoration verifies the manifests, digests, model ties, cursor and numerics.
    restore_checkpoint(left, spec, factory)
    restore_checkpoint(right, spec, factory)
    records = [json.loads(path.read_bytes()) for path in (left, right)]
    payloads = [
        _archived(path.with_suffix(".pt"), row["sha256"])
        for path, row in zip((left, right), records, strict=True)
    ]
    return exact_equal(*payloads)


def synthetic_validation_timing(config, count, budget):
    generator = torch.Generator(device=CPU).manual_seed(config["pilot_seed"])
    model = warm_arm(config, config["pilot_seed"]).model
    context = config["model"]["context_length"]
    shape = (config["batch_size"], context + 1)
    samples = []
    for _ in range(count):
        budget.check()
        tokens = torch.randint(
            config["model"]["vocab_size"], shape, generator=generator
        )
        started = perf_counter()
        evaluate(
            model, ((tokens[:, :-1].contiguous(), tokens[:, 1:].contiguous()),), CPU
        )
        samples.append(perf_counter() - started)
    return {
        "label": "synthetic timing only",
        "batch_seconds": samples,
        "peak_rss_bytes": peak_rss_bytes(),
    }


def estimate_cohort(
    bundle, runs, validation, shared, *, disk_free, artifact_bytes, reporting_seconds
):
    config = bundle["config"]
    settings = config["preflight"]
    expected_arms = {a["id"] for a in config["arms"]}
    if set(runs) != expected_arms or any(
        row["status"] != "COMPLETE" for row in runs.values()
    ):
        raise ValueError("complete bounded preflight required to estimate the cohort")
    n = len(config["initialization_seeds"])
    horizon = config["training"]["max_steps"]
    validation_seconds = max(validation["batch_seconds"]) * bundle["validation_batches"]
    update_seconds, refresh_seconds, io_seconds, startup_seconds = {}, {}, {}, {}
    for name, row in runs.items():
        activity = {
            "extraction",
            "fit",
            "score",
            "allocate",
            "candidate_other",
            "refresh_transaction",
        }
        updates = [
            step["wall"]
            for step in row["timing_rows"]
            if "optimizer" in step
            and "refresh_transaction" not in step
            and "checkpoint" not in step
        ]
        if not updates:
            raise ValueError(f"missing clean pilot update timings for {name}")
        update_seconds[name] = max(updates)
        refresh_seconds[name] = math.fsum(
            row["timing"]["phase_seconds"][key] for key in activity
        )
        io_seconds[name] = row["timing"]["phase_seconds"]["checkpoint"]
        startup_seconds[name] = row["timing"]["phase_seconds"]["startup"]
    replay_arms = [a["id"] for a in config["arms"] if a["mode"] in REFRESH_MODES]
    replay_updates = horizon - config["replay"]["step"]
    adamw = "restarted_adamw"
    counts = {
        "warm_updates": n * horizon,
        "warm_replay_updates": n * (horizon // 2),
        "continuation_updates": n * horizon * len(runs),
        "replay_updates": replay_updates * len(replay_arms),
        "continuation_evaluations": n * len(runs) * len(config["evaluation_steps"]),
        "replay_evaluations": len(replay_arms)
        * sum(s > config["replay"]["step"] for s in config["evaluation_steps"]),
        "shared_startup_events": n,
        "scheduled_refreshes": n
        * len(replay_arms)
        * (len(config["calibration_steps"]) - 1),
        "replay_refreshes": len(replay_arms)
        * sum(s > config["replay"]["step"] for s in config["calibration_steps"]),
    }
    components = {
        "warm_updates_and_replay": (
            counts["warm_updates"] + counts["warm_replay_updates"]
        )
        * update_seconds[adamw],
        "continuation_updates": n * horizon * sum(update_seconds.values()),
        "continuation_replay_updates": replay_updates
        * sum(update_seconds[a] for a in replay_arms),
        "full_validation": (
            counts["continuation_evaluations"] + counts["replay_evaluations"]
        )
        * validation_seconds,
        "initial_calibration": n * shared["timing"]["elapsed_seconds"],
        "scheduled_calibration": n
        * (len(config["calibration_steps"]) - 1)
        * sum(refresh_seconds.values()),
        "replay_calibration": sum(
            s > config["replay"]["step"] for s in config["calibration_steps"]
        )
        * sum(refresh_seconds.values()),
        "startup": (n + 1) * sum(startup_seconds.values())
        + 2 * n * startup_seconds[adamw],
        "checkpoint": n
        * (
            2 * io_seconds[adamw]
            + io_seconds[adamw]
            + sum(io_seconds.values())
            + sum(io_seconds[a] for a in replay_arms)
        )
        + sum(io_seconds[a] for a in replay_arms),
        "report_and_audit": reporting_seconds,
    }
    elapsed = (
        math.fsum(components.values()) * settings["safety_multiplier"]
        + settings["fixed_overhead_seconds"]
    )
    rss = max(
        validation["peak_rss_bytes"], *(row["peak_rss_bytes"] for row in runs.values())
    )
    limits = config["limits"]
    feasible = (
        elapsed <= limits["wall_seconds"]
        and rss < limits["rss_bytes"]
        and artifact_bytes <= min(disk_free, limits["artifact_bytes"])
    )
    return {
        "status": "READY" if feasible else "BLOCKED",
        "counts": counts,
        "phase_seconds": components,
        "safety_multiplier": settings["safety_multiplier"],
        "fixed_overhead_seconds": settings["fixed_overhead_seconds"],
        "estimated_wall_seconds": elapsed,
        "validation_seconds_per_full_pass": validation_seconds,
        "validation_sample_median_seconds": median(validation["batch_seconds"]),
        "update_upper_seconds_by_arm": update_seconds,
        "refresh_seconds_by_arm": refresh_seconds,
        "peak_isolated_rss_bytes": rss,
        "estimated_artifact_bytes": artifact_bytes,
        "available_disk_bytes": disk_free,
        "limits": limits,
    }


@contextmanager
def worker_failure(directory, name):
    """Preserve failures before the worker can produce its normal result."""
    try:
        yield
    except BaseException as exc:
        directory.mkdir(parents=True, exist_ok=True)
        _publish_manifest(
            directory / name,
            {
                "schema": RUN_SCHEMA,
                "status": "RESOURCE_STOPPED"
                if isinstance(exc, ResourceStop)
                else "FAILED",
                "reason": f"{type(exc).__name__}: {exc}",
            },
        )
        raise
