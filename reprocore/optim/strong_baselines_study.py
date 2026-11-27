"""Sequential Task 018 continuations, numeric diagnostics and checkpoint replay."""

import math
import random
import shutil
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.optim import AdamW
from torch.utils.data import TensorDataset

from reprocore.analysis.gradients import projection_weights
from reprocore.analysis.reproducibility import _batch, write_report
from reprocore.data.wikitext import sha256_file
from reprocore.models.transformer import Transformer, TransformerConfig
from reprocore.training.checkpoint import capture_rng
from reprocore.training.config import TrainingConfig
from reprocore.training.trainer import _batch_loss, _check_gradients

from . import optimizer_study as legacy
from .checkpoint import CPU, model_hashes, restore_snapshot, same_state, save_snapshot
from .fixed_subspace import ColumnIsotropicProjectedAdamW, adamw_options
from .independent_seed_inputs import seed_config
from .pilot import Arm, _evaluation, _verify_memory, _without_timings
from .strong_baselines_inputs import (
    all_finite,
    fetch_bases,
    read_source_model,
    schedule_indices,
)
from .strong_baselines_optim import (
    FullGradientFirstOrder,
    ResidualTailOnly,
    random_basis,
)

CONTROL_CLASSES = (ResidualTailOnly, FullGradientFirstOrder)


def new_arm(model, spec, bases, settings, tail_scale):
    parameters = {name: p for name, p in model.named_parameters() if p.requires_grad}
    names = tuple(projection_weights(model))
    mode = spec["mode"]
    if mode in {"adaptive", "tail_only"} and (
        bases is None or bases.keys() != set(names)
    ):
        raise ValueError("missing or unexpected basis parameter names")
    if mode == "adaptive":
        optimizer = ColumnIsotropicProjectedAdamW(
            model, bases, settings, tail_scale=tail_scale
        )
    elif mode == "tail_only":
        optimizer = ResidualTailOnly(model, bases, settings, tail_scale=tail_scale)
    elif mode == "first_order":
        optimizer = FullGradientFirstOrder(
            model, names, settings, selected_lr=spec["selected_lr"]
        )
    elif mode == "adamw":
        optimizer = AdamW(parameters.values(), **adamw_options(settings))
    else:
        raise ValueError(f"unrecognized optimizer mode {mode}")
    return Arm(model, optimizer, parameters, names)


def memory(arm, mode, bases, config, step):
    optimizer = arm.optimizer
    measured = (
        optimizer.memory() if isinstance(optimizer, CONTROL_CLASSES) else arm.memory()
    )
    measured["model_parameter_bytes"] = sum(
        p.untyped_storage().nbytes() for p in arm.parameters.values()
    )
    limits = config["memory"]
    expected = limits[f"{mode}_bytes"]
    try:
        if measured["model_parameter_bytes"] != limits["model_bytes"]:
            raise ValueError("model storage differs")
        if step and measured["total_state_bytes"] != expected:
            raise ValueError(
                f"expected {expected} optimizer bytes, measured {measured['total_state_bytes']}"
            )
        states = optimizer.state_dict()
        if step and mode in {"adaptive", "adamw"}:
            _verify_memory(
                arm, measured, config["selection"]["rank"], projected=mode == "adaptive"
            )
        selected = states.get("selected", {})
        stored_bases = (
            {name: state["basis"] for name, state in selected.items()}
            if mode == "adaptive"
            else states.get("bases", {})
        )
        if not same_state(stored_bases, bases or {}):
            raise ValueError("optimizer fixed basis values differ")
        ordinary = states if mode == "adamw" else states["common"] or {"state": {}}
        if step == 0:
            if ordinary["state"] or any(
                s["exp_avg"].count_nonzero() or s["exp_avg_sq"].count_nonzero()
                for s in selected.values()
            ):
                raise ValueError("initial optimizer moments were not fresh")
        else:
            records = measured["parameters"]
            desired = set(arm.parameters) - (
                set(arm.selected_names)
                if mode in {"first_order", "tail_only"}
                else set()
            )
            if mode == "tail_only":
                desired.update(arm.selected_names)
            if records.keys() != desired:
                raise ValueError("optimizer parameter state is incomplete")
            if mode in {"tail_only", "first_order"}:
                for name, record in records.items():
                    tensors = record["tensors"]
                    if name in arm.selected_names:
                        if tensors.keys() != {"basis"} or record["path"] != "selected":
                            raise ValueError("unnecessary selected optimizer state")
                    else:
                        p = arm.parameters[name]
                        if (
                            record["path"] != "common"
                            or tensors.keys() != {"exp_avg", "exp_avg_sq", "step"}
                            or any(
                                tensors[key]["shape"] != list(p.shape)
                                for key in ("exp_avg", "exp_avg_sq")
                            )
                            or any(
                                t["dtype"] != "torch.float32" for t in tensors.values()
                            )
                            or tensors["step"]["shape"] != []
                        ):
                            raise ValueError(
                                "unexpected common optimizer tensor schema"
                            )
        if any(
            s["step"].item() != step
            for s in (*selected.values(), *ordinary["state"].values())
        ):
            raise ValueError("optimizer step counter differs")
        if not all_finite(states):
            raise legacy.InvalidRun("nonfinite_state", "nonfinite optimizer state")
    except ValueError as exc:
        if isinstance(exc, legacy.InvalidRun):
            raise
        raise legacy.InvalidRun("state_memory_mismatch", str(exc)) from exc
    return measured


def _squared_norm(tensor):
    return tensor.square().sum(dtype=torch.float64).item()


@torch.no_grad()
def diagnostics(arm, mode, before, bases, settings, tail_scale, step):
    delta_sq = sum(
        _squared_norm(p - before[name]) for name, p in arm.parameters.items()
    )
    clipped_sq = sum(_squared_norm(p.grad) for p in arm.parameters.values())
    selected = {name: arm.parameters[name].grad for name in arm.selected_names}
    selected_sq = sum(_squared_norm(grad) for grad in selected.values())
    numbers = {
        "gradient_norm_after_clip": math.sqrt(clipped_sq),
        "selected_gradient_norm_after_clip": math.sqrt(selected_sq),
        "net_parameter_update_norm_including_decay": math.sqrt(delta_sq),
    }
    if bases:
        projected_sq = residual_sq = adaptive_update_sq = 0.0
        beta1, beta2 = settings.betas
        state = arm.optimizer.state_dict()["selected"] if mode == "adaptive" else {}
        for name, grad in selected.items():
            basis = bases[name]
            projected = basis.T @ grad
            projected_sq += _squared_norm(projected)
            residual_sq += _squared_norm(torch.addmm(grad, basis, projected, alpha=-1))
            if mode == "adaptive":
                first = state[name]["exp_avg"] / (1 - beta1**step)
                denom = (
                    state[name]["exp_avg_sq"]
                    .sqrt()
                    .div_(math.sqrt(1 - beta2**step))
                    .add_(settings.epsilon)
                )
                adaptive_update_sq += _squared_norm(basis @ (first / denom))
        adaptive_norm = settings.learning_rate * math.sqrt(adaptive_update_sq)
        tail_norm = settings.learning_rate * tail_scale * math.sqrt(residual_sq)
        direction_norm = math.hypot(adaptive_norm, tail_norm)
        numbers.update(
            projected_gradient_norm=math.sqrt(projected_sq),
            residual_gradient_norm=math.sqrt(residual_sq),
            projected_update_norm=adaptive_norm,
            residual_update_norm=tail_norm,
            selected_update_norm_excluding_decay=direction_norm,
            projected_update_fraction=adaptive_norm / direction_norm
            if direction_norm
            else 0.0,
        )
    if not all(math.isfinite(value) for value in numbers.values()):
        raise legacy.InvalidRun(
            "nonfinite_update",
            f"nonfinite gradient or update diagnostics at step {step}",
        )
    return numbers


def advance(
    arm,
    training,
    validation,
    batches,
    spec,
    bases,
    config,
    result,
    *,
    completed,
    stop,
    budget,
):
    continuation = config["continuation"]
    settings = TrainingConfig(**continuation["training"])
    mode = spec["mode"]
    tail = continuation["tail_scale"]
    for step in range(completed + 1, stop + 1):
        indices = batches[step - 1]
        started = perf_counter()
        arm.optimizer.zero_grad(set_to_none=True)
        loss, train_loss = _batch_loss(
            arm.model, _batch(training, indices), CPU, f"training step {step}"
        )
        loss.backward()
        forward_backward = perf_counter() - started
        if missing := [name for name, p in arm.parameters.items() if p.grad is None]:
            raise legacy.InvalidRun(
                "unexpected_missing_parameter",
                f"missing parameter gradients at step {step}: {missing}",
            )
        started = perf_counter()
        try:
            gradient_norm = _check_gradients(arm.model, settings.grad_clip_norm, step)
        except RuntimeError as exc:
            raise legacy.InvalidRun("nonfinite_gradient", str(exc)) from exc
        clipping = perf_counter() - started
        started = perf_counter()
        before = {name: p.detach().clone() for name, p in arm.parameters.items()}
        diagnostic_pre = perf_counter() - started
        started = perf_counter()
        arm.optimizer.step()
        optimizer_seconds = perf_counter() - started
        started = perf_counter()
        norms = diagnostics(arm, mode, before, bases, settings, tail, step)
        if mode == "first_order":
            norms["selected_update_norm_excluding_decay"] = (
                spec["selected_lr"] * norms["selected_gradient_norm_after_clip"]
            )
        diagnostic_seconds = diagnostic_pre + perf_counter() - started
        result["training"].append(
            {
                "step": step,
                "window_indices": list(indices),
                "train_loss": train_loss,
                "gradient_norm_before_clip": gradient_norm,
                **norms,
                "nonfinite_gradient_incidence": 0,
                "nonfinite_update_incidence": 0,
                "forward_backward_seconds": forward_backward,
                "clipping_seconds": clipping,
                "optimizer_seconds": optimizer_seconds,
                "diagnostic_seconds": diagnostic_seconds,
                "update_compute_seconds": forward_backward
                + clipping
                + optimizer_seconds,
            }
        )
        if step == 1 or step == settings.max_steps:
            result["memory"][str(step)] = memory(arm, mode, bases, config, step)
        if step in continuation["evaluation_steps"]:
            result["validation"].append(_evaluation(arm, validation, step))
        if step == 1 or step % 10 == 0:
            budget()


def run_result(spec):
    return {
        "spec": spec,
        "status": "incomplete",
        "training": [],
        "validation": [],
        "memory": {},
        "replay": None,
    }


def timing(result, elapsed):
    return {
        **{
            key: sum(row[key] for row in result["training"])
            for key in (
                "forward_backward_seconds",
                "clipping_seconds",
                "optimizer_seconds",
                "diagnostic_seconds",
                "update_compute_seconds",
            )
        },
        "evaluation_seconds": sum(row["seconds"] for row in result["validation"]),
        "wall_seconds": elapsed,
        "process_peak_rss_bytes": legacy.peak_rss_bytes(),
    }


def resource_budget(output, config, started, prior_seconds):
    runtime = config["runtime"]
    if (
        perf_counter() - started + prior_seconds > runtime["max_wall_seconds"]
        or legacy.peak_rss_bytes() > runtime["max_rss_bytes"]
        or shutil.disk_usage(output).free < runtime["max_artifact_bytes"]
    ):
        raise legacy.InvalidRun(
            "resource_limit", "Task 018 wall-time, process RSS or disk ceiling reached"
        )


def synthetic_profile(config):
    """Profile full architecture on synthetic tokens with each variant, sequentially."""
    runtime = config["runtime"]
    started = perf_counter()
    generator = torch.Generator(device=CPU).manual_seed(runtime["cpu_rng_seed"])
    continuation = config["continuation"]
    steps = runtime["profile_training_steps_per_variant"]
    batch_size = continuation["batch_size"]
    val_batches = runtime["profile_validation_batches"]
    model_config = TransformerConfig(**config["architecture"])
    tokens = torch.randint(
        model_config.vocab_size,
        (max(steps, val_batches) * batch_size, model_config.context_length + 1),
        generator=generator,
    )
    dataset = TensorDataset(tokens[:, :-1], tokens[:, 1:])
    batches = tuple(
        tuple(range(i * batch_size, (i + 1) * batch_size)) for i in range(steps)
    )
    validation = torch.utils.data.DataLoader(
        dataset, batch_size=batch_size, shuffle=False, generator=generator
    )
    settings = TrainingConfig(**continuation["training"])
    per_mode = {}
    for mode in ("adaptive", "tail_only", "first_order", "adamw"):
        model = Transformer(model_config)
        bases = (
            {
                name: random_basis(
                    weight.size(0),
                    config["selection"]["rank"],
                    basis_seed=250,
                    initialization_seed=186,
                    parameter=name,
                )
                for name, weight in projection_weights(model).items()
            }
            if mode in {"adaptive", "tail_only"}
            else None
        )
        spec = {"mode": mode, "selected_lr": 0.003 if mode == "first_order" else None}
        arm = new_arm(model, spec, bases, settings, continuation["tail_scale"])
        result = run_result(spec)
        profile_config = {
            **config,
            "continuation": {**continuation, "evaluation_steps": []},
        }
        start = perf_counter()
        advance(
            arm,
            dataset,
            None,
            batches,
            spec,
            bases,
            profile_config,
            result,
            completed=0,
            stop=steps,
            budget=lambda: None,
        )
        train_wall = perf_counter() - start
        evaluation = _evaluation(arm, validation, 0)
        per_mode[mode] = {
            "seconds_per_update_including_diagnostics": train_wall / steps,
            "seconds_per_validation_batch": evaluation["seconds"] / val_batches,
            "peak_rss_bytes_so_far": legacy.peak_rss_bytes(),
        }
        del arm, model

    validation_batches = math.ceil(
        config["validation_target_tokens"] / (model_config.context_length * batch_size)
    )
    evaluation_count = len(continuation["evaluation_steps"])
    run_counts = {"adaptive": 18, "tail_only": 18, "first_order": 9, "adamw": 3}
    replay_counts = {"adaptive": 3, "tail_only": 1, "first_order": 1, "adamw": 1}
    replay_step = config["replay"]["interruption_step"]
    horizon = settings.max_steps
    estimate = sum(
        (run_counts[mode] * horizon + replay_counts[mode] * (horizon - replay_step))
        * row["seconds_per_update_including_diagnostics"]
        + (
            run_counts[mode] * evaluation_count
            + replay_counts[mode]
            * sum(step > replay_step for step in continuation["evaluation_steps"])
        )
        * validation_batches
        * row["seconds_per_validation_batch"]
        for mode, row in per_mode.items()
    )
    wall = perf_counter() - started
    guarded = (
        estimate * runtime["profile_safety_multiplier"]
        + runtime["profile_fixed_overhead_allowance_seconds"]
        + config["pre_outcome_preparation_seconds"]
        + wall
    )
    rss = legacy.peak_rss_bytes()
    return {
        "synthetic_only": True,
        "wall_seconds": wall,
        "per_variant": per_mode,
        "estimated_unpadded_seconds": estimate,
        "estimated_total_seconds_with_safety_allowance": guarded,
        "estimated_peak_process_rss_bytes": rss,
        "process_peak_rss_bytes": rss,
        "artifact_budget_bytes": runtime["max_artifact_bytes"],
        "within_limits": guarded <= runtime["max_wall_seconds"]
        and rss <= runtime["max_rss_bytes"],
        "validation_batches_per_full_evaluation": validation_batches,
    }


def _snapshot(path, digest):
    if sha256_file(path) != digest:
        raise ValueError("replay snapshot hash differs")
    return torch.load(path, map_location=CPU, weights_only=True)


def _restore_arm(path, arm, identity, digest, max_steps):
    restore = (
        arm.optimizer.restore if isinstance(arm.optimizer, CONTROL_CLASSES) else None
    )
    return restore_snapshot(
        path, arm, identity, digest, max_steps=max_steps, restore_optimizer=restore
    )


def _restore_checks(arm, payload):
    optimizer = arm.optimizer.state_dict()

    def bases(state):
        return state.get(
            "bases",
            {
                name: tensors["basis"]
                for name, tensors in state.get("selected", {}).items()
            },
        )

    return {
        "model_tensors": same_state(arm.model.state_dict(), payload["model"]),
        "optimizer_state_and_counters": same_state(optimizer, payload["optimizer"]),
        "frozen_bases": same_state(bases(optimizer), bases(payload["optimizer"])),
        "rng": same_state(capture_rng(CPU), payload["rng"]),
    }


def run_arm(
    directory,
    spec,
    factory,
    bases,
    training,
    validation,
    batches,
    config,
    identity,
    budget,
    result,
):
    settings = TrainingConfig(**config["continuation"]["training"])
    horizon = settings.max_steps
    interruption = config["replay"]["interruption_step"]
    tail = config["continuation"]["tail_scale"]

    def make():
        return new_arm(factory(), spec, bases, settings, tail)

    result["identity"] = identity
    arm = make()
    if model_hashes(arm.model) != identity["initial_model_tensor_sha256"]:
        raise legacy.InvalidRun(
            "initial_model_mismatch", "starting model tensors differ"
        )
    seed = config["runtime"]["cpu_rng_seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    result["memory"]["0"] = memory(arm, spec["mode"], bases, config, 0)
    result["validation"].append(_evaluation(arm, validation, 0))
    if spec["replay"]:
        advance(
            arm,
            training,
            validation,
            batches,
            spec,
            bases,
            config,
            result,
            completed=0,
            stop=interruption,
            budget=budget,
        )
        cut = directory / "step-40.pt"
        result["interruption_sha256"] = save_snapshot(cut, arm, identity, interruption)
    completed = interruption if spec["replay"] else 0
    advance(
        arm,
        training,
        validation,
        batches,
        spec,
        bases,
        config,
        result,
        completed=completed,
        stop=horizon,
        budget=budget,
    )
    legacy.verify_schedule(
        result,
        batches,
        config["continuation"]["evaluation_steps"],
        config["validation_target_tokens"],
    )
    final = directory / "step-80.pt"
    result["endpoint_sha256"] = save_snapshot(final, arm, identity, horizon)
    del arm

    if spec["replay"]:
        replay_started = perf_counter()
        replay = run_result(spec)
        audit = result["replay"] = {
            "status": "incomplete",
            "interruption_step": interruption,
        }
        try:
            arm = make()
            random.seed(seed + 1)
            np.random.seed(seed + 1)
            torch.manual_seed(seed + 1)
            restored = _restore_arm(
                cut, arm, identity, result["interruption_sha256"], horizon
            )
            audit["restored"] = {
                "step": restored == interruption,
                **_restore_checks(arm, _snapshot(cut, result["interruption_sha256"])),
            }
            if not all(audit["restored"].values()):
                raise ValueError("restored interruption state differs")
            advance(
                arm,
                training,
                validation,
                batches,
                spec,
                bases,
                config,
                replay,
                completed=restored,
                stop=horizon,
                budget=budget,
            )
            audit["endpoint"] = {
                **_restore_checks(arm, _snapshot(final, result["endpoint_sha256"])),
                "training_rows": _without_timings(replay["training"])
                == _without_timings(result["training"][interruption:]),
                "validation_rows": _without_timings(replay["validation"])
                == _without_timings(
                    [row for row in result["validation"] if row["step"] > interruption]
                ),
                "endpoint_state_schema": replay["memory"][str(horizon)]
                == result["memory"][str(horizon)],
            }
            if not all(audit["endpoint"].values()):
                raise ValueError("replayed endpoint state or metrics differ")
            audit["status"] = "exact"
        except legacy.RUN_ERRORS as exc:
            audit.update(status="failed", failure=legacy.failure(exc, "replay_failure"))
            raise legacy.InvalidRun("replay_failure", str(exc)) from exc
        finally:
            audit["timing"] = timing(replay, perf_counter() - replay_started)
    result["status"] = "valid"


def execute_grid(output, config, digest, assets, experiment, corpus, budget):
    directory = output / "runs"
    directory.mkdir()
    runs = {}
    specs = assets["design.json"]["runs"]
    records = assets["model_provenance.json"]
    manifests = assets["basis_manifest.json"]
    validation = legacy._validation_loader(corpus, config["continuation"]["batch_size"])
    batches = schedule_indices(assets["schedule_234.json"])
    stop = None
    for spec in specs:
        name = spec["id"]
        run_dir = directory / name
        run_dir.mkdir()
        result = runs[name] = run_result(spec)
        write_report(run_dir / "attempt.json", spec)
        run_started = perf_counter()
        if stop is None:
            try:
                budget()
                source = records[str(spec["seed"])]
                basis_key = spec["basis_key"]
                record = manifests[basis_key] if basis_key else None
                if record is not None and record["status"] != "valid":
                    result.update(status="blocked", failure=record["failure"])
                else:
                    bases = (
                        fetch_bases(output, config, record, spec["selector"])
                        if record
                        else None
                    )
                    identity = {
                        "run": spec,
                        "protocol_sha256": digest,
                        "schedule_sha256": config["artifact_sha256"][
                            "schedule_234.json"
                        ],
                        "warm_checkpoint_sha256": source["sha256"],
                        "initial_model_tensor_sha256": source["model_tensor_sha256"],
                        "basis_tensor_sha256": record["tensors"][spec["selector"]]
                        if record
                        else None,
                    }

                    def factory(source=source):
                        return read_source_model(
                            seed_config(experiment, source),
                            Path(source["path"]),
                            source,
                        )[0]

                    run_arm(
                        run_dir,
                        spec,
                        factory,
                        bases,
                        corpus.datasets["train"],
                        validation,
                        batches,
                        config,
                        identity,
                        budget,
                        result,
                    )
            except (KeyboardInterrupt, *legacy.RUN_ERRORS) as exc:
                error = legacy.failure(exc, "incomplete_run")
                result.update(status="invalid", failure=error)
                if "nonfinite" in error["code"]:
                    result["numerical_failure_incidence"] = 1
                if error["code"] == "resource_limit" or isinstance(
                    exc, KeyboardInterrupt
                ):
                    stop = error
        else:
            result.update(status="blocked", failure=stop)
        result["timing"] = timing(result, perf_counter() - run_started)
        if result["replay"] is not None:
            result["timing"]["wall_seconds_excluding_replay"] = (
                result["timing"]["wall_seconds"]
                - result["replay"]["timing"]["wall_seconds"]
            )
        else:
            result["timing"]["wall_seconds_excluding_replay"] = result["timing"][
                "wall_seconds"
            ]
        write_report(run_dir / "result.json", result)
        print(f"{name}: {result['status']}", flush=True)
        if result.get("failure", {}).get("code") == "replay_failure":
            try:
                budget()
            except legacy.InvalidRun as exc:
                stop = legacy.failure(exc, "resource_limit")
    return runs
