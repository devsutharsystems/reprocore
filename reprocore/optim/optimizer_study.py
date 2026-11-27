"""Frozen crossed CPU evaluation using the Task 012 optimizer and training path."""

import json
import math
import random
import resource
import sys
from dataclasses import asdict
from hashlib import sha256
from itertools import product
from pathlib import Path
from time import perf_counter, process_time

import torch
from torch.utils.data import DataLoader

from reprocore.analysis.gradients import projection_weights
from reprocore.analysis.multiseed import _verified_json
from reprocore.analysis.reproducibility import write_report
from reprocore.data.wikitext import sha256_file
from reprocore.training.config import TrainingConfig

from . import pilot
from .checkpoint import (
    CPU,
    FORMAT,
    model_hashes,
    restore_snapshot,
    same_state,
    save_snapshot,
)
from .fixed_subspace import (
    ColumnIsotropicProjectedAdamW,
    FixedSubspaceAdamW,
    adamw_options,
)

PROJECTED = pilot.METHODS[:2]
REFERENCE = pilot.METHODS[-1]
RUN_ERRORS = (
    OSError,
    ValueError,
    TypeError,
    KeyError,
    RuntimeError,
    FloatingPointError,
)


class InvalidRun(ValueError):
    def __init__(self, code: str, detail: str):
        super().__init__(detail)
        self.code = code


def failure(exc: Exception, default: str) -> dict:
    detail = str(exc)
    if isinstance(exc, InvalidRun):
        code = exc.code
    elif isinstance(exc, FileNotFoundError) and default == "checkpoint_provenance":
        code = "missing_checkpoint" if Path(exc.filename).suffix == ".pt" else default
    elif "nonfinite loss" in detail or "perplexity is nonfinite" in detail:
        code = "nonfinite_loss"
    elif "nonfinite" in detail and "gradient" in detail:
        code = "nonfinite_gradient"
    elif "missing parameter gradients" in detail:
        code = "unexpected_missing_parameter"
    else:
        code = default
    return {"code": code, "type": type(exc).__name__, "detail": detail}


def peak_rss_bytes() -> int:
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return value if sys.platform == "darwin" else value * 1024


def run_id(seed: int, plan: str | None, schedule: str, method: str) -> str:
    prefix = f"seed-{seed}" if plan is None else f"seed-{seed}-plan-{plan}"
    return f"{prefix}-schedule-{schedule}-{method}"


def crossed_blocks(protocol: dict) -> list[dict]:
    rows = []
    for checkpoint, plan, schedule in product(
        protocol["checkpoints"],
        protocol["selection"]["plans"],
        protocol["continuation"]["schedules"],
    ):
        seed = checkpoint["initialization_seed"]
        rows.append(
            {
                "block_id": f"seed-{seed}-plan-{plan}-schedule-{schedule}",
                "initialization_seed": seed,
                "shuffle_seed": checkpoint["shuffle_seed"],
                "plan": plan,
                "calibration_seed": protocol["selection"]["plans"][plan],
                "schedule": schedule,
                "continuation_seed": protocol["continuation"]["schedules"][schedule],
                "runs": {
                    method: run_id(
                        seed, plan if method in PROJECTED else None, schedule, method
                    )
                    for method in pilot.METHODS
                },
            }
        )
    return rows


def freeze_plans(corpus, protocol: dict) -> tuple[dict, dict]:
    """Draw exactly once per plan and record data-only screening failures."""
    dataset = corpus.datasets["train"]
    fingerprint = corpus.source.corpus_fingerprint
    size = protocol["selection"]["batch_size"]
    used_documents, used_contexts, excluded_indices = set(), set(), set()
    calibration = {}
    for plan, seed in protocol["selection"]["plans"].items():
        rng = random.Random(seed)
        pool = [
            i
            for i, article in enumerate(dataset.articles)
            if article.document_id not in used_documents
        ]
        entries, failures = [], []
        if len(pool) < 2 * size:
            failures.append(
                f"expected {2 * size} unused training articles, found {len(pool)}"
            )
        else:
            for article_idx in rng.sample(pool, 2 * size):
                index = rng.choice(dataset.document_indices(article_idx))
                entry = dataset.example_record(index)
                lo, hi = entry["token_start"], entry["token_end_exclusive"]
                # Article windows stride by context+target. The final target is
                # the only position where EOD can occur.
                context = dataset.articles[article_idx].content[lo : hi - 1]
                digest = sha256(context).hexdigest()
                if digest in used_contexts:
                    failures.append(
                        f"duplicate context at train window {index}: {digest}"
                    )
                if entry["document_id"] in used_documents:
                    failures.append(f"reused source document at train window {index}")
                entries.append({**entry, "context_sha256": digest})
                used_documents.add(entry["document_id"])
                used_contexts.add(digest)
                excluded_indices.add(index)
        calibration[plan] = {
            "schema_version": 1,
            "plan": plan,
            "seed": seed,
            "split": "train",
            "corpus_fingerprint": fingerprint,
            "context_length": corpus.context_length,
            "eligible_article_count": len(pool),
            "pairs": [{"batch_a": entries[:size], "batch_b": entries[size:]}],
            "status": "invalid" if failures else "valid",
            "failures": failures,
        }
    settings = protocol["continuation"]
    size = settings["batch_size"]
    pool = [i for i in range(len(dataset)) if i not in excluded_indices]
    schedules = {}
    for schedule, seed in settings["schedules"].items():
        indices = random.Random(seed).sample(
            pool, settings["training"]["max_steps"] * size
        )
        schedules[schedule] = {
            "schema_version": 1,
            "schedule": schedule,
            "seed": seed,
            "split": "train",
            "corpus_fingerprint": fingerprint,
            "context_length": corpus.context_length,
            "excluded_window_indices": sorted(excluded_indices),
            "batches": [
                [dataset.example_record(i) for i in indices[start : start + size]]
                for start in range(0, len(indices), size)
            ],
        }
    return calibration, schedules


def verified_model(protocol, checkpoint, task008_dir, corpus_dir, full_manifest):
    source = {**protocol["source"], **checkpoint}
    _verified_json(
        task008_dir / "sampling_plan.json", source["task008_sampling_plan_sha256"]
    )
    model, corpus, record = pilot.load_inputs(
        {**protocol, "source": source}, task008_dir, corpus_dir, full_manifest
    )
    dataset = protocol["dataset"]
    count = sum(p.numel() for p in model.parameters())
    if (
        asdict(model.config) != protocol["model"]
        or count != protocol["model_parameter_count"]
        or record["task008_config"]["tokenizer"] != dataset["tokenizer"]
        or record["completed_step"] != source["step"]
    ):
        raise InvalidRun(
            "checkpoint_provenance", "architecture, count, tokenizer or step differs"
        )
    if {name: list(p.shape) for name, p in projection_weights(model).items()} != (
        protocol["selection"]["eligible_matrices"]
    ):
        raise InvalidRun(
            "unexpected_missing_parameter", "eligible parameter names or shapes differ"
        )
    if (
        set(corpus.datasets) != {"train", "validation"}
        or any(
            corpus.manifest[key] != dataset[key]
            for key in (
                "source",
                "revision",
                "corpus_fingerprint",
                "train_validation_fingerprint",
                "max_documents_per_split",
                "max_bytes_per_document",
            )
        )
        or len(corpus.datasets["train"]) != dataset["train_windows"]
        or len(corpus.datasets["validation"]) != dataset["validation_windows"]
        or len(corpus.datasets["validation"]) * corpus.context_length
        != dataset["validation_target_tokens"]
    ):
        raise InvalidRun(
            "corpus_provenance", "prepared train/validation corpus differs"
        )
    return (
        model,
        corpus,
        {
            **record,
            **checkpoint,
            "model_parameter_count": count,
            "model_parameter_bytes": sum(
                p.numel() * p.element_size() for p in model.parameters()
            ),
            "model_tensor_sha256": model_hashes(model),
            "model_tensor_schema": {
                name: {"shape": list(value.shape), "dtype": str(value.dtype)}
                for name, value in model.state_dict().items()
            },
        },
    )


def verify_checkpoints(protocol: dict, paths: tuple) -> tuple[dict, object]:
    verification, corpus = {}, None
    for checkpoint in protocol["checkpoints"]:
        key = str(checkpoint["initialization_seed"])
        try:
            model, corpus, record = verified_model(protocol, checkpoint, *paths)
            verification[key] = {"status": "valid", **record}
            del model
        except RUN_ERRORS as exc:
            verification[key] = {
                "status": "invalid",
                **checkpoint,
                "failure": failure(exc, "checkpoint_provenance"),
            }
    # Match JSON after round-tripping tuples in historical configurations.
    return json.loads(json.dumps(verification)), corpus


def freeze(
    output: Path, config: Path, paths: tuple, revision: dict, environment: dict
) -> str:
    protocol = json.loads(config.read_bytes())
    if protocol["schema_version"] != 1 or protocol["git_head"] != revision["git_head"]:
        raise ValueError("protocol schema or starting Git HEAD differs")
    output.mkdir(parents=True, exist_ok=False)
    verification, corpus = verify_checkpoints(protocol, paths)
    artifacts = {
        "checkpoint_verification.json": verification,
        "design.json": {"blocks": crossed_blocks(protocol)},
    }
    if corpus is not None:
        calibration, schedules = freeze_plans(corpus, protocol)
        artifacts.update(
            {
                "dataset_manifest.json": corpus.manifest,
                **{
                    f"calibration_{name}.json": value
                    for name, value in calibration.items()
                },
                **{f"schedule_{name}.json": value for name, value in schedules.items()},
            }
        )
    for name, artifact in artifacts.items():
        write_report(output / name, artifact)
    frozen = output / "protocol.json"
    digest_map = {name: sha256_file(output / name) for name in artifacts}
    write_report(
        frozen,
        {
            **protocol,
            "versioned_config_sha256": sha256_file(config),
            "source_revision": revision,
            "environment": environment,
            "frozen_artifact_sha256": digest_map,
        },
    )
    digest = sha256_file(frozen)
    (output / "protocol.sha256").write_text(
        f"{digest}  protocol.json\n", encoding="utf-8"
    )
    if any(record["status"] != "valid" for record in verification.values()):
        raise ValueError(
            "checkpoint or corpus prerequisite failed; see checkpoint_verification.json"
        )
    return digest


def load_frozen(output: Path, paths: tuple, revision: dict, environment: dict):
    digest = (output / "protocol.sha256").read_text(encoding="utf-8").split()[0]
    protocol = _verified_json(output / "protocol.json", digest)
    if (
        protocol["source_revision"] != revision
        or protocol["environment"] != environment
    ):
        raise ValueError("source revision or execution environment differs from freeze")
    artifacts = {
        name: _verified_json(output / name, checksum)
        for name, checksum in protocol["frozen_artifact_sha256"].items()
    }
    verified, corpus = verify_checkpoints(protocol, paths)
    if (
        verified != artifacts["checkpoint_verification.json"]
        or any(record["status"] != "valid" for record in verified.values())
        or corpus.manifest != artifacts["dataset_manifest.json"]
    ):
        raise ValueError(
            "historical checkpoint or corpus provenance failed reverification"
        )
    calibration, schedules = freeze_plans(corpus, protocol)
    if (
        crossed_blocks(protocol) != artifacts["design.json"]["blocks"]
        or any(
            value != artifacts[f"calibration_{name}.json"]
            for name, value in calibration.items()
        )
        or any(
            value != artifacts[f"schedule_{name}.json"]
            for name, value in schedules.items()
        )
    ):
        raise ValueError("deterministic frozen design or window definitions differ")
    return protocol, digest, artifacts


def _ordinary_groups(state: dict, names: tuple[str, ...], options: dict) -> dict:
    if len(state["param_groups"]) != 1:
        raise InvalidRun("invalid_optimizer_state", "expected a single AdamW group")
    group = state["param_groups"][0]
    if list(range(len(names))) != group["params"] or any(
        group[key] != value for key, value in options.items()
    ):
        raise InvalidRun(
            "invalid_optimizer_state", "AdamW parameter count or settings differ"
        )
    expected = {
        "amsgrad": False,
        "maximize": False,
        "capturable": False,
        "differentiable": False,
        "fused": None,
    }
    if any(group[key] != value for key, value in expected.items()):
        raise InvalidRun(
            "invalid_optimizer_state", "AdamW has unexpected group options"
        )
    return state["state"]


def audit_state(arm, bases, settings, tail, completed):
    """Check unique update paths, zero-start and finite state at every step."""
    state = arm.optimizer.state_dict()
    options = adamw_options(settings)
    selected = (
        state["selected"] if isinstance(arm.optimizer, FixedSubspaceAdamW) else {}
    )
    if bases is not None:
        common_names = tuple(name for name in arm.parameters if name not in bases)
        if (
            tuple(bases) != tuple(arm.selected_names)
            or set(selected) != set(bases)
            or state["selected_names"] != arm.selected_names
            or state["common_names"] != common_names
            or state["options"] != options
            or state["tail_scale"] != tail
        ):
            raise InvalidRun(
                "invalid_optimizer_state",
                "fixed optimizer partition or settings differ",
            )
        ordinary = (
            _ordinary_groups(state["common"], common_names, options)
            if common_names
            else {}
        )
    else:
        common_names = tuple(arm.parameters)
        ordinary = _ordinary_groups(state, common_names, options)
    if set(ordinary) != (set(range(len(common_names))) if completed else set()):
        raise InvalidRun(
            "unexpected_missing_parameter",
            f"wrong AdamW state partition at step {completed}",
        )
    states = {**selected, **{common_names[i]: s for i, s in ordinary.items()}}
    for name, moment in states.items():
        step = moment["step"].item()
        if step != completed:
            raise InvalidRun(
                "unexpected_missing_parameter",
                f"{name} optimizer step {step} differs from completed step {completed}",
            )
        first, second = moment["exp_avg"], moment["exp_avg_sq"]
        if (
            not (torch.isfinite(first).all() and torch.isfinite(second).all())
            or (second < 0).any()
        ):
            raise InvalidRun(
                "invalid_optimizer_state",
                f"invalid moments for {name} at step {completed}",
            )
        if not completed and (first.count_nonzero() or second.count_nonzero()):
            raise InvalidRun(
                "invalid_optimizer_state", f"nonzero initial moments for {name}"
            )
        if name in selected and not torch.equal(moment["basis"], bases[name]):
            raise InvalidRun(
                "invalid_optimizer_state", f"fixed basis changed for {name}"
            )


def _budget(arm, protocol, method):
    try:
        memory = arm.memory()
        pilot._verify_memory(
            arm, memory, protocol["selection"]["rank"], projected=method in PROJECTED
        )
    except ValueError as exc:
        raise InvalidRun("state_memory_mismatch", str(exc)) from exc
    if memory["total_state_bytes"] != protocol["expected_state_bytes"][method]:
        raise InvalidRun(
            "state_memory_mismatch",
            "actual optimizer storage differs from frozen budget",
        )
    return memory


def _validation_loader(corpus, batch_size):
    return DataLoader(
        corpus.datasets["validation"],
        batch_size=batch_size,
        shuffle=False,
        generator=torch.Generator(device=CPU).manual_seed(0),
    )


def verify_schedule(result, batches, eval_steps, target_tokens):
    if (
        [row["step"] for row in result["training"]] != list(range(1, len(batches) + 1))
        or [row["window_indices"] for row in result["training"]]
        != [list(batch) for batch in batches]
        or [row["step"] for row in result["validation"]] != eval_steps
        or any(row["target_tokens"] != target_tokens for row in result["validation"])
    ):
        raise InvalidRun(
            "incomplete_training_schedule",
            "measured steps, windows or validation tokens differ",
        )
    if any(not math.isfinite(row["loss"]) for row in result["validation"]):
        raise InvalidRun("nonfinite_loss", "nonfinite validation loss")


def _replay(
    directory,
    initial,
    corpus,
    batches,
    settings,
    tail,
    bases,
    result,
    stop,
    resume_at,
    *,
    projected_optimizer=FixedSubspaceAdamW,
):
    started = perf_counter()
    identity = result["identity"]
    arm = pilot.new_arm(
        initial, bases, settings, tail, projected_optimizer=projected_optimizer
    )
    audit_state(arm, bases, settings, tail, 0)
    resume_path = directory / "interruption.pt"
    completed = restore_snapshot(
        resume_path,
        arm,
        identity,
        result["interruption_checkpoint"]["sha256"],
        max_steps=stop,
    )
    audit_state(arm, bases, settings, tail, completed)
    if (
        completed != resume_at
        or model_hashes(arm.model)
        != result["interruption_checkpoint"]["model_tensor_sha256"]
    ):
        raise InvalidRun(
            "invalid_optimizer_state", "restored interruption step or weights differ"
        )
    training, validation = pilot.advance_arm(
        arm,
        corpus,
        batches,
        _validation_loader(corpus, len(batches[0])),
        settings,
        completed=completed,
        stop=stop,
        final_step=stop,
        require_all_gradients=True,
    )
    audit_state(arm, bases, settings, tail, stop)
    checkpoint = directory / "final.pt"
    digest = result["final_checkpoint"]["sha256"]
    if sha256_file(checkpoint) != digest:
        raise InvalidRun("invalid_optimizer_state", "final checkpoint hash mismatch")
    expected = torch.load(checkpoint, map_location=CPU, weights_only=True)
    if (
        sha256_file(checkpoint) != digest
        or expected["format"] != FORMAT
        or expected["identity"] != identity
        or expected["completed_step"] != stop
        or not same_state(expected["optimizer"], arm.optimizer.state_dict())
        or not same_state(expected["model"], arm.model.state_dict())
        or pilot._without_timings(training)
        != pilot._without_timings(result["training"][completed:])
        or pilot._without_timings(validation)
        != pilot._without_timings(
            [row for row in result["validation"] if row["step"] > completed]
        )
    ):
        raise InvalidRun(
            "invalid_optimizer_state", "numerical snapshot replay differed"
        )
    return {
        "verified": True,
        "resumed_after_step": completed,
        "through_step": stop,
        "wall_seconds": perf_counter() - started,
        "process_peak_rss_bytes": peak_rss_bytes(),
    }


def run_arm(
    directory,
    initial,
    corpus,
    schedule,
    protocol,
    method,
    bases,
    identity,
    *,
    profile,
    replay,
    projected_optimizer=FixedSubspaceAdamW,
):
    directory.mkdir(parents=True, exist_ok=False)
    write_report(directory / "attempt.json", identity)
    started = perf_counter()
    continuation = protocol["continuation"]
    runtime = protocol["runtime"]
    settings = TrainingConfig(**continuation["training"])
    tail = continuation["tail_scale"]
    stop = runtime["profile_steps"] if profile else settings.max_steps
    resume_at = 1 if profile else runtime["replay_interruption_step"]
    batches = tuple(
        tuple(row["index"] for row in batch) for batch in schedule["batches"]
    )
    result = {"identity": identity, "training": [], "validation": [], "replay": None}
    error_stage = "invalid_optimizer_state"
    try:
        if (method in PROJECTED) != (bases is not None):
            raise InvalidRun(
                "invalid_optimizer_state", "basis is absent or supplied to full AdamW"
            )
        if len(batches) != settings.max_steps or any(
            len(batch) != continuation["batch_size"] for batch in batches
        ):
            raise InvalidRun(
                "incomplete_training_schedule",
                "frozen continuation schedule has wrong size",
            )
        arm = pilot.new_arm(
            initial, bases, settings, tail, projected_optimizer=projected_optimizer
        )
        result["initial_model_tensor_sha256"] = model_hashes(arm.model)
        if (
            result["initial_model_tensor_sha256"]
            != identity["initial_model_tensor_sha256"]
        ):
            raise InvalidRun(
                "checkpoint_provenance", "optimizer arm started from different weights"
            )
        result["model_parameter_bytes"] = sum(
            p.numel() * p.element_size() for p in arm.model.parameters()
        )
        audit_state(arm, bases, settings, tail, 0)
        result["fresh_optimizer_state_verified"] = True
        result["memory_at_step_zero"] = arm.memory()
        validation = _validation_loader(corpus, continuation["batch_size"])
        error_stage = "evaluation_failure"
        result["validation"].append(pilot._evaluation(arm, validation, 0))
        for step in range(1, stop + 1):
            error_stage = "training_failure"
            _, rows = pilot.advance_arm(
                arm,
                corpus,
                batches,
                validation,
                settings,
                completed=step - 1,
                stop=step,
                final_step=stop,
                require_all_gradients=True,
                on_training_row=result["training"].append,
            )
            result["validation"].extend(rows)
            if isinstance(arm.optimizer, ColumnIsotropicProjectedAdamW) and any(
                not torch.isfinite(p).all() for p in arm.parameters.values()
            ):
                raise InvalidRun(
                    "nonfinite_model_parameter", f"nonfinite weights at step {step}"
                )
            error_stage = "invalid_optimizer_state"
            audit_state(arm, bases, settings, tail, step)
            if step == 1:
                result["memory_after_first_step"] = _budget(arm, protocol, method)
            if replay and step == resume_at:
                digest = save_snapshot(
                    directory / "interruption.pt", arm, identity, step
                )
                result["interruption_checkpoint"] = {
                    "file": "interruption.pt",
                    "sha256": digest,
                    "model_tensor_sha256": model_hashes(arm.model),
                }
        result["memory_final"] = _budget(arm, protocol, method)
        if result["memory_final"] != result["memory_after_first_step"]:
            raise InvalidRun(
                "state_memory_mismatch", "persistent allocation changed after step one"
            )
        eval_steps = [step for step in continuation["evaluation_steps"] if step <= stop]
        if profile and eval_steps[-1] != stop:
            eval_steps.append(stop)
        verify_schedule(
            result,
            batches[:stop],
            eval_steps,
            protocol["dataset"]["validation_target_tokens"],
        )
        result["final_model_tensor_sha256"] = model_hashes(arm.model)
        digest = save_snapshot(directory / "final.pt", arm, identity, stop)
        result["final_checkpoint"] = {"file": "final.pt", "sha256": digest}
        del arm
        result["status"] = "valid"
    except RUN_ERRORS + (KeyboardInterrupt,) as exc:
        result.update(
            status="invalid",
            failure=failure(
                exc,
                "interrupted" if isinstance(exc, KeyboardInterrupt) else error_stage,
            ),
        )
        if isinstance(exc, KeyboardInterrupt):
            write_report(directory / "result.json", result)
            raise
    result["wall_seconds"] = perf_counter() - started
    result["process_peak_rss_bytes"] = peak_rss_bytes()
    if result["status"] == "valid" and replay:
        try:
            result["replay"] = _replay(
                directory,
                initial,
                corpus,
                batches,
                settings,
                tail,
                bases,
                result,
                stop,
                resume_at,
                projected_optimizer=projected_optimizer,
            )
        except RUN_ERRORS as exc:
            result["replay"] = {
                "verified": False,
                "failure": failure(exc, "invalid_optimizer_state"),
            }
            result.update(status="invalid", failure=result["replay"]["failure"])
    write_report(directory / "result.json", result)
    return result


def _fit(output, model, corpus, plan, protocol, identity, *, on_gradients=None):
    output.mkdir(parents=True, exist_ok=False)
    started = perf_counter()
    result = {"identity": identity}
    bases = None
    try:
        if plan["status"] != "valid":
            raise InvalidRun("calibration_failure", "; ".join(plan["failures"]))
        bases, _, _ = pilot.fit_bases(
            model,
            corpus,
            plan,
            protocol["selection"],
            output,
            on_gradients=on_gradients,
        )
        if model_hashes(model) != identity["initial_model_tensor_sha256"] or any(
            p.grad is not None for p in model.parameters()
        ):
            raise InvalidRun(
                "calibration_failure",
                "calibration changed the initial weights or .grad",
            )
        result["status"] = "valid"
    except RUN_ERRORS as exc:
        result.update(status="invalid", failure=failure(exc, "calibration_failure"))
    path = output / "basis_provenance.json"
    if path.is_file():
        provenance = json.loads(path.read_bytes())
        result.update(
            provenance_file=str(path.relative_to(output.parent.parent)),
            provenance_sha256=sha256_file(path),
            selection_timings=provenance["timings"],
            selector_failures=provenance["failures"],
            basis_sha256={
                method: {
                    name: record["methods"][method].get("basis_sha256")
                    for name, record in provenance["measurements"].items()
                }
                for method in PROJECTED
            },
        )
    result.update(
        wall_seconds=perf_counter() - started, process_peak_rss_bytes=peak_rss_bytes()
    )
    write_report(output / "calibration.json", result)
    return bases if result["status"] == "valid" else None, result


def _profile_block(protocol, blocks):
    target = protocol["runtime"]["profile_block"]
    matches = [
        block for block in blocks if all(block[k] == v for k, v in target.items())
    ]
    if len(matches) != 1:
        raise ValueError("profile/replay target must identify exactly one frozen block")
    return matches[0]


def _profile_limits(output, protocol, runs, calibrations, blocks, elapsed):
    design = crossed_blocks(protocol)
    unique = {
        method: len({b["runs"][method] for b in design}) for method in pilot.METHODS
    }
    settings = protocol["continuation"]["training"]
    runtime = protocol["runtime"]
    estimated_seconds = elapsed + (
        len({(b["initialization_seed"], b["plan"]) for b in design})
        * sum(record["wall_seconds"] for record in calibrations.values())
    )
    estimated_bytes = (
        8 * 1024**2
        + sum(path.stat().st_size for path in output.parent.iterdir() if path.is_file())
        + sum(path.stat().st_size for path in output.rglob("*") if path.is_file())
    )
    valid = (
        bool(blocks)
        and all(b["status"] == "valid" for b in blocks)
        and all(
            r["status"] == "valid" and r["replay"]["verified"] for r in runs.values()
        )
    )
    for result in runs.values():
        if result["status"] != "valid":
            continue
        method = result["identity"]["method"]
        step_time = max(
            row["step_excluding_diagnostics_and_validation_seconds"]
            for row in result["training"]
        )
        eval_time = max(row["seconds"] for row in result["validation"])
        # Include first-arm startup, audits, checkpointing and serialization
        # overhead conservatively through the per-arm profile wall time.
        estimated_seconds += (
            unique[method]
            * (
                settings["max_steps"] * step_time
                + len(protocol["continuation"]["evaluation_steps"]) * eval_time
                + result["wall_seconds"]
            )
            + (settings["max_steps"] - runtime["replay_interruption_step"]) * step_time
            + (
                sum(
                    s > runtime["replay_interruption_step"]
                    for s in protocol["continuation"]["evaluation_steps"]
                )
                * eval_time
            )
        )
        arm_dir = output / "runs" / result["identity"]["run_id"]
        # The fixed tensor schema and hashes are written once per run. Only
        # measured row sizes scale with the number of updates/evaluations.
        new_row_bytes = sum(
            count * max(len(json.dumps(row, indent=8).encode()) + 128 for row in rows)
            for count, rows in (
                (settings["max_steps"], result["training"]),
                (
                    len(protocol["continuation"]["evaluation_steps"]),
                    result["validation"],
                ),
            )
        )
        estimated_bytes += (unique[method] + 1) * (arm_dir / "final.pt").stat().st_size
        estimated_bytes += unique[method] * (
            2 * (arm_dir / "result.json").stat().st_size + 3 * new_row_bytes
        )
    rss = peak_rss_bytes()
    return {
        "estimated_study_seconds": estimated_seconds if valid else None,
        "estimated_artifact_bytes": estimated_bytes if valid else None,
        "process_peak_rss_bytes": rss,
        "within_limits": (
            valid
            and rss <= runtime["max_profile_peak_rss_bytes"]
            and estimated_seconds <= runtime["max_estimated_study_seconds"]
            and estimated_bytes <= runtime["max_estimated_artifact_bytes"]
        ),
    }


def execute_phase(
    output,
    phase,
    protocol,
    digest,
    artifacts,
    paths,
    *,
    started,
    cpu_started,
    progress=print,
):
    from .optimizer_study_report import block_results, export_study, write_markdown

    profile = phase == "profile"
    prior = None
    if not profile:
        profile_dir = output.parent / "profile"
        record = json.loads((profile_dir / "runtime.json").read_bytes())
        if (
            record["protocol_sha256"] != digest
            or not record["profile"]["within_limits"]
        ):
            raise ValueError(
                "full study requires a successful profile of this frozen protocol"
            )
        prior = _verified_json(
            profile_dir / "raw_results.json", record["raw_results_sha256"]
        )
    output.mkdir(parents=True, exist_ok=False)
    full_design = artifacts["design.json"]["blocks"]
    target = _profile_block(protocol, full_design)
    design = [target] if profile else full_design
    write_report(
        output / "planned_blocks.json", {"blocks": design, "protocol_sha256": digest}
    )
    limits = protocol["runtime"]

    calibrations, runs = {}, {}
    for checkpoint in protocol["checkpoints"]:
        seed = checkpoint["initialization_seed"]
        seed_blocks = [
            block for block in design if block["initialization_seed"] == seed
        ]
        if not seed_blocks:
            continue
        initial, corpus, model = verified_model(protocol, checkpoint, *paths)
        frozen_model = artifacts["checkpoint_verification.json"][str(seed)]
        if {"status": "valid", **json.loads(json.dumps(model))} != frozen_model:
            raise ValueError("warm-start tensors or provenance changed since freeze")
        if model_hashes(initial) != model["model_tensor_sha256"]:
            raise ValueError("model changed after checkpoint verification")
        seed_identity = {
            "initialization_seed": seed,
            "shuffle_seed": checkpoint["shuffle_seed"],
            "checkpoint_sha256": checkpoint["checkpoint_sha256"],
            "initial_model_tensor_sha256": model["model_tensor_sha256"],
            "protocol_sha256": digest,
            "phase": phase,
        }
        for plan in dict.fromkeys(block["plan"] for block in seed_blocks):
            key = f"seed-{seed}-plan-{plan}"
            plan_file = f"calibration_{plan}.json"
            calibration_identity = {
                **seed_identity,
                "plan": plan,
                "calibration_sha256": protocol["frozen_artifact_sha256"][plan_file],
            }
            progress(f"{phase}: {key} calibration")
            bases, record = _fit(
                output / "calibrations" / key,
                initial,
                corpus,
                artifacts[plan_file],
                protocol,
                calibration_identity,
            )
            calibrations[key] = record
            if (
                prior is not None
                and key in prior["calibrations"]
                and (
                    record.get("basis_sha256")
                    != prior["calibrations"][key]["basis_sha256"]
                )
            ):
                raise ValueError(
                    "profile basis hashes differ from full-study calibration"
                )
            for block in (b for b in seed_blocks if b["plan"] == plan):
                schedule = block["schedule"]
                schedule_file = f"schedule_{schedule}.json"
                for method, identifier in block["runs"].items():
                    if identifier in runs:
                        continue
                    identity = {
                        **seed_identity,
                        "run_id": identifier,
                        "method": method,
                        "plan": plan if method in PROJECTED else None,
                        "schedule": schedule,
                        "schedule_sha256": protocol["frozen_artifact_sha256"][
                            schedule_file
                        ],
                    }
                    if method in PROJECTED:
                        identity["calibration_sha256"] = calibration_identity[
                            "calibration_sha256"
                        ]
                        identity["basis_sha256"] = record.get("basis_sha256", {}).get(
                            method
                        )
                        if bases is None:
                            runs[identifier] = {
                                "identity": identity,
                                "status": "blocked",
                                "failure": record["failure"],
                                "training": [],
                                "validation": [],
                            }
                            continue
                    if peak_rss_bytes() > limits["max_profile_peak_rss_bytes"]:
                        raise ValueError(
                            "process RSS exceeded the frozen profile peak RSS limit"
                        )
                    progress(f"{phase}: {identifier}")
                    replay = block["block_id"] == target["block_id"]
                    result = run_arm(
                        output / "runs" / identifier,
                        initial,
                        corpus,
                        artifacts[schedule_file],
                        protocol,
                        method,
                        bases[method] if method in PROJECTED else None,
                        identity,
                        profile=profile,
                        replay=replay,
                    )
                    if (
                        prior is not None
                        and identifier in prior["runs"]
                        and result["status"] == "valid"
                    ):
                        prefix = prior["runs"][identifier]
                        profile_steps = limits["profile_steps"]
                        if (
                            pilot._without_timings(prefix["training"])
                            != pilot._without_timings(
                                result["training"][:profile_steps]
                            )
                            or prefix["validation"][0]["loss"]
                            != result["validation"][0]["loss"]
                        ):
                            result.update(
                                status="invalid",
                                failure={
                                    "code": "invalid_optimizer_state",
                                    "detail": "full-study prefix differs numerically from feasibility profile",
                                },
                            )
                            write_report(
                                output
                                / "runs"
                                / identifier
                                / "profile_prefix_failure.json",
                                result["failure"],
                            )
                        else:
                            result["profile_prefix_verified"] = True
                    runs[identifier] = result
            del bases
        del initial, corpus
    endpoint = limits["profile_steps"] if profile else protocol["primary"]["endpoint"]
    blocks = block_results(design, runs, endpoint)
    raw = {
        "schema_version": 1,
        "phase": phase,
        "protocol_sha256": digest,
        "runs": runs,
        "calibrations": calibrations,
        "blocks": blocks,
    }
    write_report(output / "raw_results.json", raw)
    raw_hash = sha256_file(output / "raw_results.json")
    if not profile:
        summary = export_study(output, protocol, raw)
    elapsed = perf_counter() - started
    measurements = {
        "phase": phase,
        "command": sys.argv,
        "protocol_sha256": digest,
        "raw_results_sha256": raw_hash,
        "wall_seconds": elapsed,
        "process_cpu_seconds": process_time() - cpu_started,
        "process_peak_rss_bytes": peak_rss_bytes(),
        "artifact_bytes_before_runtime_record": sum(
            path.stat().st_size for path in output.rglob("*") if path.is_file()
        ),
        "profile": _profile_limits(
            output, protocol, runs, calibrations, blocks, elapsed
        )
        if profile
        else None,
    }
    write_report(output / "runtime.json", measurements)
    if not profile:
        write_markdown(output, protocol, raw, summary, measurements)
    if profile and not measurements["profile"]["within_limits"]:
        raise ValueError(
            "feasibility profile failed its frozen validity, runtime, RSS or artifact limit"
        )
    return measurements
