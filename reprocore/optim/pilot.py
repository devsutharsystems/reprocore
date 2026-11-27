"""Controlled warm-start CPU comparison of fixed-subspace optimizers."""

import json
import math
import random
from copy import deepcopy
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter

import torch
from torch import Tensor
from torch.optim import AdamW
from torch.utils.data import DataLoader

from reprocore.analysis.document_sampling import make_pair_plan
from reprocore.analysis.gradients import extract_gradients, projection_weights
from reprocore.analysis.multiseed import (
    _seed_config,
    _validated_checkpoints,
    _verified_json,
    load_protocol,
)
from reprocore.analysis.predictive import select_bases
from reprocore.analysis.reproducibility import AnalysisSettings, _batch, write_report
from reprocore.data.wikitext import PreparedCorpus, load_wikitext_train_validation
from reprocore.models.transformer import Transformer
from reprocore.training.config import TrainingConfig
from reprocore.training.trainer import _batch_loss, _check_gradients, evaluate

from .checkpoint import (
    CPU,
    model_hashes,
    restore_snapshot,
    same_state,
    save_snapshot,
    tensor_sha256,
)
from .fixed_subspace import (
    ColumnIsotropicProjectedAdamW,
    FixedSubspaceAdamW,
    adamw_options,
    adamw_tensors,
    measure_state,
)

METHODS = ("reproducibility", "energy_pooled", "restarted_adamw")


def load_config(path: Path) -> dict:
    protocol = json.loads(path.read_bytes())
    continuation = protocol["continuation"]
    selection = protocol["selection"]
    runtime = protocol["runtime"]
    settings = TrainingConfig(**continuation["training"])
    if protocol["schema_version"] != 1:
        raise ValueError("unsupported pilot configuration version")
    if settings.device != "cpu" or settings.grad_clip_norm is None:
        raise ValueError("the pilot requires CPU and global gradient clipping")
    for count in (
        selection["candidate_rank"],
        selection["rank"],
        selection["projection_count"],
        selection["batch_size"],
        continuation["context_length"],
        continuation["batch_size"],
        runtime["threads"],
        runtime["interop_threads"],
        runtime["profile_steps"],
        runtime["max_profile_peak_rss_bytes"],
        runtime["max_projected_pilot_seconds"],
    ):
        if type(count) is not int or count < 1:
            raise ValueError(
                "pilot ranks, counts, and limits must be positive integers"
            )
    if not 2 <= runtime["profile_steps"] < settings.max_steps:
        raise ValueError(
            "the profile must allow a resume check and be shorter than the pilot"
        )
    if selection["rank"] >= selection["candidate_rank"]:
        raise ValueError("fixed rank must be less than candidate rank")
    for seed in (selection["sampling_seed"], continuation["shuffle_seed"]):
        if type(seed) is not int or not 0 <= seed < 2**64:
            raise ValueError("sampling seeds must be integers in [0, 2**64)")
    tail = continuation["tail_scale"]
    if not math.isfinite(tail) or tail < 0:
        raise ValueError("tail scale must be finite and nonnegative")
    return protocol


def load_inputs(
    protocol: dict, task008_dir: Path, corpus_dir: Path, full_manifest: Path
) -> tuple[Transformer, PreparedCorpus, dict]:
    """Verify the pinned Task 008 run and reopen only official train and validation."""
    source = protocol["source"]
    _, experiment, _ = load_protocol_verified(task008_dir, source)
    experiment = _seed_config(
        experiment,
        {
            "initialization": source["initialization_seed"],
            "shuffle": source["shuffle_seed"],
        },
    )
    continuation = protocol["continuation"]
    if (
        experiment.model.dropout != 0
        or experiment.data.context_length != continuation["context_length"]
        or experiment.data.batch_size != continuation["batch_size"]
    ):
        raise ValueError(
            "checkpoint architecture or data settings differ from the pilot"
        )
    reference = _verified_json(full_manifest, source["full_corpus_manifest_sha256"])
    corpus = load_wikitext_train_validation(
        corpus_dir, experiment.dataset, experiment.data.context_length, reference
    )
    historical = _verified_json(
        task008_dir / "dataset_manifest.json", source["task008_dataset_manifest_sha256"]
    )
    if corpus.manifest != historical:
        raise ValueError("prepared corpus differs from the Task 008 manifest")
    experiment = experiment.bind_corpus(corpus)

    directory = (
        task008_dir.resolve() / "experiment" / f"seed-{source['initialization_seed']}"
    )
    manifest = _verified_json(
        directory / "training_manifest.json", source["training_manifest_sha256"]
    )
    expected = {
        "schema_version": 1,
        "initialization_seed": source["initialization_seed"],
        "shuffle_seed": source["shuffle_seed"],
        "optimizer": "AdamW",
        "protocol_sha256": source["task008_protocol_sha256"],
        "dataset_manifest_sha256": source["task008_dataset_manifest_sha256"],
        "sampling_plan_sha256": source["task008_sampling_plan_sha256"],
    }
    if any(manifest.get(key) != value for key, value in expected.items()):
        raise ValueError("training manifest does not identify the pinned Task 008 run")
    for model, record in _validated_checkpoints(
        directory, experiment, manifest, mmap=True
    ):
        if record["step"] == source["step"]:
            if record["sha256"] != source["checkpoint_sha256"]:
                raise ValueError(
                    "warm-start checkpoint differs from the pinned SHA-256"
                )
            if not all(
                torch.isfinite(value).all() for value in model.state_dict().values()
            ):
                raise ValueError("initial model tensors must be finite")
            return (
                model,
                corpus,
                {
                    **record,
                    "training_manifest_sha256": source["training_manifest_sha256"],
                    "training_metadata_sha256": manifest["training_metadata_sha256"],
                    "task008_config": asdict(experiment),
                    "optimizer_state_protocol": "Load model weights only. Initialize every arm's optimizer from zero moments and zero completed updates.",
                },
            )
    raise ValueError("pinned Task 008 step was not found")


def load_protocol_verified(task008_dir: Path, source: dict):
    path = task008_dir / "analysis_protocol.json"
    _verified_json(path, source["task008_protocol_sha256"])
    return load_protocol(path)


def freeze_plans(corpus: PreparedCorpus, protocol: dict) -> tuple[dict, dict, tuple]:
    """Presample the full immutable schedule before calibration or updates."""
    selection = protocol["selection"]
    continuation = protocol["continuation"]
    calibration = make_pair_plan(
        corpus,
        AnalysisSettings(
            selection["batch_size"],
            ranks=(selection["rank"],),
            pair_count=1,
            sampling_seed=selection["sampling_seed"],
        ),
        split="train",
        mode="distinct_documents",
    )
    examples = calibration["pairs"][0]
    excluded = {
        entry["index"] for role in ("a", "b") for entry in examples[f"batch_{role}"]
    }
    dataset = corpus.datasets["train"]
    steps = continuation["training"]["max_steps"]
    batch_size = continuation["batch_size"]
    pool = [i for i in range(len(dataset)) if i not in excluded]
    indices = random.Random(continuation["shuffle_seed"]).sample(
        pool, steps * batch_size
    )
    batches = tuple(
        tuple(indices[i : i + batch_size]) for i in range(0, len(indices), batch_size)
    )
    schedule = {
        "schema_version": 1,
        "split": "train",
        "seed": continuation["shuffle_seed"],
        "corpus_fingerprint": corpus.source.corpus_fingerprint,
        "procedure": "Uniform window sampling without replacement from the bounded official training partition, excluding exact A/B window indices. This starts a new schedule at continuation step 1.",
        "batches": [[dataset.example_record(i) for i in batch] for batch in batches],
    }
    return calibration, schedule, batches


def fit_bases(
    model: Transformer,
    corpus: PreparedCorpus,
    plan: dict,
    selection: dict,
    output: Path,
    *,
    on_gradients=None,
) -> tuple[dict, dict, dict]:
    """Reuse the Task 007 selectors on the same two frozen training gradients."""
    weights = projection_weights(model)
    if len(weights) != selection["projection_count"]:
        raise ValueError(
            "eligible projection matrix count differs from the frozen design"
        )
    rank, candidate = selection["rank"], selection["candidate_rank"]
    if any(min(weight.shape) < candidate for weight in weights.values()):
        raise ValueError("candidate rank exceeds the dimensions of an eligible matrix")
    if (
        plan["split"] != "train"
        or plan["corpus_fingerprint"] != corpus.source.corpus_fingerprint
    ):
        raise ValueError("calibration requires a frozen official training split plan")
    dataset = corpus.datasets["train"]
    pair = plan["pairs"][0]
    indices = {}
    for role in ("a", "b"):
        records = pair[f"batch_{role}"]
        indices[role] = tuple(entry["index"] for entry in records)
        if any(
            any(
                entry[key] != value
                for key, value in dataset.example_record(entry["index"]).items()
            )
            for entry in records
        ):
            raise ValueError(
                f"calibration {role.upper()} windows differ from official train"
            )

    gradients, timings = {}, {}
    for role in ("a", "b"):
        start = perf_counter()
        gradients[role] = extract_gradients(
            model, _batch(dataset, indices[role]), allow_nonfinite=True
        )
        timings[f"gradient_{role}_seconds"] = perf_counter() - start

    bases = {method: {} for method in METHODS[:2]}
    diagnostics = {}
    failures = []
    started = perf_counter()
    selection_seconds = 0.0
    for name in weights:
        a, b = gradients["a"][name], gradients["b"][name]
        start = perf_counter()
        result, detail = select_bases(a, b, (rank,), candidate, include_a_only=False)
        selection_seconds += perf_counter() - start
        for role in ("a", "b"):
            actual = detail[role]["effective_rank"]
            if actual is None or actual < candidate:
                failures.append(
                    {
                        "parameter": name,
                        "method": METHODS[0],
                        "role": role,
                        "status": detail[role]["status"]
                        if actual is None
                        else "insufficient_candidate_rank",
                        "effective_rank": actual,
                        "required_rank": candidate,
                    }
                )
        diagnostics[name] = {
            "candidate_diagnostics": detail,
            "gradient_sha256": {"a": tensor_sha256(a), "b": tensor_sha256(b)},
            "methods": {},
        }
        for method, method_bases in bases.items():
            selected = result[rank][method]
            basis = selected.basis
            record = {
                "status": selected.status,
                "numerical_rank": selected.numerical_rank,
            }
            if basis is None:
                failures.append({"parameter": name, "method": method, **record})
            else:
                record.update(
                    basis_sha256=tensor_sha256(basis),
                    shape=list(basis.shape),
                    dtype=str(basis.dtype),
                )
                method_bases[name] = basis
            diagnostics[name]["methods"][method] = record
    timings["joint_selection_seconds"] = selection_seconds
    timings["selection_audit_seconds"] = perf_counter() - started - selection_seconds
    timings["total_seconds"] = sum(timings.values())
    provenance = {
        "schema_version": 1,
        "candidate_rank": candidate,
        "rank": rank,
        "split": "train",
        "hash_encoding": "Contiguous FP32 CPU tensor bytes in native byte order",
        "measurements": diagnostics,
        "failures": failures,
        "timings": timings,
    }
    write_report(output / "basis_provenance.json", provenance)
    if failures:
        raise ValueError(
            f"{len(failures)} calibration failures recorded in {output / 'basis_provenance.json'}"
        )
    if on_gradients is not None:
        on_gradients(gradients)
    return bases, timings, provenance


@dataclass
class Arm:
    model: Transformer
    optimizer: FixedSubspaceAdamW | AdamW
    parameters: dict[str, Tensor]
    selected_names: tuple[str, ...]

    def memory(self) -> dict:
        if isinstance(self.optimizer, FixedSubspaceAdamW):
            return self.optimizer.memory()
        states = adamw_tensors(self.optimizer, self.parameters)
        return measure_state(
            {
                name: state
                for name, state in states.items()
                if name in self.selected_names
            },
            {
                name: state
                for name, state in states.items()
                if name not in self.selected_names
            },
        )


def new_arm(
    initial: Transformer,
    bases: dict | None,
    settings: TrainingConfig,
    tail_scale: float,
    *,
    projected_optimizer: type[FixedSubspaceAdamW] = FixedSubspaceAdamW,
) -> Arm:
    model = deepcopy(initial)
    parameters = {name: p for name, p in model.named_parameters() if p.requires_grad}
    optimizer = (
        projected_optimizer(model, bases, settings, tail_scale=tail_scale)
        if bases is not None
        else AdamW(parameters.values(), **adamw_options(settings))
    )
    return Arm(model, optimizer, parameters, tuple(projection_weights(model)))


def _evaluation(arm: Arm, validation: DataLoader, step: int) -> dict:
    started = perf_counter()
    metrics = evaluate(arm.model, validation, CPU)
    return {
        "step": step,
        "loss": metrics.loss,
        "perplexity": metrics.perplexity,
        "target_tokens": len(validation.dataset) * arm.model.config.context_length,
        "seconds": perf_counter() - started,
    }


def advance_arm(
    arm: Arm,
    corpus: PreparedCorpus,
    batches: tuple,
    validation: DataLoader,
    settings: TrainingConfig,
    *,
    completed: int,
    stop: int,
    final_step: int,
    require_all_gradients: bool = False,
    on_training_row=None,
) -> tuple[list[dict], list[dict]]:
    """Follow the stored schedule, indexing it by completed continuation updates."""
    if not 0 <= completed < stop <= final_step <= len(batches):
        raise ValueError("invalid pilot step range")
    arm.model.train()
    training_rows, validation_rows = [], []
    dataset = corpus.datasets["train"]
    for step in range(completed + 1, stop + 1):
        indices = batches[step - 1]
        start = perf_counter()
        arm.optimizer.zero_grad(set_to_none=True)
        loss, train_loss = _batch_loss(
            arm.model, _batch(dataset, indices), CPU, f"step {step}"
        )
        loss.backward()
        if require_all_gradients:
            missing = [name for name, p in arm.parameters.items() if p.grad is None]
            if missing:
                raise ValueError(
                    f"missing parameter gradients at step {step}: {missing}"
                )
        gradient_norm = _check_gradients(arm.model, settings.grad_clip_norm, step)
        before_update = perf_counter() - start

        with torch.no_grad():
            previous = [p.detach().clone() for p in arm.parameters.values()]
            start = perf_counter()
            arm.optimizer.step()
            optimizer_seconds = perf_counter() - start
            update_sq = sum(
                (p - before).square().sum(dtype=torch.float64).item()
                for p, before in zip(arm.parameters.values(), previous, strict=True)
            )
        if not math.isfinite(update_sq):
            raise FloatingPointError(f"nonfinite parameter update at step {step}")

        training_rows.append(
            {
                "step": step,
                "window_indices": list(indices),
                "train_loss": train_loss,
                "gradient_norm_before_clip": gradient_norm,
                "parameter_update_norm_including_decay": math.sqrt(update_sq),
                "forward_backward_and_clip_seconds": before_update,
                "optimizer_seconds": optimizer_seconds,
                "step_excluding_diagnostics_and_validation_seconds": before_update
                + optimizer_seconds,
            }
        )
        if on_training_row is not None:
            on_training_row(training_rows[-1])
        if step % settings.eval_interval == 0 or step == final_step:
            validation_rows.append(_evaluation(arm, validation, step))
    return training_rows, validation_rows


def _without_timings(rows: list[dict]) -> list[dict]:
    return [{k: v for k, v in row.items() if not k.endswith("seconds")} for row in rows]


def _verify_memory(arm: Arm, memory: dict, rank: int, *, projected: bool) -> None:
    if memory["parameters"].keys() != arm.parameters.keys():
        raise ValueError(
            "at least one trainable parameter has uninitialized optimizer state"
        )
    for name, parameter in arm.parameters.items():
        selected = name in arm.selected_names
        expected = {"step": ([], "torch.float32")}
        moment_shape = list(parameter.shape)
        if selected and projected:
            expected.update(
                basis=([parameter.size(0), rank], "torch.float32"),
                step=([], "torch.int64"),
            )
            moment_shape[0] = rank
        expected.update(
            exp_avg=(moment_shape, "torch.float32"),
            exp_avg_sq=(
                [parameter.size(1)]
                if selected and isinstance(arm.optimizer, ColumnIsotropicProjectedAdamW)
                else moment_shape,
                "torch.float32",
            ),
        )
        record = memory["parameters"][name]
        wanted_path = "selected" if selected else "common"
        if record["path"] != wanted_path or record["tensors"].keys() != expected.keys():
            raise ValueError(f"wrong optimizer state fields or path for {name}")
        for key, (shape, dtype) in expected.items():
            measured = record["tensors"][key]
            count = math.prod(shape) * (8 if dtype == "torch.int64" else 4)
            if measured != {
                "shape": shape,
                "dtype": dtype,
                "bytes": count,
                "storage_bytes": count,
            }:
                raise ValueError(
                    f"wrong optimizer state shape, dtype or size for {name}.{key}"
                )


def run_arms(
    initial: Transformer,
    corpus: PreparedCorpus,
    batches: tuple,
    protocol: dict,
    bases: dict,
    output: Path,
    identity: dict,
    *,
    profile: bool,
    progress=print,
) -> dict:
    settings = TrainingConfig(**protocol["continuation"]["training"])
    tail = protocol["continuation"]["tail_scale"]
    rank = protocol["selection"]["rank"]
    final_step = protocol["runtime"]["profile_steps"] if profile else settings.max_steps
    validation = DataLoader(
        corpus.datasets["validation"],
        batch_size=protocol["continuation"]["batch_size"],
        shuffle=False,
        generator=torch.Generator(device=CPU).manual_seed(0),
    )
    initial_hashes = model_hashes(initial)
    results = {}
    for method in METHODS:
        progress(f"{method}: {final_step} continuation updates")
        arm_identity = {
            **identity,
            "method": method,
            "phase": "profile" if profile else "run",
        }
        arm = new_arm(initial, bases.get(method), settings, tail)
        if model_hashes(arm.model) != initial_hashes:
            raise ValueError("optimizer arm has different warm-start weights")
        start_memory = arm.memory()
        validation_rows = [_evaluation(arm, validation, 0)]
        train_rows, first_validation = advance_arm(
            arm,
            corpus,
            batches,
            validation,
            settings,
            completed=0,
            stop=1,
            final_step=final_step,
        )
        validation_rows.extend(first_validation)
        first_memory = arm.memory()
        _verify_memory(arm, first_memory, rank, projected=method != METHODS[-1])

        replay_verified = None
        if profile:
            path = output / f"{method}-step-1.pt"
            resume_hash = save_snapshot(path, arm, arm_identity, 1)
        remaining, evaluated = advance_arm(
            arm,
            corpus,
            batches,
            validation,
            settings,
            completed=1,
            stop=final_step,
            final_step=final_step,
        )
        train_rows.extend(remaining)
        validation_rows.extend(evaluated)
        final_memory = arm.memory()
        if final_memory != first_memory:
            raise ValueError(
                "persistent state allocation changed after the first update"
            )
        if method in bases:
            live_bases = arm.optimizer.state_dict()["selected"]
            if any(
                not torch.equal(live_bases[name]["basis"], basis)
                for name, basis in bases[method].items()
            ):
                raise ValueError("a fixed basis changed during training")
        if profile:
            replay = new_arm(initial, bases.get(method), settings, tail)
            completed = restore_snapshot(
                path, replay, arm_identity, resume_hash, max_steps=final_step
            )
            repeated, repeated_validation = advance_arm(
                replay,
                corpus,
                batches,
                validation,
                settings,
                completed=completed,
                stop=final_step,
                final_step=final_step,
            )
            replay_verified = (
                same_state(arm.model.state_dict(), replay.model.state_dict())
                and same_state(
                    arm.optimizer.state_dict(), replay.optimizer.state_dict()
                )
                and _without_timings(remaining) == _without_timings(repeated)
                and _without_timings(evaluated) == _without_timings(repeated_validation)
            )
            if not replay_verified:
                raise RuntimeError(f"{method} checkpoint replay differed")
            del replay

        path = output / f"{method}-final.pt"
        checkpoint_hash = save_snapshot(path, arm, arm_identity, final_step)
        results[method] = {
            "initial_model_tensor_sha256": initial_hashes,
            "final_model_tensor_sha256": model_hashes(arm.model),
            "model_parameter_bytes": sum(
                p.numel() * p.element_size() for p in arm.model.parameters()
            ),
            "memory_at_step_zero": start_memory,
            "memory_after_first_step": first_memory,
            "memory_final": final_memory,
            "training": train_rows,
            "validation": validation_rows,
            "optimizer_settings": {
                **adamw_options(settings),
                "tail_scale": tail if method in bases else None,
                "global_grad_clip": settings.grad_clip_norm,
            },
            "exact_resume_verified": replay_verified,
            "interruption_checkpoint_sha256": resume_hash if profile else None,
            "final_checkpoint": {"file": path.name, "sha256": checkpoint_hash},
        }
        write_report(output / f"{method}.json", results[method])
        del arm
    reproducibility, pooled, ref = (results[method] for method in METHODS)
    for arm in (pooled, ref):
        if [row["window_indices"] for row in arm["training"]] != [
            row["window_indices"] for row in reproducibility["training"]
        ] or arm["validation"][0]["loss"] != reproducibility["validation"][0]["loss"]:
            raise ValueError(
                "arms did not share their initialization or continuation schedule"
            )
    for key in ("memory_at_step_zero", "memory_after_first_step", "memory_final"):
        if reproducibility[key] != pooled[key]:
            raise ValueError("projected arms have different persistent state budgets")
    if (
        reproducibility["memory_final"]["common_state_bytes"]
        != ref["memory_final"]["common_state_bytes"]
    ):
        raise ValueError("common parameter state differs from the AdamW reference")
    return results
