"""Freeze Task 016 inputs and verify fresh Task 008-style warm starts."""

import json
import shutil
from dataclasses import asdict, replace
from datetime import UTC, datetime
from time import perf_counter

import torch

from reprocore.analysis.gradients import projection_weights
from reprocore.analysis.multiseed import (
    _seed_config,
    _train_seed,
    _validated_checkpoints,
    _verified_json,
    load_protocol,
)
from reprocore.analysis.reproducibility import _load_model, write_report
from reprocore.data.tokenizer import ByteTokenizer
from reprocore.data.wikitext import load_wikitext_train_validation, sha256_file
from reprocore.training.checkpoint import load_checkpoint, restore_training_state
from reprocore.training.config import ExperimentConfig
from reprocore.training.experiment import run_experiment
from reprocore.training.metrics import check_metrics_history

from . import optimizer_study as legacy
from .checkpoint import CPU, model_hashes, same_state
from .orientation_study import _artifact_bytes, _read_sealed, _seal

PROTOCOL = "pre_training_protocol.json"
LOCK = "input_lock.json"
MODELS = ((186, 187), (188, 189), (190, 191))


def now():
    return datetime.now(UTC).isoformat()


def seal_json(path, record):
    write_report(path, record)
    return _seal(path)


def seed_config(experiment, pair):
    return _seed_config(
        experiment,
        {
            "initialization": pair["initialization_seed"],
            "shuffle": pair["shuffle_seed"],
        },
    )


def historical_recipe(task008, hashes):
    archive = task008 / "analysis_protocol.json"
    _verified_json(archive, hashes["task008_protocol"])
    _, experiment, settings = load_protocol(archive)
    metadata = _verified_json(
        task008 / "experiment/seed-180/metadata.json",
        hashes["task008_training_metadata"],
    )
    runtime = metadata["runtime"]
    if (
        ExperimentConfig.from_mapping(metadata["config"]) != experiment
        or metadata["optimizer"] != "AdamW"
        or metadata["device"] != "cpu"
        or runtime["torch_default_dtype"] != "torch.float32"
        or settings.checkpoint_steps != (40, 80)
    ):
        raise ValueError("archived Task 008 recipe differs from recorded training")
    return experiment, metadata


def load_corpus(paths, protocol, experiment):
    full_manifest = _verified_json(
        paths["full_manifest"], protocol["historical_inputs"]["full_corpus_manifest"]
    )
    reference = _verified_json(
        paths["task008"] / "dataset_manifest.json",
        protocol["historical_inputs"]["task008_dataset_manifest"],
    )
    corpus = load_wikitext_train_validation(
        paths["corpus"],
        experiment.dataset,
        experiment.data.context_length,
        full_manifest,
    )
    if corpus.manifest != reference or set(corpus.datasets) != {"train", "validation"}:
        raise ValueError("corpus differs from the Task 008 train/validation archive")
    return corpus


def make_plans(corpus, protocol):
    if set(corpus.datasets) != {"train", "validation"}:
        raise ValueError(
            "Task 016 accepts only official train and validation partitions"
        )
    plans, schedules = legacy.freeze_plans(corpus, protocol)
    artifacts = {}
    for name, plan in plans.items():
        artifacts[f"calibration_{name}.json"] = {**plan, "retry_count": 0}
    for name, schedule in schedules.items():
        artifacts[f"schedule_{name}.json"] = {
            **schedule,
            "calibration_window_overlap": [],
            "overlap_policy": "Exclude all exact calibration window indices before drawing.",
        }
    return artifacts


def freeze(output, config, paths, revision, environment):
    protocol = json.loads(config.read_bytes())
    if (
        protocol["schema_version"] != 1
        or protocol["study"] != "ReproCore Task 016"
        or not revision["git_head"].startswith(protocol["git_head"])
        or tuple(
            (pair["initialization_seed"], pair["shuffle_seed"])
            for pair in protocol["checkpoints"]
        )
        != MODELS
    ):
        raise ValueError("wrong Task 016 protocol identity, HEAD or seed assignments")
    hashes = protocol["historical_inputs"]
    experiment, metadata = historical_recipe(paths["task008"], hashes)
    warm = protocol["warm_start"]
    runtime = protocol["runtime"]
    historical = metadata["runtime"]
    if (
        warm["step"] != experiment.training.max_steps
        or warm["deterministic_algorithms"]
        != historical["torch_deterministic_algorithms"]
        or historical["torch_num_threads"] != runtime["threads"]
        or historical["torch_num_interop_threads"] != runtime["interop_threads"]
        or historical["pytorch"] != runtime["torch_version"]
        or historical["torch_float32_matmul_precision"] != "highest"
    ):
        raise ValueError("warm-start runtime differs from the archived Task 008 recipe")
    corpus = load_corpus(paths, protocol, experiment)
    initial, _ = _load_model(experiment, None)
    count = sum(p.numel() for p in initial.parameters())
    if count != metadata["parameter_count"] or count != 87616:
        raise ValueError("unexpected Task 008 parameter count")
    eligible = {name: list(p.shape) for name, p in projection_weights(initial).items()}
    if len(eligible) != protocol["selection"]["projection_count"]:
        raise ValueError("unexpected eligible parameter set")
    protocol["selection"]["eligible_matrices"] = eligible
    tokenizer = {
        "name": experiment.tokenizer,
        "encoding": "UTF-8",
        "vocab_size": ByteTokenizer.vocab_size,
        "eod_token_id": ByteTokenizer.eod_token_id,
        "implementation_sha256": revision["source_files_sha256"][
            "reprocore/data/tokenizer.py"
        ],
    }
    recipe = {
        "archived_task008_configuration": asdict(experiment),
        "archived_task008_runtime": historical,
        "optimizer": warm["optimizer"],
        "procedure": warm["recipe"],
        "checkpoint_steps": [40, 80],
        "training_target_tokens_per_seed": 40960,
        "configurations_by_seed": {
            str(pair["initialization_seed"]): asdict(seed_config(experiment, pair))
            for pair in protocol["checkpoints"]
        },
    }
    previous = _verified_json(paths["task015_summary"], hashes["task015_summary"])
    context = {
        "by_seed": [
            {
                "initialization_seed": row["initialization_seed"],
                "mean_delta": row["selection"]["canonical"]["delta_repro_minus_pooled"],
            }
            for row in previous["by_seed"]
        ],
        **previous["selection_by_orientation"]["canonical"]["delta_repro_minus_pooled"],
    }
    available = shutil.disk_usage(output).free
    if available < runtime["max_artifact_bytes"]:
        raise ValueError("insufficient free disk for the frozen artifact budget")
    artifacts = {
        "warm_start_recipe.json": recipe,
        "dataset_manifest.json": corpus.manifest,
        "tokenizer_provenance.json": tokenizer,
        "design.json": {"blocks": legacy.crossed_blocks(protocol)},
        "historical_task015.json": context,
        **make_plans(corpus, protocol),
    }
    digests = {
        name: seal_json(output / name, value) for name, value in artifacts.items()
    }
    protocol.update(
        frozen_at_utc=now(),
        versioned_config_sha256=sha256_file(config),
        source_revision=revision,
        execution_environment=environment,
        artifact_sha256=digests,
        warm_start_recipe=recipe,
        tokenizer=tokenizer,
        model=asdict(experiment.model),
        model_parameter_count=count,
        dataset={
            **asdict(experiment.dataset),
            "train_validation_fingerprint": corpus.manifest[
                "train_validation_fingerprint"
            ],
            "train_windows": len(corpus.datasets["train"]),
            "validation_windows": len(corpus.datasets["validation"]),
            "validation_target_tokens": len(corpus.datasets["validation"])
            * corpus.context_length,
            "verified_partitions": ["train", "validation"],
            "test_shard_opened": False,
        },
        available_disk_bytes_at_freeze=available,
    )
    return seal_json(output / PROTOCOL, protocol)


def load_frozen(output, paths, revision, environment):
    protocol, digest = _read_sealed(output / PROTOCOL)
    if (
        protocol["source_revision"] != revision
        or protocol["execution_environment"] != environment
    ):
        raise ValueError(
            "source or execution environment changed since protocol freeze"
        )
    artifacts = {
        name: _verified_json(output / name, expected)
        for name, expected in protocol["artifact_sha256"].items()
    }
    experiment = ExperimentConfig.from_mapping(
        artifacts["warm_start_recipe.json"]["archived_task008_configuration"]
    )
    corpus = load_corpus(paths, protocol, experiment)
    if (
        corpus.manifest != artifacts["dataset_manifest.json"]
        or artifacts["design.json"]["blocks"] != legacy.crossed_blocks(protocol)
        or any(
            artifacts[name] != plan
            for name, plan in make_plans(corpus, protocol).items()
        )
    ):
        raise ValueError(
            "frozen corpus, plans or design no longer match the realized inputs"
        )
    return protocol, digest, artifacts, experiment, corpus


def verified_models(directory, experiment, manifest, steps):
    fresh, _ = _load_model(experiment, None)
    names = fresh.state_dict()
    initial_hashes = model_hashes(fresh)
    tied = {}
    canonical_names = {id(param): name for name, param in fresh.named_parameters()}
    for name, param in fresh.named_parameters(remove_duplicate=False):
        tied[name] = canonical_names[id(param)]
    if (
        manifest["initialization_seed"] != experiment.training.seed
        or manifest["shuffle_seed"] != experiment.data.seed
        or [c["step"] for c in manifest["checkpoints"]] != list(steps)
    ):
        raise ValueError("training manifest has the wrong seed or checkpoint steps")
    for model, entry in _validated_checkpoints(directory, experiment, manifest):
        path = directory / entry["file"]
        checkpoint = load_checkpoint(path)
        if sha256_file(path) != entry["sha256"]:
            raise ValueError("checkpoint changed during validation")
        state = checkpoint.model_state
        if state.keys() != names.keys() or any(
            value.shape != names[name].shape
            or not torch.isfinite(value).all()
            or not torch.equal(value, state[tied[name]])
            for name, value in state.items()
        ):
            raise ValueError(
                "checkpoint names, shapes, tied weights or finiteness differ"
            )
        optimizer = torch.optim.AdamW(
            fresh.parameters(),
            lr=experiment.training.learning_rate,
            weight_decay=experiment.training.weight_decay,
            betas=experiment.training.betas,
            eps=experiment.training.epsilon,
        )
        restore_training_state(checkpoint, fresh, optimizer)
        for moment in optimizer.state.values():
            if any(not torch.isfinite(value).all() for value in moment.values()):
                raise ValueError("nonfinite warm-start optimizer state")
        expected_rng = (
            torch.Generator(device=CPU).manual_seed(experiment.data.seed).get_state()
        )
        if (
            checkpoint.sampler_state["epoch"] != 0
            or checkpoint.sampler_state["batches_consumed"] != entry["step"]
            or not torch.equal(checkpoint.sampler_state["epoch_rng"], expected_rng)
        ):
            raise ValueError(
                "checkpoint sampler differs from frozen shuffle seed or step"
            )
        entry.pop("checkpoint_path")
        hashes = model_hashes(model)
        if hashes == initial_hashes:
            raise ValueError("checkpoint weights are identical to initialization")
        yield (
            model,
            checkpoint,
            {
                **entry,
                "initialization_model_tensor_sha256": initial_hashes,
                "model_tensor_sha256": hashes,
                "model_tensor_schema": {
                    name: {"shape": list(value.shape), "dtype": str(value.dtype)}
                    for name, value in state.items()
                },
                "model_parameter_count": sum(p.numel() for p in model.parameters()),
                "verified_adamw_optimizer_step": checkpoint.completed_step,
                "verified_shuffle_seed": experiment.data.seed,
            },
        )


def replay_warm_start(source, replay, experiment, corpus, left, right):
    started = perf_counter()
    replay.mkdir()
    shutil.copyfile(source / "metadata.json", replay / "metadata.json")
    metrics = source / "metrics.jsonl"
    (replay / "metrics.jsonl").write_bytes(
        b"".join(
            check_metrics_history(
                metrics,
                left.completed_step,
                left.elapsed_seconds,
                allow_later_steps=True,
            )
        )
    )
    interruption = source / "checkpoints" / f"step-{left.completed_step:08d}.pt"
    resumed = replace(
        experiment,
        training=replace(experiment.training, resume_checkpoint=str(interruption)),
    )
    run_experiment(resumed, replay, corpus=corpus)
    path = replay / "checkpoints" / f"step-{right.completed_step:08d}.pt"
    checkpoint = load_checkpoint(path)
    fields = (
        "model_state",
        "optimizer_state",
        "rng_state",
        "sampler_state",
        "validation_rng",
    )
    for field in fields:
        if not same_state(getattr(checkpoint, field), getattr(right, field)):
            raise ValueError(f"warm-start replay differs in {field}")
    expected, actual = (
        [json.loads(line) for line in path.read_bytes().splitlines()]
        for path in (metrics, replay / "metrics.jsonl")
    )
    if legacy.pilot._without_timings(expected) != legacy.pilot._without_timings(actual):
        raise ValueError(
            "warm-start replay differs in numerical training or validation rows"
        )
    return {
        "verified": True,
        "restored_after_step": left.completed_step,
        "through_step": right.completed_step,
        "exact_checkpoint_fields": list(fields),
        "exact_numerical_metrics": True,
        "replayed_checkpoint_sha256": sha256_file(path),
        "replayed_metrics_sha256": sha256_file(replay / "metrics.jsonl"),
        "wall_seconds": perf_counter() - started,
    }


def resource_check(path, protocol):
    limits = protocol["runtime"]
    if (
        legacy.peak_rss_bytes() > limits["max_process_peak_rss_bytes"]
        or _artifact_bytes(path) > limits["max_artifact_bytes"]
    ):
        raise legacy.InvalidRun(
            "resource_limit", "process RSS or artifact budget exceeded"
        )


def train_warm_starts(directory, protocol, digest, experiment, corpus, progress):
    root = directory.parent
    started = perf_counter()
    runtime = protocol["runtime"]
    steps = tuple(protocol["warm_start_recipe"]["checkpoint_steps"])
    pairs = protocol["checkpoints"]
    first = seed_config(experiment, pairs[0])
    short = runtime["warm_profile_steps"]
    profile = replace(
        first,
        training=replace(
            first.training, max_steps=short, checkpoint_interval=1, eval_interval=short
        ),
    )
    profile_dir = directory / "profile"
    profile_manifest = _train_seed(
        profile,
        corpus,
        profile_dir,
        tuple(range(1, short + 1)),
        {"protocol_sha256": digest, "phase": "profile"},
        progress,
    )
    list(
        verified_models(
            profile_dir, profile, profile_manifest, tuple(range(1, short + 1))
        )
    )
    elapsed = perf_counter() - started
    estimate = elapsed * (steps[-1] + steps[-1] - steps[0]) * len(pairs) / short
    storage_estimate = (
        _artifact_bytes(root) + _artifact_bytes(profile_dir) * len(pairs) * 2
    )
    seal_json(
        directory / "profile.json",
        {
            "protocol_sha256": digest,
            "profile_steps": short,
            "wall_seconds": elapsed,
            "estimated_warm_training_and_replay_seconds": estimate,
            "estimated_artifact_bytes": storage_estimate,
            "process_peak_rss_bytes": legacy.peak_rss_bytes(),
        },
    )
    if (
        estimate > runtime["max_estimated_wall_seconds_per_phase"]
        or storage_estimate > runtime["max_artifact_bytes"]
    ):
        raise legacy.InvalidRun(
            "resource_limit", "warm profile exceeds estimated runtime or storage budget"
        )
    resource_check(root, protocol)
    records = {}
    for pair in pairs:
        config = seed_config(experiment, pair)
        seed = config.training.seed
        destination = directory / f"seed-{seed}"
        manifest = _train_seed(
            config,
            corpus,
            destination,
            steps,
            {
                "protocol_sha256": digest,
                "dataset_manifest_sha256": protocol["artifact_sha256"][
                    "dataset_manifest.json"
                ],
                "tokenizer_provenance_sha256": protocol["artifact_sha256"][
                    "tokenizer_provenance.json"
                ],
            },
            progress,
        )
        (_, left, early), (_, right, final) = verified_models(
            destination, config, manifest, steps
        )
        replay = replay_warm_start(
            destination, directory / f"replay-seed-{seed}", config, corpus, left, right
        )
        manifest_path = destination / "training_manifest.json"
        records[str(seed)] = {
            **pair,
            "directory": str(destination.relative_to(root)),
            "training_manifest_sha256": sha256_file(manifest_path),
            "step_40": early,
            "step_80": final,
            "warm_replay": replay,
            "training_wall_seconds": manifest["training_wall_seconds"],
            "process_peak_rss_bytes": legacy.peak_rss_bytes(),
        }
        seal_json(destination / "verification.json", records[str(seed)])
        resource_check(root, protocol)
    lock = {
        "schema_version": 1,
        "locked_at_utc": now(),
        "pre_training_protocol_sha256": digest,
        "frozen_artifact_sha256": protocol["artifact_sha256"],
        "checkpoint_records": records,
        "warm_profile_sha256": sha256_file(directory / "profile.json"),
    }
    return seal_json(root / LOCK, lock)


def load_locked_models(root, protocol, digest, experiment):
    lock, lock_digest = _read_sealed(root / LOCK)
    seeds = [str(pair["initialization_seed"]) for pair in protocol["checkpoints"]]
    if (
        lock["schema_version"] != 1
        or lock["pre_training_protocol_sha256"] != digest
        or lock["frozen_artifact_sha256"] != protocol["artifact_sha256"]
        or list(lock["checkpoint_records"]) != seeds
        or datetime.fromisoformat(lock["locked_at_utc"])
        <= datetime.fromisoformat(protocol["frozen_at_utc"])
    ):
        raise ValueError(
            "post-checkpoint lock differs from the frozen pre-training protocol"
        )
    _verified_json(root / "warm/profile.json", lock["warm_profile_sha256"])
    models = {}
    for pair in protocol["checkpoints"]:
        seed = pair["initialization_seed"]
        record = lock["checkpoint_records"][str(seed)]
        directory = root / "warm" / f"seed-{seed}"
        if (
            directory.relative_to(root).as_posix() != record["directory"]
            or any(record[key] != value for key, value in pair.items())
            or not record["warm_replay"]["verified"]
        ):
            raise ValueError("invalid locked warm-start identity")
        manifest = _verified_json(
            directory / "training_manifest.json", record["training_manifest_sha256"]
        )
        (early_model, _, early), (final_model, _, final) = verified_models(
            directory,
            seed_config(experiment, pair),
            manifest,
            tuple(protocol["warm_start_recipe"]["checkpoint_steps"]),
        )
        del early_model
        if early != record["step_40"] or final != record["step_80"]:
            raise ValueError("warm checkpoint identity changed after lock")
        replay = root / "warm" / f"replay-seed-{seed}"
        warm_replay = record["warm_replay"]
        if (
            sha256_file(replay / final["file"])
            != warm_replay["replayed_checkpoint_sha256"]
            or sha256_file(replay / "metrics.jsonl")
            != warm_replay["replayed_metrics_sha256"]
        ):
            raise ValueError("warm replay files changed after lock")
        models[seed] = final_model
    return lock, lock_digest, models
