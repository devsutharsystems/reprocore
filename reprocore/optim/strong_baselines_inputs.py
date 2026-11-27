"""Read-only historical verification and pre-outcome input freezing for Task 018."""

import json
import shutil
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import torch

from reprocore.analysis.gradients import projection_weights
from reprocore.analysis.multiseed import _verified_json
from reprocore.analysis.reproducibility import _load_model
from reprocore.data.tokenizer import ByteTokenizer
from reprocore.data.wikitext import sha256_file
from reprocore.training.checkpoint import load_checkpoint
from reprocore.training.config import ExperimentConfig
from reprocore.training.metrics import check_metrics_history

from . import optimizer_study as legacy
from .checkpoint import CPU, model_hashes
from .independent_seed_inputs import (
    historical_recipe,
    load_corpus,
    now,
    seal_json,
    seed_config,
)
from .orientation_study import _read_sealed
from .strong_baselines_optim import basis_record, random_basis

PROTOCOL = "protocol.json"
LEARNED = ("reproducibility", "energy_pooled")


def design(config):
    runs, blocks = [], []
    selection = config["selection"]
    replay = config["replay"]
    for checkpoint in config["checkpoints"]:
        seed = checkpoint["initialization_seed"]

        def add(variant, mode, selector=None, plan=None, lr=None, *, seed=seed):
            run_id = f"seed-{seed}-{variant}"
            runs.append(
                {
                    "id": run_id,
                    "variant": variant,
                    "seed": seed,
                    "plan": plan,
                    "mode": mode,
                    "selector": selector,
                    "selected_lr": lr,
                    "basis_key": (f"{seed}-{plan}" if plan else f"{seed}-{selector}")
                    if selector
                    else None,
                    "replay": seed == replay["initialization_seed"]
                    and variant in replay["variants"],
                }
            )
            return run_id

        shared = {}
        for selector in selection["random_seeds"]:
            for mode in ("adaptive", "tail_only"):
                key = f"{selector}-{mode}"
                shared[key] = add(key, mode, selector)
        for lr in config["continuation"]["first_order_lrs"]:
            key = f"first_order-{lr:.3f}"
            shared[key] = add(key, "first_order", lr=lr)
        shared["adamw"] = add("adamw", "adamw")
        for plan in selection["plans"]:
            arms = shared.copy()
            for selector in LEARNED:
                for mode in ("adaptive", "tail_only"):
                    key = f"{selector}-{mode}"
                    arms[key] = add(f"{plan}-{key}", mode, selector, plan)
            blocks.append({"seed": seed, "plan": plan, "runs": arms})
    if (
        len(runs) != 48
        or len({r["id"] for r in runs}) != 48
        or sum(r["replay"] for r in runs) != 6
    ):
        raise ValueError("unexpected Task 018 run grid or replay design")
    return {"runs": runs, "blocks": blocks}


def read_history(config, paths):
    history = {
        name: _verified_json(paths["task016"] / name, digest)
        for name, digest in config["archive_sha256"].items()
    }
    old = history["pre_training_protocol.json"]
    lock = history["input_lock.json"]
    if (
        lock["pre_training_protocol_sha256"]
        != config["archive_sha256"]["pre_training_protocol.json"]
        or old["artifact_sha256"] != lock["frozen_artifact_sha256"]
        or any(
            old["artifact_sha256"][name] != config["archive_sha256"][name]
            for name in (
                "calibration_A.json",
                "calibration_B.json",
                "dataset_manifest.json",
                "tokenizer_provenance.json",
                "warm_start_recipe.json",
            )
        )
    ):
        raise ValueError("Task 016 provenance locks disagree")
    experiment, metadata = historical_recipe(paths["task008"], old["historical_inputs"])
    warm = history["warm_start_recipe.json"]
    if (
        ExperimentConfig.from_mapping(warm["archived_task008_configuration"])
        != experiment
        or warm["archived_task008_runtime"] != metadata["runtime"]
        or experiment.model.dropout != 0
        or experiment.data.batch_size != config["continuation"]["batch_size"]
        or experiment.data.context_length != config["continuation"]["context_length"]
        or any(
            config["continuation"]["training"][key]
            != json.loads(json.dumps(getattr(experiment.training, key)))
            for key in (
                "learning_rate",
                "weight_decay",
                "betas",
                "epsilon",
                "grad_clip_norm",
                "device",
            )
        )
    ):
        raise ValueError("Task 018 continuation or historical recipe differs")
    return history, experiment


def load_inputs(config, paths):
    history, experiment = read_history(config, paths)
    corpus = load_corpus(paths, history["pre_training_protocol.json"], experiment)
    if corpus.manifest != history["dataset_manifest.json"]:
        raise ValueError("Task 016 and current train/validation fingerprints differ")
    return history, experiment, corpus


def freeze_schedule(config, history, corpus):
    # Reproduce the archived A/B records as a data-only verification and make
    # exactly one continuation draw with the established sampler.
    continuation = config["continuation"]
    regenerated, schedules = legacy.freeze_plans(
        corpus,
        {
            "selection": config["selection"],
            "continuation": {
                **continuation,
                "schedules": {"234": continuation["schedule_seed"]},
            },
        },
    )
    excluded = set()
    for label, plan in regenerated.items():
        archived = history[f"calibration_{label}.json"]
        if archived != {**plan, "retry_count": 0} or archived["status"] != "valid":
            raise ValueError(
                f"calibration plan {label} differs from the historical training-only plan"
            )
        excluded.update(
            record["index"]
            for records in archived["pairs"][0].values()
            for record in records
        )
    schedule = schedules["234"]
    indices = [record["index"] for batch in schedule["batches"] for record in batch]
    exact_overlap = sorted(set(indices) & excluded)
    if (
        exact_overlap
        or len(set(indices)) != 640
        or sorted(excluded) != schedule["excluded_window_indices"]
    ):
        raise ValueError(
            "continuation schedule repeats a window or overlaps calibration"
        )
    return {
        **schedule,
        "train_validation_fingerprint": corpus.manifest["train_validation_fingerprint"],
        "exact_calibration_window_overlap": exact_overlap,
        "overlap_policy": "Exclude all historical calibration indices before the sole draw.",
    }


def schedule_indices(schedule):
    return tuple(
        tuple(record["index"] for record in batch) for batch in schedule["batches"]
    )


def read_source_model(experiment, path, record):
    path = Path(path)
    if sha256_file(path) != record["sha256"]:
        raise ValueError(f"checkpoint SHA-256 differs: {path}")
    checkpoint = load_checkpoint(path)
    if sha256_file(path) != record["sha256"]:
        raise ValueError(f"checkpoint changed during loading: {path}")
    if (
        checkpoint.completed_step != 80
        or checkpoint.device != "cpu"
        or ExperimentConfig.from_mapping(checkpoint.config) != experiment
    ):
        raise ValueError("warm checkpoint step, recipe or device differs")
    model, _ = _load_model(experiment, path, checkpoint=checkpoint)
    if model_hashes(model) != record["model_tensor_sha256"]:
        raise ValueError("checkpoint model hashes or tied aliases differ")
    return model, checkpoint


def verify_checkpoint(experiment, paths, history, pair):
    seed = pair["initialization_seed"]
    directory = paths["task016"] / "warm" / f"seed-{seed}"
    locked = history["input_lock.json"]["checkpoint_records"][str(seed)]
    record = locked["step_80"]
    path = directory / record["file"]
    recipe = history["warm_start_recipe.json"]
    if (
        record["sha256"] != pair["sha256"]
        or locked["shuffle_seed"] != pair["shuffle_seed"]
        or locked["initialization_seed"] != seed
        or not locked["warm_replay"]["verified"]
        or ExperimentConfig.from_mapping(recipe["configurations_by_seed"][str(seed)])
        != experiment
        or path.stat().st_size != record["size_bytes"]
    ):
        raise ValueError("Task 016 checkpoint lock, recipe or seed differs")
    manifest = _verified_json(
        directory / "training_manifest.json", locked["training_manifest_sha256"]
    )
    metadata = _verified_json(
        directory / "metadata.json", manifest["training_metadata_sha256"]
    )
    model, checkpoint = read_source_model(experiment, path, record)
    schema = {
        name: {"shape": list(tensor.shape), "dtype": str(tensor.dtype)}
        for name, tensor in checkpoint.model_state.items()
    }
    if (
        schema != record["model_tensor_schema"]
        or sum(p.numel() for p in model.parameters()) != record["model_parameter_count"]
        or checkpoint.metadata_sha256 != manifest["training_metadata_sha256"]
        or checkpoint.metrics_sha256 != manifest["metrics_sha256"]
        or ExperimentConfig.from_mapping(metadata["config"]) != experiment
        or ExperimentConfig.from_mapping(manifest["config"]) != experiment
        or metadata["optimizer"] != "AdamW"
        or metadata["device"] != "cpu"
        or metadata["runtime"] != recipe["archived_task008_runtime"]
        or manifest["checkpoints"][-1]["sha256"] != pair["sha256"]
    ):
        raise ValueError("warm checkpoint schema or training metadata differs")
    history_hash = sha256()
    for line in check_metrics_history(
        directory / "metrics.jsonl", 80, checkpoint.elapsed_seconds
    ):
        history_hash.update(line)
    if history_hash.hexdigest() != checkpoint.metrics_sha256:
        raise ValueError("checkpoint training metrics differ")
    states = checkpoint.optimizer_state["state"]
    groups = checkpoint.optimizer_state["param_groups"]
    parameters = tuple(model.parameters())
    if (
        len(groups) != 1
        or len(states) != len(parameters)
        or set(groups[0]["params"]) != states.keys()
        or any(
            groups[0][key] != value
            for key, value in {
                "lr": experiment.training.learning_rate,
                "eps": experiment.training.epsilon,
                "betas": experiment.training.betas,
                "weight_decay": experiment.training.weight_decay,
            }.items()
        )
    ):
        raise ValueError("warm checkpoint AdamW identities or hyperparameters differ")
    for param, index in zip(parameters, groups[0]["params"], strict=True):
        state = states[index]
        if (
            state.keys() != {"exp_avg", "exp_avg_sq", "step"}
            or state["step"].shape != ()
            or state["step"].item() != 80
            or any(
                state[key].shape != param.shape or state[key].dtype != param.dtype
                for key in ("exp_avg", "exp_avg_sq")
            )
            or (state["exp_avg_sq"] < 0).any()
        ):
            raise ValueError("warm checkpoint AdamW tensor schema or step differs")
    expected_rng = (
        torch.Generator(device=CPU).manual_seed(pair["shuffle_seed"]).get_state()
    )
    sampler = checkpoint.sampler_state
    if (
        sampler["epoch"] != 0
        or sampler["batches_consumed"] != 80
        or not torch.equal(sampler["epoch_rng"], expected_rng)
    ):
        raise ValueError("warm checkpoint cursor or shuffle RNG differs")
    if not all_finite(
        (
            checkpoint.model_state,
            checkpoint.optimizer_state,
            checkpoint.rng_state,
            sampler,
            checkpoint.validation_rng,
        )
    ):
        raise ValueError("nonfinite warm checkpoint tensor")
    return {
        **pair,
        **record,
        "path": str(path),
        "warm_metadata_sha256": checkpoint.metadata_sha256,
        "verified_finite": True,
        "verified_training_updates": 80,
    }, {name: list(p.shape) for name, p in projection_weights(model).items()}


def all_finite(value):
    if isinstance(value, torch.Tensor):
        return torch.isfinite(value).all().item()
    if isinstance(value, dict):
        return all(all_finite(x) for x in value.values())
    if isinstance(value, (list, tuple)):
        return all(all_finite(x) for x in value)
    return True


def _save_bases(directory, bases, record):
    file = directory / "bases.pt"
    with file.open("xb") as stream:
        torch.save(bases, stream)
    return {
        **record,
        "file": str(file.relative_to(directory.parent.parent)),
        "file_sha256": sha256_file(file),
        "tensors": {
            method: {name: basis_record(t) for name, t in tensors.items()}
            for method, tensors in bases.items()
        },
    }


def prepare_bases(output, config, experiment, corpus, records, history):
    selection = config["selection"]
    manifest = {}
    for pair in config["checkpoints"]:
        seed = pair["initialization_seed"]
        source = records[str(seed)]
        model, _ = read_source_model(
            seed_config(experiment, pair), source["path"], source
        )
        shapes = config["eligible_parameters"]
        for method, basis_seed in selection["random_seeds"].items():
            key = f"{seed}-{method}"
            directory = output / "bases" / key
            directory.mkdir(parents=True)
            started = perf_counter()
            try:
                tensors = {
                    name: random_basis(
                        rows,
                        selection["rank"],
                        basis_seed=basis_seed,
                        initialization_seed=seed,
                        parameter=name,
                    )
                    for name, (rows, _) in shapes.items()
                }
                elapsed = perf_counter() - started
                manifest[key] = _save_bases(
                    directory,
                    {method: tensors},
                    {
                        "status": "valid",
                        "random_seed": basis_seed,
                        "random_basis_generation_seconds": elapsed,
                    },
                )
            except legacy.RUN_ERRORS as exc:
                manifest[key] = {
                    "status": "invalid",
                    "failure": legacy.failure(exc, "random_basis_failure"),
                }
        for plan in selection["plans"]:
            key = f"{seed}-{plan}"
            directory = output / "bases" / key
            tensors, calibration = legacy._fit(
                directory,
                model,
                corpus,
                history[f"calibration_{plan}.json"],
                config,
                {
                    "initial_model_tensor_sha256": source["model_tensor_sha256"],
                    "seed": seed,
                    "plan": plan,
                },
            )
            if tensors is not None:
                try:
                    calibration = _save_bases(directory, tensors, calibration)
                except legacy.RUN_ERRORS as exc:
                    calibration.update(
                        status="invalid",
                        failure=legacy.failure(exc, "calibration_basis_failure"),
                    )
            manifest[key] = calibration
        del model
    return manifest


def verify_basis_manifest(output, config, manifest):
    for record in manifest.values():
        if "provenance_sha256" in record:
            _verified_json(
                output / record["provenance_file"], record["provenance_sha256"]
            )
        if record["status"] == "valid":
            for method in record["tensors"]:
                fetch_bases(output, config, record, method)


def fetch_bases(output, config, record, method):
    path = output / record["file"]
    if sha256_file(path) != record["file_sha256"]:
        raise ValueError("frozen basis file SHA-256 differs")
    tensors = torch.load(path, map_location=CPU, weights_only=True)[method]
    if (
        sha256_file(path) != record["file_sha256"]
        or tensors.keys() != config["eligible_parameters"].keys()
    ):
        raise ValueError("frozen bases changed or eligible parameter set differs")
    for name, (rows, _) in config["eligible_parameters"].items():
        tensor = tensors[name]
        if (
            tensor.shape != (rows, config["selection"]["rank"])
            or tensor.dtype != torch.float32
            or basis_record(tensor) != record["tensors"][method][name]
        ):
            raise ValueError(
                f"frozen basis shape, hash or Gram error differs for {name}"
            )
    return tensors


def freeze(output, config_path, config, paths, revision, environment, started):
    if (
        config["schema_version"] != 1
        or config["study"] != "ReproCore Task 018"
        or not revision["git_head"].startswith(config["git_head"])
    ):
        raise ValueError("Task 018 config schema or starting Git HEAD differs")
    stage = "historical_input_verification"
    try:
        history, experiment = read_history(config, paths)
        stage = "corpus_fingerprint_mismatch"
        corpus = load_corpus(paths, history["pre_training_protocol.json"], experiment)
        if corpus.manifest != history["dataset_manifest.json"]:
            raise ValueError(
                "Task 016 and current train/validation fingerprints differ"
            )
        tokenizer = history["tokenizer_provenance.json"]
        if tokenizer != {
            "name": experiment.tokenizer,
            "encoding": "UTF-8",
            "vocab_size": ByteTokenizer.vocab_size,
            "eod_token_id": ByteTokenizer.eod_token_id,
            "implementation_sha256": revision["source_files_sha256"][
                "reprocore/data/tokenizer.py"
            ],
        }:
            raise ValueError("archived tokenizer implementation differs")
        stage = "checkpoint_provenance"
        records = {}
        for pair in config["checkpoints"]:
            spec = seed_config(experiment, pair)
            records[str(spec.training.seed)], eligible = verify_checkpoint(
                spec, paths, history, pair
            )
            if (
                eligible
                != history["pre_training_protocol.json"]["selection"][
                    "eligible_matrices"
                ]
            ):
                raise ValueError("eligible projection weights differ from Task 016")
        stage = "calibration_plan_mismatch"
        schedule = freeze_schedule(config, history, corpus)
        free = shutil.disk_usage(output).free
        if free < config["runtime"]["max_artifact_bytes"]:
            raise ValueError("insufficient disk for the planned result archive")
    except legacy.RUN_ERRORS as exc:
        raise legacy.InvalidRun(legacy.failure(exc, stage)["code"], str(exc)) from exc

    config.update(eligible_parameters=eligible)
    assets = {
        **{
            name: history[name]
            for name in (
                "dataset_manifest.json",
                "tokenizer_provenance.json",
                "warm_start_recipe.json",
                "calibration_A.json",
                "calibration_B.json",
            )
        },
        "schedule_234.json": schedule,
        "model_provenance.json": records,
        "design.json": design(config),
    }
    digests = {
        name: seal_json(output / name, payload) for name, payload in assets.items()
    }
    for plan in config["selection"]["plans"]:
        name = f"calibration_{plan}.json"
        if digests[name] != config["archive_sha256"][name]:
            raise ValueError("Task 018 saved calibration bytes differ from Task 016")
    config.update(
        frozen_at_utc=now(),
        source_revision=revision,
        execution_environment=environment,
        versioned_config_sha256=sha256_file(config_path),
        architecture=asdict(experiment.model),
        artifact_sha256=digests,
        available_disk_bytes_at_freeze=free,
        validation_target_tokens=len(corpus.datasets["validation"])
        * corpus.context_length,
    )
    bases = prepare_bases(output, config, experiment, corpus, records, history)
    config["artifact_sha256"]["basis_manifest.json"] = seal_json(
        output / "basis_manifest.json", bases
    )
    config["pre_outcome_preparation_seconds"] = perf_counter() - started
    return seal_json(output / PROTOCOL, config)


def load_frozen(output, config_path, paths, revision, environment):
    config, digest = _read_sealed(output / PROTOCOL)
    if (
        config["source_revision"] != revision
        or config["execution_environment"] != environment
        or config["versioned_config_sha256"] != sha256_file(config_path)
    ):
        raise ValueError("frozen source, configuration or environment changed")
    assets = {
        name: _verified_json(output / name, expected)
        for name, expected in config["artifact_sha256"].items()
    }
    _, experiment, corpus = load_inputs(config, paths)
    schedule = assets["schedule_234.json"]
    dataset = corpus.datasets["train"]
    indices = schedule_indices(schedule)
    if (
        corpus.manifest != assets["dataset_manifest.json"]
        or assets["design.json"] != design(config)
        or len(indices) != 80
        or any(len(batch) != 8 for batch in indices)
        or len({i for batch in indices for i in batch}) != 640
        or any(
            record != dataset.example_record(record["index"])
            for batch in schedule["batches"]
            for record in batch
        )
        or set()
        .union(*map(set, indices))
        .intersection(schedule["excluded_window_indices"])
    ):
        raise ValueError("frozen design, schedule or corpus integrity mismatch")
    verify_basis_manifest(output, config, assets["basis_manifest.json"])
    return config, digest, assets, experiment, corpus
