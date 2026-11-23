"""Freeze, profile and run the Task 008 validation-only training seed study."""

import json
from collections.abc import Callable
from dataclasses import asdict, replace
from hashlib import sha256
from pathlib import Path
from time import perf_counter

from reprocore.data.wikitext import (
    WikitextSource,
    load_wikitext_train_validation,
    sha256_file,
)
from reprocore.training.checkpoint import load_checkpoint
from reprocore.training.config import ExperimentConfig
from reprocore.training.experiment import run_experiment
from reprocore.training.metrics import check_metrics_history

from .document_sampling import make_triplet_plan
from .multiseed_report import BASELINES, REPRO, summarize, write_tables
from .predictive_pilot import (
    PROTOCOL,
    ROLES,
    PredictiveSettings,
    _measure,
    _projections,
)
from .reproducibility import _load_model, analysis_runtime, write_report

PROTOCOL_FILE = "analysis_protocol.json"
PLAN_FILE = "sampling_plan.json"


def load_protocol(path: Path) -> tuple[dict, ExperimentConfig, PredictiveSettings]:
    protocol = json.loads(path.read_bytes())
    if protocol["schema_version"] != 1 or protocol["study"] != "ReproCore Task 008":
        raise ValueError("unsupported Task 008 protocol")
    experiment = ExperimentConfig.from_mapping(protocol["experiment"])
    analysis = dict(protocol["analysis"])
    for key in ("checkpoint_steps", "ranks", "projections"):
        analysis[key] = tuple(analysis[key])
    settings = PredictiveSettings(**analysis)
    if (
        not isinstance(experiment.dataset, WikitextSource)
        or experiment.dataset.corpus_fingerprint is None
        or settings.split != "validation"
    ):
        raise ValueError(
            "Task 008 requires pinned WikiText-2 and validation-only analysis"
        )
    training = experiment.training
    if (
        training.device != "cpu"
        or training.resume_checkpoint is not None
        or training.checkpoint_dir is not None
        or training.save_final_checkpoint
        or (training.checkpoint_interval, training.max_steps)
        != settings.checkpoint_steps
        or training.max_steps != 2 * settings.checkpoint_steps[0]
        or training.max_steps
        * experiment.data.batch_size
        * experiment.data.context_length
        != protocol["training_target_tokens_per_seed"]
    ):
        raise ValueError(
            "training must start fresh with the frozen CPU steps and token budget"
        )
    seeds = protocol["training_seeds"]
    if len(seeds) != 3 or any(
        len({entry[field] for entry in seeds}) != 3
        or protocol["historical"][history_key] in {entry[field] for entry in seeds}
        for field, history_key in (
            ("initialization", "initialization_seed"),
            ("shuffle", "shuffle_seed"),
        )
    ):
        raise ValueError(
            "three distinct new initialization and shuffle seeds are required"
        )
    for pair in seeds:
        _seed_config(experiment, pair)

    primary = protocol["primary"]
    if (
        primary["step"] not in settings.checkpoint_steps
        or primary["rank"] not in settings.ranks
        or primary["methods"] != [REPRO, BASELINES[0]]
        or not settings.include_a_only
        or protocol["secondary"]["baselines"] != list(BASELINES[1:])
        or protocol["secondary"]["checkpoint_rank_pairs"]
        != [
            [step, rank]
            for step in settings.checkpoint_steps
            for rank in settings.ranks
            if (step, rank) != (primary["step"], primary["rank"])
        ]
    ):
        raise ValueError(
            "primary and secondary comparisons must agree with the analysis settings"
        )
    profile_steps = protocol["runtime"]["profile_steps"]
    if (
        len(profile_steps) != 2
        or not 0 < profile_steps[0] < profile_steps[1] < settings.checkpoint_steps[-1]
        or profile_steps[1] != 2 * profile_steps[0]
        or not 1 <= protocol["runtime"]["profile_triplets"] < settings.triplet_count
    ):
        raise ValueError(
            "profile must use a smaller training budget and a triplet prefix"
        )
    return protocol, experiment, settings


def _seed_config(experiment: ExperimentConfig, pair: dict) -> ExperimentConfig:
    return replace(
        experiment,
        data=replace(experiment.data, seed=pair["shuffle"]),
        training=replace(experiment.training, seed=pair["initialization"]),
    )


def _verified_json(path: Path, expected_sha256: str) -> dict:
    encoded = path.read_bytes()
    if sha256(encoded).hexdigest() != expected_sha256:
        raise ValueError(f"SHA-256 mismatch for {path}")
    return json.loads(encoded)


def _prepare_inputs(
    protocol_path: Path, corpus_dir: Path, historical_dir: Path
) -> tuple:
    protocol, experiment, settings = load_protocol(protocol_path)
    historical = protocol["historical"]
    reference = _verified_json(
        historical_dir / "dataset_manifest.json", historical["dataset_manifest_sha256"]
    )
    reference_plan = _verified_json(
        historical_dir / PLAN_FILE, historical["sampling_plan_sha256"]
    )
    if sha256_file(historical_dir / "summary.json") != historical["summary_sha256"]:
        raise ValueError("Task 007 historical summary SHA-256 mismatch")
    corpus = load_wikitext_train_validation(
        corpus_dir, experiment.dataset, experiment.data.context_length, reference
    )
    if (
        len(corpus.datasets["train"])
        < experiment.training.max_steps * experiment.data.batch_size
    ):
        raise ValueError(
            "training corpus cannot supply the frozen full batches in one epoch"
        )
    plan = make_triplet_plan(
        corpus,
        split=settings.split,
        batch_size=settings.batch_size,
        triplet_count=settings.triplet_count,
        seed=settings.sampling_seed,
        reference_plan=reference_plan,
        overlap_bytes=protocol["sampling"]["overlap_bytes"],
    )
    return protocol, experiment, settings, corpus, plan


def prepare_study(
    protocol_path: Path, corpus_dir: Path, historical_dir: Path, output: Path
) -> None:
    """Write and hash the protocol, validated corpus manifest and sampling plan."""
    protocol, _, _, corpus, plan = _prepare_inputs(
        protocol_path, corpus_dir, historical_dir
    )
    output.mkdir(parents=True, exist_ok=False)
    with (output / PROTOCOL_FILE).open("xb") as stream:
        stream.write(protocol_path.read_bytes())
    write_report(output / PLAN_FILE, plan)
    write_report(output / "dataset_manifest.json", corpus.manifest)
    write_report(
        output / "frozen_inputs.json",
        {
            "schema_version": 1,
            "protocol_sha256": sha256_file(output / PROTOCOL_FILE),
            "sampling_plan_sha256": sha256_file(output / PLAN_FILE),
            "dataset_manifest_sha256": sha256_file(output / "dataset_manifest.json"),
            "historical": protocol["historical"],
        },
    )


def _checkpoint_records(directory: Path, steps: tuple[int, ...]) -> list[dict]:
    checkpoints = []
    for step in steps:
        path = directory / "checkpoints" / f"step-{step:08d}.pt"
        checkpoints.append(
            {
                "step": step,
                "file": str(path.relative_to(directory)),
                "sha256": sha256_file(path),
                "size_bytes": path.stat().st_size,
            }
        )
    return checkpoints


def _validated_checkpoints(
    directory: Path, experiment: ExperimentConfig, manifest: dict, *, mmap: bool = False
):
    """Load only verified fresh-run checkpoints with consistent training history."""
    if ExperimentConfig.from_mapping(manifest["config"]) != experiment:
        raise ValueError("seed manifest differs from the frozen training configuration")
    metadata_path = directory / "metadata.json"
    metadata = _verified_json(metadata_path, manifest["training_metadata_sha256"])
    if (
        ExperimentConfig.from_mapping(metadata["config"]) != experiment
        or metadata["device"] != experiment.training.device
        or metadata["optimizer"] != "AdamW"
        or metadata["runtime"]["torch_default_dtype"] != "torch.float32"
    ):
        raise ValueError("run metadata differs from the frozen training configuration")
    metrics_path = directory / "metrics.jsonl"
    if sha256_file(metrics_path) != manifest["metrics_sha256"]:
        raise ValueError("training metrics SHA-256 mismatch")
    interval = experiment.training.checkpoint_interval
    steps = tuple(range(interval, experiment.training.max_steps + 1, interval))
    checkpoints = manifest["checkpoints"]
    if [c["step"] for c in checkpoints] != list(steps):
        raise ValueError(
            "checkpoint schedule differs from the frozen training configuration"
        )

    for record in checkpoints:
        step = record["step"]
        if record["file"] != f"checkpoints/step-{step:08d}.pt":
            raise ValueError("checkpoint path differs from the expected seed directory")
        path = directory / record["file"]
        if (
            path.stat().st_size != record["size_bytes"]
            or sha256_file(path) != record["sha256"]
        ):
            raise ValueError(f"checkpoint SHA-256 mismatch: {path}")
        checkpoint = load_checkpoint(path, mmap=mmap)
        if sha256_file(path) != record["sha256"]:
            raise ValueError(f"checkpoint changed during load: {path}")
        if (
            checkpoint.completed_step != step
            or checkpoint.device != experiment.training.device
            or ExperimentConfig.from_mapping(checkpoint.config) != experiment
            or checkpoint.metadata_sha256 != manifest["training_metadata_sha256"]
        ):
            raise ValueError(
                f"checkpoint provenance differs from the frozen seed or step: {path}"
            )

        history = sha256()
        for line in check_metrics_history(
            metrics_path,
            step,
            checkpoint.elapsed_seconds,
            allow_later_steps=step < steps[-1],
        ):
            history.update(line)
        if history.hexdigest() != checkpoint.metrics_sha256:
            raise ValueError(f"checkpoint training history SHA-256 mismatch: {path}")
        model, provenance = _load_model(experiment, path, checkpoint=checkpoint)
        yield (
            model,
            {
                **record,
                **provenance,
                "metrics_prefix_sha256": checkpoint.metrics_sha256,
            },
        )


def _train_seed(experiment, corpus, directory, steps, provenance, progress) -> dict:
    started = perf_counter()
    seed = experiment.training.seed
    shuffle = experiment.data.seed
    run_experiment(
        experiment,
        directory,
        corpus=corpus,
        on_progress=lambda metrics: progress(
            f"Seed {seed} / {shuffle} · training step {metrics.step}"
        ),
    )
    manifest = {
        "schema_version": 1,
        **provenance,
        "initialization_seed": seed,
        "shuffle_seed": shuffle,
        "optimizer": "AdamW",
        "config": asdict(experiment),
        "training_target_tokens": experiment.training.max_steps
        * experiment.data.batch_size
        * experiment.data.context_length,
        "training_metadata_sha256": sha256_file(directory / "metadata.json"),
        "metrics_sha256": sha256_file(directory / "metrics.jsonl"),
        "checkpoints": _checkpoint_records(directory, steps),
        "training_wall_seconds": perf_counter() - started,
    }
    write_report(directory / "training_manifest.json", manifest)
    return manifest


def run_study(
    output: Path,
    corpus_dir: Path,
    historical_dir: Path,
    *,
    profile: bool,
    progress: Callable[[str], None] = print,
) -> dict:
    """Verify frozen inputs and train the prescribed fresh runs sequentially."""
    started = perf_counter()
    frozen = json.loads((output / "frozen_inputs.json").read_bytes())
    protocol_path = output / PROTOCOL_FILE
    _verified_json(protocol_path, frozen["protocol_sha256"])
    saved_plan = _verified_json(output / PLAN_FILE, frozen["sampling_plan_sha256"])
    dataset_manifest = _verified_json(
        output / "dataset_manifest.json", frozen["dataset_manifest_sha256"]
    )
    protocol, experiment, settings, corpus, rebuilt = _prepare_inputs(
        protocol_path, corpus_dir, historical_dir
    )
    if saved_plan != rebuilt or dataset_manifest != corpus.manifest:
        raise ValueError(
            "frozen sampling plan or dataset manifest differs from verified inputs"
        )
    experiment = experiment.bind_corpus(corpus)
    provenance = {
        key: frozen[key]
        for key in (
            "protocol_sha256",
            "sampling_plan_sha256",
            "dataset_manifest_sha256",
        )
    }
    phase = "profile" if profile else "experiment"
    directory = output / phase
    pairs = protocol["training_seeds"]
    primary = protocol["primary"]
    triplets = saved_plan["triplets"]
    if profile:
        steps = tuple(protocol["runtime"]["profile_steps"])
        count = protocol["runtime"]["profile_triplets"]
        settings = replace(settings, checkpoint_steps=steps, triplet_count=count)
        experiment = replace(
            experiment,
            training=replace(
                experiment.training,
                max_steps=steps[-1],
                checkpoint_interval=steps[0],
                eval_interval=steps[0],
            ),
        )
        pairs, triplets = pairs[:1], triplets[:count]
        primary = {**primary, "step": steps[-1]}
    else:
        profile_runtime = json.loads((output / "profile" / "runtime.json").read_bytes())
        if profile_runtime["phase"] != "profile" or any(
            profile_runtime.get(key) != value for key, value in provenance.items()
        ):
            raise ValueError(
                "completed feasibility profile does not match the frozen inputs"
            )

    directory.mkdir(exist_ok=False)
    weights = _projections(_load_model(experiment, None)[0], settings)
    matrices = {
        name: {
            "layer": int(name.split(".")[1]),
            "family": "attention" if name.split(".")[2] == "attn" else "mlp",
        }
        for name in weights
    }
    if len(matrices) != experiment.model.n_layers * len(settings.projections):
        raise ValueError("model projection weights differ from the frozen matrix set")
    raw = {
        "schema_version": 1,
        "study": protocol["study"],
        "interpretation": protocol["interpretation"],
        "phase": phase,
        "dataset_split": settings.split,
        "corpus_fingerprint": experiment.dataset.corpus_fingerprint,
        **provenance,
        "method_details": PROTOCOL,
        "runtime": analysis_runtime(),
        "design": {
            "primary": primary,
            "checkpoint_steps": list(settings.checkpoint_steps),
            "ranks": list(settings.ranks),
            "matrices": matrices,
            "training_seeds": pairs,
            "triplet_indices": [
                {
                    "triplet": triplet["triplet"],
                    "indices": {
                        role: [entry["index"] for entry in triplet[f"batch_{role}"]]
                        for role in ROLES
                    },
                }
                for triplet in triplets
            ],
        },
        "measurements": [],
    }
    setup_seconds = perf_counter() - started
    raw["checkpoints_by_seed"] = []
    training_seconds = measurement_seconds = 0.0
    for pair in pairs:
        seed_config = _seed_config(experiment, pair)
        seed = pair["initialization"]
        seed_dir = directory / f"seed-{seed}"
        manifest = _train_seed(
            seed_config,
            corpus,
            seed_dir,
            settings.checkpoint_steps,
            provenance,
            progress,
        )
        training_seconds += manifest["training_wall_seconds"]
        before_measurement = perf_counter()
        checkpoints = []
        for model, checkpoint in _validated_checkpoints(
            seed_dir, seed_config, manifest
        ):
            checkpoints.append(checkpoint)
            rows = _measure(
                model,
                corpus.datasets[settings.split],
                triplets,
                settings,
                checkpoint["step"],
            )
            for row in rows:
                scores = {
                    name: item["energy"]["c"] for name, item in row["methods"].items()
                }
                row.update(
                    initialization_seed=seed,
                    shuffle_seed=pair["shuffle"],
                    matrix_family=matrices[row["matrix"]]["family"],
                    matched_differences={
                        method: scores[REPRO] - scores[method]
                        if scores[REPRO] is not None and scores[method] is not None
                        else None
                        for method in BASELINES
                    },
                )
            raw["measurements"].extend(rows)
        raw["checkpoints_by_seed"].append(
            {
                "initialization_seed": seed,
                "shuffle_seed": pair["shuffle"],
                "checkpoints": checkpoints,
            }
        )
        measurement_seconds += perf_counter() - before_measurement
        progress(f"Seed {seed} / {pair['shuffle']} · measured both checkpoints")

    before_reporting = perf_counter()
    summary = summarize(raw)
    write_report(directory / "raw_measurements.json", raw)
    write_report(directory / "summary.json", summary)
    write_tables(directory, raw, summary)
    if not profile:
        from .multiseed_plots import write_plots

        write_plots(directory / "plots", summary)
    return {
        **provenance,
        "phase": phase,
        "setup_and_integrity_seconds": setup_seconds,
        "training_wall_seconds": training_seconds,
        "checkpoint_verification_and_measurement_seconds": measurement_seconds,
        "reporting_wall_seconds": perf_counter() - before_reporting,
        "study_wall_seconds": perf_counter() - started,
        "measured_seeds": len(pairs),
        "measured_triplets_per_checkpoint": len(triplets),
        "measured_steps": list(settings.checkpoint_steps),
        "matrix_measurements": len(raw["measurements"]),
        "checkpoint_bytes": sum(
            checkpoint["size_bytes"]
            for run in raw["checkpoints_by_seed"]
            for checkpoint in run["checkpoints"]
        ),
    }
