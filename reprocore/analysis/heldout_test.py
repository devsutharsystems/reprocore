"""Freeze inputs and evaluate existing models on the official WikiText-2 test split."""

import json
import subprocess
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter

from reprocore.data.wikitext import PreparedCorpus, load_wikitext, sha256_file

from .heldout_sampling import ROLE_SPLITS, make_heldout_plan
from .multiseed import (
    _seed_config,
    _validated_checkpoints,
    _verified_json,
)
from .multiseed import load_protocol as load_task008_protocol
from .multiseed_report import BASELINES, REPRO, _score
from .predictive_pilot import (
    PROJECTIONS,
    ROLES,
    PredictiveSettings,
    _measure,
    _projections,
)
from .reproducibility import analysis_runtime, write_report

ROOT = Path(__file__).resolve().parents[2]
PROTOCOL_FILE = "evaluation_protocol.json"
PLAN_FILE = "sampling_plan.json"
FROZEN_FILE = "frozen_inputs.json"
SOURCE_FILE = "source_revision.json"
CORPUS_FILE = "dataset_manifest.json"
CHECKPOINT_FILE = "checkpoint_verification.json"


@dataclass(frozen=True)
class EvaluationInputs:
    protocol: dict
    settings: PredictiveSettings
    corpus: PreparedCorpus
    plan: dict
    profile_triplets: list[dict]
    historical: dict
    models: dict
    checkpoints: list[dict]
    matrices: dict


def load_protocol(path: Path) -> tuple[dict, PredictiveSettings]:
    protocol = json.loads(path.read_bytes())
    if protocol["schema_version"] != 1 or protocol["study"] != "ReproCore Task 009":
        raise ValueError("unsupported Task 009 protocol")
    analysis = dict(protocol["analysis"])
    for key in ("checkpoint_steps", "ranks", "projections"):
        analysis[key] = tuple(analysis[key])
    settings = PredictiveSettings(split="validation", **analysis)
    primary = protocol["primary"]
    cases = [
        [step, rank]
        for step in settings.checkpoint_steps
        for rank in settings.ranks
        if (step, rank) != (primary["step"], primary["rank"])
    ]
    if (
        protocol["sampling"]["role_splits"] != ROLE_SPLITS
        or primary["step"] != settings.checkpoint_steps[-1]
        or primary["rank"] != settings.ranks[0]
        or len(settings.ranks) != 2
        or primary["methods"] != [REPRO, BASELINES[0]]
        or protocol["secondary"]["checkpoint_rank_pairs"] != cases
        or protocol["secondary"]["baselines"] != list(BASELINES[1:])
        or settings.projections != PROJECTIONS
        or not settings.include_a_only
        or settings.sampling_seed == settings.random_seed
    ):
        raise ValueError("Task 009 settings disagree with the frozen evaluation design")
    pairs = protocol["training_seeds"]
    if len(pairs) != 3 or any(
        len({pair[field] for pair in pairs}) != 3
        for field in ("initialization", "shuffle")
    ):
        raise ValueError(
            "Task 009 requires three distinct initialization and shuffle seeds"
        )
    return protocol, settings


def _source_revision() -> dict:
    sources = sorted(
        path
        for folder in ("reprocore", "scripts")
        for path in (ROOT / folder).rglob("*.py")
    )
    return {
        "git_head": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip(),
        "source_files_sha256": {
            path.relative_to(ROOT).as_posix(): sha256_file(path) for path in sources
        },
    }


def _verified_corpus(corpus_dir, source, length, full_reference, training_manifest):
    corpus = load_wikitext(corpus_dir, source, length)
    if corpus.manifest != full_reference:
        raise ValueError(
            "official split records differ from the historical full corpus"
        )
    for field in ("splits", "shards"):
        if set(training_manifest[field]) != {"train", "validation"} or any(
            corpus.manifest[field][split] != record
            for split, record in training_manifest[field].items()
        ):
            raise ValueError(
                f"official {field} disagree with the Task 008 training corpus"
            )
    identity_fields = set(corpus.manifest) - {"splits", "shards"}
    if any(
        corpus.manifest[field] != training_manifest[field] for field in identity_fields
    ):
        raise ValueError(
            "evaluation corpus identity differs from Task 008 training provenance"
        )
    return corpus


def _verify_checkpoints(
    task008_dir, experiment, pairs, steps, training_hashes, settings, *, mmap=False
):
    """Load every checkpoint before any gradient extraction and preserve its provenance."""
    directories = [
        task008_dir.resolve() / "experiment" / f"seed-{pair['initialization']}"
        for pair in pairs
    ]
    missing = [
        str(path)
        for directory in directories
        for path in (
            directory / "training_manifest.json",
            directory / "metadata.json",
            directory / "metrics.jsonl",
            *(directory / "checkpoints" / f"step-{step:08d}.pt" for step in steps),
        )
        if not path.is_file()
    ]
    if missing:
        raise FileNotFoundError("missing Task 008 inputs: " + ", ".join(missing))

    models, verification = {}, []
    matrices = {}
    for layer in range(experiment.model.n_layers):
        for projection in settings.projections:
            is_mlp = projection in ("up_proj", "down_proj")
            module = "mlp" if is_mlp else "attn"
            matrices[f"blocks.{layer}.{module}.{projection}.weight"] = {
                "layer": layer,
                "family": "mlp" if is_mlp else "attention",
                "projection": projection,
            }
    for pair, directory in zip(pairs, directories, strict=True):
        seed, shuffle = pair["initialization"], pair["shuffle"]
        manifest_hash = pair["training_manifest_sha256"]
        manifest = _verified_json(directory / "training_manifest.json", manifest_hash)
        if (
            manifest["schema_version"] != 1
            or manifest["initialization_seed"] != seed
            or manifest["shuffle_seed"] != shuffle
            or manifest["optimizer"] != "AdamW"
            or any(manifest[key] != value for key, value in training_hashes.items())
        ):
            raise ValueError(
                f"Task 008 training manifest provenance mismatch: {directory}"
            )
        seed_config = _seed_config(experiment, pair)
        records = []
        for model, record in _validated_checkpoints(
            directory, seed_config, manifest, mmap=mmap
        ):
            if _projections(model, settings).keys() != matrices.keys():
                raise ValueError(
                    f"checkpoint projections differ from the design: {directory}"
                )
            models[seed, record["step"]] = model
            records.append(record)
        verification.append(
            {
                "initialization_seed": seed,
                "shuffle_seed": shuffle,
                "training_manifest_sha256": manifest_hash,
                "training_metadata_sha256": manifest["training_metadata_sha256"],
                "metrics_sha256": manifest["metrics_sha256"],
                "checkpoints": records,
            }
        )
    if set(models) != {
        (pair["initialization"], step) for pair in pairs for step in steps
    }:
        raise ValueError("checkpoint steps differ from the frozen design")
    return models, verification, matrices


def _historical_summary(task008_dir, protocol, task008_settings, history_hashes):
    summary = _verified_json(
        task008_dir / "experiment" / "summary.json", history_hashes["summary_sha256"]
    )
    historical = summary["primary"]
    if (
        summary["dataset_split"] != "validation"
        or summary["corpus_fingerprint"]
        != protocol["training_provenance"]["dataset"]["corpus_fingerprint"]
        or summary["phase"] != "experiment"
        or summary["protocol_sha256"] != history_hashes["protocol_sha256"]
        or summary["sampling_plan_sha256"] != history_hashes["sampling_plan_sha256"]
        or historical["step"] != protocol["primary"]["step"]
        or historical["rank"] != protocol["primary"]["rank"]
        or historical["methods"] != protocol["primary"]["methods"]
        or task008_settings.candidate_rank != protocol["analysis"]["candidate_rank"]
        or [
            (row["initialization_seed"], row["shuffle_seed"])
            for row in summary["primary_by_seed"]
        ]
        != [
            (pair["initialization"], pair["shuffle"])
            for pair in protocol["training_seeds"]
        ]
    ):
        raise ValueError(
            "Task 008 historical results do not match the fixed comparison"
        )
    return {
        "study": summary["study"],
        "protocol": "Validation selection / validation held-out",
        "summary_sha256": history_hashes["summary_sha256"],
        "primary_across_seeds": summary["primary_across_seeds"],
        "primary_by_seed": [
            {
                "initialization_seed": row["initialization_seed"],
                "shuffle_seed": row["shuffle_seed"],
                "difference": row["difference"],
                "valid_triplets": row["valid_triplets"],
            }
            for row in summary["primary_by_seed"]
        ],
    }


def _load_inputs(
    protocol_path, corpus_dir, task008_dir, reference_dir
) -> EvaluationInputs:
    protocol, settings = load_protocol(protocol_path)
    history = protocol["task008"]
    task008_path = task008_dir / "analysis_protocol.json"
    _verified_json(task008_path, history["protocol_sha256"])
    task008, experiment, previous = load_task008_protocol(task008_path)
    if (
        any(
            task008["experiment"][key] != value
            for key, value in protocol["training_provenance"].items()
        )
        or set(protocol["training_provenance"]) != {"model", "dataset", "tokenizer"}
        or [
            {key: pair[key] for key in ("initialization", "shuffle")}
            for pair in protocol["training_seeds"]
        ]
        != task008["training_seeds"]
        or task008["historical"]["dataset_manifest_sha256"]
        != history["full_corpus_manifest_sha256"]
        or settings.checkpoint_steps != previous.checkpoint_steps
        or {settings.sampling_seed, settings.random_seed}
        & {176, 177, previous.sampling_seed, previous.random_seed}
    ):
        raise ValueError(
            "Task 009 training configuration or sampling seeds disagree with provenance"
        )
    training_hashes = {
        key: history[key]
        for key in (
            "protocol_sha256",
            "sampling_plan_sha256",
            "dataset_manifest_sha256",
        )
    }
    models, verified, matrices = _verify_checkpoints(
        task008_dir,
        experiment,
        protocol["training_seeds"],
        settings.checkpoint_steps,
        training_hashes,
        settings,
    )

    full_reference = _verified_json(
        reference_dir / CORPUS_FILE, history["full_corpus_manifest_sha256"]
    )
    training_manifest = _verified_json(
        task008_dir / CORPUS_FILE, history["dataset_manifest_sha256"]
    )
    corpus = _verified_corpus(
        corpus_dir,
        experiment.dataset,
        experiment.data.context_length,
        full_reference,
        training_manifest,
    )
    sampling = protocol["sampling"]
    plan = make_heldout_plan(
        corpus,
        batch_size=settings.batch_size,
        triplet_count=settings.triplet_count,
        seed=settings.sampling_seed,
        overlap_bytes=sampling["overlap_bytes"],
        max_attempts=sampling["max_attempts_per_triplet"],
    )
    profile_plan = _verified_json(
        task008_dir / PLAN_FILE, history["sampling_plan_sha256"]
    )
    profile_count = protocol["runtime"]["profile_triplets"]
    if (
        profile_plan["split"] != "validation"
        or profile_plan["corpus_fingerprint"] != corpus.source.corpus_fingerprint
        or profile_plan["batch_size"] != settings.batch_size
        or type(profile_count) is not int
        or not 1 <= profile_count <= len(profile_plan["triplets"])
    ):
        raise ValueError("Task 008 profile plan is incompatible with Task 009")
    profile_triplets = profile_plan["triplets"][:profile_count]
    for triplet in profile_triplets:
        for role in ROLES:
            for entry in triplet[f"batch_{role}"]:
                expected = corpus.datasets["validation"].example_record(entry["index"])
                if any(entry[key] != value for key, value in expected.items()):
                    raise ValueError(
                        "profile plan window differs from the validation corpus"
                    )

    return EvaluationInputs(
        protocol,
        settings,
        corpus,
        plan,
        profile_triplets,
        _historical_summary(task008_dir, protocol, previous, history),
        models,
        verified,
        matrices,
    )


def prepare_study(protocol_path, corpus_dir, task008_dir, reference_dir, output):
    """Save the exact inputs for the one-pass evaluation before measuring any gradients."""
    if output.exists():
        raise FileExistsError(f"frozen output directory already exists: {output}")
    started = perf_counter()
    protocol_bytes = protocol_path.read_bytes()
    inputs = _load_inputs(protocol_path, corpus_dir, task008_dir, reference_dir)
    if protocol_path.read_bytes() != protocol_bytes:
        raise ValueError("protocol changed during preparation")
    source = _source_revision()
    output.mkdir(parents=True, exist_ok=False)
    with (output / PROTOCOL_FILE).open("xb") as stream:
        stream.write(protocol_bytes)
    for name, document in (
        (PLAN_FILE, inputs.plan),
        (CORPUS_FILE, inputs.corpus.manifest),
        (SOURCE_FILE, source),
        (CHECKPOINT_FILE, {"checkpoints_by_seed": inputs.checkpoints}),
    ):
        write_report(output / name, document)
    write_report(
        output / FROZEN_FILE,
        {
            "schema_version": 1,
            "frozen_at_utc": datetime.now(UTC).isoformat(),
            "git_head": source["git_head"],
            "protocol_sha256": sha256_file(output / PROTOCOL_FILE),
            "sampling_plan_sha256": sha256_file(output / PLAN_FILE),
            "dataset_manifest_sha256": sha256_file(output / CORPUS_FILE),
            "source_revision_sha256": sha256_file(output / SOURCE_FILE),
            "checkpoint_verification_sha256": sha256_file(output / CHECKPOINT_FILE),
            "preparation_seconds": perf_counter() - started,
        },
    )


def _load_frozen_inputs(output, corpus_dir, task008_dir, reference_dir):
    frozen = json.loads((output / FROZEN_FILE).read_bytes())
    path = output / PROTOCOL_FILE
    _verified_json(path, frozen["protocol_sha256"])
    plan = _verified_json(output / PLAN_FILE, frozen["sampling_plan_sha256"])
    corpus = _verified_json(output / CORPUS_FILE, frozen["dataset_manifest_sha256"])
    checkpoints = _verified_json(
        output / CHECKPOINT_FILE, frozen["checkpoint_verification_sha256"]
    )
    source = _verified_json(output / SOURCE_FILE, frozen["source_revision_sha256"])
    if (
        frozen["schema_version"] != 1
        or source["git_head"] != frozen["git_head"]
        or source != _source_revision()
    ):
        raise ValueError(
            "source revision differs from the frozen evaluation implementation"
        )
    inputs = _load_inputs(path, corpus_dir, task008_dir, reference_dir)
    if (
        plan != inputs.plan
        or corpus != inputs.corpus.manifest
        or checkpoints != {"checkpoints_by_seed": inputs.checkpoints}
    ):
        raise ValueError(
            "verified plan, corpus or checkpoints differ from frozen inputs"
        )
    # Use the serialized plan after verifying that it is reproducible.
    return frozen, inputs, plan


def run_study(
    output: Path,
    corpus_dir: Path,
    task008_dir: Path,
    reference_dir: Path,
    *,
    profile: bool,
    progress: Callable[[str], None] = print,
) -> dict:
    """Run a validation-only profile or the single canonical official test evaluation."""
    started = perf_counter()
    phase = "profile" if profile else "experiment"
    directory = output / phase
    if directory.exists():
        raise FileExistsError(f"Task 009 {phase} has already started: {directory}")
    frozen, inputs, saved_plan = _load_frozen_inputs(
        output, corpus_dir, task008_dir, reference_dir
    )
    freeze_hash = sha256_file(output / FROZEN_FILE)
    settings = inputs.settings
    seeds = inputs.protocol["training_seeds"]
    validation = inputs.corpus.datasets["validation"]
    if profile:
        directory.mkdir(exist_ok=False)
        seed, step = seeds[0]["initialization"], settings.checkpoint_steps[0]
        measured_at = perf_counter()
        _measure(
            inputs.models[seed, step],
            validation,
            inputs.profile_triplets,
            settings,
            step,
        )
        return {
            "phase": phase,
            "frozen_inputs_sha256": freeze_hash,
            "role_splits": dict.fromkeys(ROLES, "validation"),
            "seed": seed,
            "step": step,
            "triplets": len(inputs.profile_triplets),
            "measurement_seconds": perf_counter() - measured_at,
            "wall_seconds": perf_counter() - started,
            "runtime": analysis_runtime(),
        }

    profile_record = json.loads((output / "profile" / "runtime.json").read_bytes())
    if (
        profile_record["phase"] != "profile"
        or profile_record["frozen_inputs_sha256"] != freeze_hash
        or profile_record["role_splits"] != dict.fromkeys(ROLES, "validation")
        or profile_record["seed"] != seeds[0]["initialization"]
        or profile_record["step"] != settings.checkpoint_steps[0]
        or profile_record["triplets"] != len(inputs.profile_triplets)
    ):
        raise ValueError(
            "completed validation-only profile does not match frozen inputs"
        )

    triplets = saved_plan["triplets"]
    directory.mkdir(exist_ok=False)
    write_report(
        directory / "run_started.json",
        {
            "started_at_utc": datetime.now(UTC).isoformat(),
            "frozen_inputs_sha256": freeze_hash,
            "profile_runtime_sha256": sha256_file(output / "profile" / "runtime.json"),
        },
    )
    setup_seconds = perf_counter() - started
    raw = {
        "schema_version": 1,
        "study": inputs.protocol["study"],
        "interpretation": inputs.protocol["interpretation"],
        "phase": phase,
        "dataset_split": "test",
        "role_splits": ROLE_SPLITS.copy(),
        "corpus_fingerprint": inputs.corpus.source.corpus_fingerprint,
        "protocol_sha256": frozen["protocol_sha256"],
        "sampling_plan_sha256": frozen["sampling_plan_sha256"],
        "frozen_inputs_sha256": freeze_hash,
        "git_head": frozen["git_head"],
        "design": {
            "primary": inputs.protocol["primary"],
            "checkpoint_steps": list(settings.checkpoint_steps),
            "ranks": list(settings.ranks),
            "candidate_rank": settings.candidate_rank,
            "training_seeds": [
                {"initialization": pair["initialization"], "shuffle": pair["shuffle"]}
                for pair in seeds
            ],
            "matrices": inputs.matrices,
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
    measured_at = perf_counter()
    for pair in seeds:
        seed, shuffle = pair["initialization"], pair["shuffle"]
        for step in settings.checkpoint_steps:
            progress(f"Task 009 · seed {seed} / {shuffle} · step {step}")
            rows = _measure(
                inputs.models[seed, step],
                validation,
                triplets,
                settings,
                step,
                evaluation_dataset=inputs.corpus.datasets["test"],
            )
            for row in rows:
                repro = _score(row, REPRO)
                row.update(
                    initialization_seed=seed,
                    shuffle_seed=shuffle,
                    test_paired_differences={
                        baseline: repro - control
                        if repro is not None
                        and (control := _score(row, baseline)) is not None
                        else None
                        for baseline in BASELINES
                    },
                )
            write_report(
                directory / f"raw_seed-{seed}_step-{step}.json", {"measurements": rows}
            )
            raw["measurements"].extend(rows)
    measurement_seconds = perf_counter() - measured_at
    from .heldout_report import write_results

    write_results(directory, raw, inputs.historical)
    return {
        "phase": phase,
        "frozen_inputs_sha256": freeze_hash,
        "role_splits": ROLE_SPLITS.copy(),
        "setup_seconds": setup_seconds,
        "measurement_and_partial_export_seconds": measurement_seconds,
        "reporting_seconds": perf_counter() - measured_at - measurement_seconds,
        "wall_seconds": perf_counter() - started,
        "runtime": analysis_runtime(),
    }
