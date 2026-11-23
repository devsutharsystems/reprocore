"""Run the frozen Task 010 matched validation comparison on existing checkpoints."""

import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter

from reprocore.data.wikitext import (
    ArticleDataset,
    load_wikitext_train_validation,
    sha256_file,
)

from .heldout_test import _source_revision, _verify_checkpoints
from .heldout_test import load_protocol as load_task009_protocol
from .multiseed import _verified_json
from .multiseed import load_protocol as load_task008_protocol
from .multiseed_report import BASELINES, REPRO
from .predictive import evaluate_bases, select_bases
from .predictive_pilot import PROJECTIONS, PredictiveSettings, _extract, _projections
from .reproducibility import analysis_runtime, write_report
from .sensitivity_sampling import (
    SELECTIONS,
    VALIDATION,
    load_selection_plan,
    make_validation_c_plan,
)

STUDY = "ReproCore Task 010"
METHODS = (REPRO, BASELINES[0])
PROTOCOL_FILE = "analysis_protocol.json"
PLAN_FILE = "validation_c_plan.json"
REFERENCES_FILE = "selection_plan_references.json"
CORPUS_FILE = "dataset_manifest.json"
CHECKPOINT_FILE = "checkpoint_verification.json"
SOURCE_FILE = "source_revision.json"
FROZEN_FILE = "frozen_inputs.json"


@dataclass(frozen=True)
class Inputs:
    protocol: dict
    settings: PredictiveSettings
    corpus_manifest: dict
    validation: ArticleDataset
    selection_plans: dict
    references: dict
    c_plan: dict
    models: dict
    checkpoints: list[dict]
    matrices: dict


def load_protocol(path: Path) -> dict:
    protocol = json.loads(path.read_bytes())
    if protocol["schema_version"] != 1 or protocol["study"] != STUDY:
        raise ValueError("unsupported Task 010 protocol")
    if (
        protocol["analysis"]
        != {
            "split": VALIDATION,
            "checkpoint_steps": [40, 80],
            "ranks": [2, 4],
            "candidate_rank": 8,
            "projections": list(PROJECTIONS),
            "batch_size": 2,
            "triplet_count": 12,
        }
        or protocol["training_seeds"]
        != [
            {"initialization": 180, "shuffle": 181},
            {"initialization": 182, "shuffle": 183},
            {"initialization": 184, "shuffle": 185},
        ]
        or protocol["secondary"]["checkpoint_rank_pairs"] != [[40, 2], [40, 4], [80, 4]]
        or protocol["primary"]["step"] != 80
        or protocol["primary"]["rank"] != 2
        or protocol["primary"]["methods"] != list(METHODS)
        or protocol["sampling"]["seed"] in {176, 177, 186, 187, 190, 191}
        or protocol["runtime"]["profile_initialization_seed"] != 180
        or protocol["runtime"]["profile_triplets"] != 2
    ):
        raise ValueError("protocol disagrees with the frozen Task 010 design")
    return protocol


def _load_inputs(protocol_path, corpus_dir, task008_dir, task009_dir) -> Inputs:
    protocol = load_protocol(protocol_path)
    history = protocol["historical"]
    path8 = task008_dir / "analysis_protocol.json"
    path9 = task009_dir / "evaluation_protocol.json"
    _verified_json(path8, history["S8"]["protocol_sha256"])
    _verified_json(path9, history["S9"]["protocol_sha256"])
    task008, experiment, s8 = load_task008_protocol(path8)
    task009, s9 = load_task009_protocol(path9)
    frozen_pairs = protocol["training_seeds"]
    checkpoint_pairs = [
        {key: pair[key] for key in ("initialization", "shuffle")}
        for pair in task009["training_seeds"]
    ]
    expected_analysis = {
        key: tuple(value) if isinstance(value, list) else value
        for key, value in protocol["analysis"].items()
    }
    if (
        task008["training_seeds"] != frozen_pairs
        or checkpoint_pairs != frozen_pairs
        or any(
            task008["experiment"][key] != value
            for key, value in task009["training_provenance"].items()
        )
        or any(task009["task008"][key] != value for key, value in history["S8"].items())
        or task009["task008"]["full_corpus_manifest_sha256"]
        != history["S9"]["dataset_manifest_sha256"]
        or task008["historical"]["dataset_manifest_sha256"]
        != history["S9"]["dataset_manifest_sha256"]
        or any(
            {key: getattr(settings, key) for key in expected_analysis}
            != expected_analysis
            for settings in (s8, s9)
        )
    ):
        raise ValueError(
            "historical protocols disagree with Task 010 provenance or design"
        )

    # The Task 009 manifest is cached metadata. Only the train and validation
    # Parquet files are opened, and only validation is passed to measurement.
    reference = _verified_json(
        task009_dir / CORPUS_FILE, history["S9"]["dataset_manifest_sha256"]
    )
    training_manifest = _verified_json(
        task008_dir / CORPUS_FILE, history["S8"]["dataset_manifest_sha256"]
    )
    corpus = load_wikitext_train_validation(
        corpus_dir, experiment.dataset, experiment.data.context_length, reference
    )
    if (
        corpus.manifest != training_manifest
        or set(corpus.datasets) != {"train", VALIDATION}
        or corpus.manifest["test_shard_opened"] is not False
    ):
        raise ValueError(
            "local corpus differs from the verified Task 008 train/validation corpus"
        )

    validation = corpus.datasets[VALIDATION]
    plan_kwargs = {
        "corpus_fingerprint": corpus.source.corpus_fingerprint,
        "batch_size": s8.batch_size,
        "triplet_count": s8.triplet_count,
    }
    selection_plans, references = {}, {}
    for label, directory, prior, settings in zip(
        SELECTIONS,
        (task008_dir, task009_dir),
        (task008, task009),
        (s8, s9),
        strict=True,
    ):
        path = directory / "sampling_plan.json"
        plan_hash = history[label]["sampling_plan_sha256"]
        selection_plans[label] = load_selection_plan(
            path,
            plan_hash,
            label,
            validation,
            **plan_kwargs,
            seed=settings.sampling_seed,
            overlap_bytes=prior["sampling"]["overlap_bytes"],
        )
        references[label] = {
            "path": str(path.resolve()),
            "sha256": plan_hash,
            "sampling_seed": settings.sampling_seed,
            "roles_used_for_selection": ["a", "b"],
            "split_used_for_selection": VALIDATION,
        }
    sampling = protocol["sampling"]
    c_plan = make_validation_c_plan(
        validation,
        selection_plans,
        **plan_kwargs,
        seed=sampling["seed"],
        overlap_bytes=sampling["overlap_bytes"],
        max_attempts=sampling["max_attempts_per_triplet"],
    )
    models, checkpoints, matrices = _verify_checkpoints(
        task008_dir,
        experiment,
        task009["training_seeds"],
        s8.checkpoint_steps,
        {key: value for key, value in history["S8"].items() if key != "summary_sha256"},
        s8,
        mmap=True,
    )
    return Inputs(
        protocol,
        s8,
        corpus.manifest,
        validation,
        selection_plans,
        references,
        c_plan,
        models,
        checkpoints,
        matrices,
    )


def _input_records(inputs: Inputs) -> dict:
    return {
        PLAN_FILE: inputs.c_plan,
        REFERENCES_FILE: inputs.references,
        CORPUS_FILE: inputs.corpus_manifest,
        CHECKPOINT_FILE: {
            "load_mode": "Read-only model analysis from memory-mapped checkpoint storage",
            "checkpoints_by_seed": inputs.checkpoints,
        },
        SOURCE_FILE: _source_revision(),
    }


def prepare_study(protocol_path, corpus_dir, task008_dir, task009_dir, output) -> None:
    """Publish the protocol and C records before any profile or outcome calculation."""
    if output.exists():
        raise FileExistsError(f"frozen output directory already exists: {output}")
    started = perf_counter()
    protocol_bytes = protocol_path.read_bytes()
    inputs = _load_inputs(protocol_path, corpus_dir, task008_dir, task009_dir)
    if protocol_path.read_bytes() != protocol_bytes:
        raise ValueError("protocol changed during preparation")
    records = _input_records(inputs)
    output.mkdir(parents=True)
    (output / PROTOCOL_FILE).write_bytes(protocol_bytes)
    for name, record in records.items():
        write_report(output / name, record)
    write_report(
        output / FROZEN_FILE,
        {
            "schema_version": 1,
            "frozen_at_utc": datetime.now(UTC).isoformat(),
            "sha256": {
                name: sha256_file(output / name) for name in (PROTOCOL_FILE, *records)
            },
            "preparation_seconds": perf_counter() - started,
        },
    )


def _load_frozen(output, corpus_dir, task008_dir, task009_dir):
    frozen = json.loads((output / FROZEN_FILE).read_bytes())
    hashes = frozen["sha256"]
    if frozen["schema_version"] != 1:
        raise ValueError("unsupported Task 010 frozen inputs")
    _verified_json(output / PROTOCOL_FILE, hashes[PROTOCOL_FILE])
    records = {
        name: _verified_json(output / name, hashes[name])
        for name in (
            PLAN_FILE,
            REFERENCES_FILE,
            CORPUS_FILE,
            CHECKPOINT_FILE,
            SOURCE_FILE,
        )
    }
    inputs = _load_inputs(output / PROTOCOL_FILE, corpus_dir, task008_dir, task009_dir)
    for name, expected in _input_records(inputs).items():
        if records[name] != expected:
            raise ValueError(f"verified inputs disagree with frozen {name}")
    return frozen, inputs, records[PLAN_FILE]


def measure(model, validation, plans, c_triplets, settings) -> list[dict]:
    """Extract the shared C gradient once, after fitting all bases for a triplet."""
    weights = _projections(model, settings)
    rows = []
    for c_triplet in c_triplets:
        triplet_id = c_triplet["triplet"]
        selection_inputs, prepared = {}, {}
        for label in SELECTIONS:
            triplet = plans[label]["triplets"][triplet_id - 1]
            indices = {
                role: [entry["index"] for entry in triplet[f"batch_{role}"]]
                for role in ("a", "b")
            }
            a, error_a = _extract(model, validation, indices["a"])
            b, error_b = _extract(model, validation, indices["b"])
            selection_inputs[label] = (a, b, indices, {"a": error_a, "b": error_b})
            prepared[label] = {}
            for name in weights:
                selections, diagnostics = select_bases(
                    a.get(name),
                    b.get(name),
                    settings.ranks,
                    settings.candidate_rank,
                    include_a_only=False,
                )
                prepared[label][name] = (
                    {
                        rank: {method: choices[method] for method in METHODS}
                        for rank, choices in selections.items()
                    },
                    diagnostics,
                )

        c_indices = [entry["index"] for entry in c_triplet["batch_c"]]
        c, error_c = _extract(model, validation, c_indices)
        for name, weight in weights.items():
            by_rank = {rank: {} for rank in settings.ranks}
            for label in SELECTIONS:
                a, b, indices, errors = selection_inputs[label]
                selections, diagnostics = prepared[label][name]
                scores, gradients = evaluate_bases(
                    {"a": a.get(name), "b": b.get(name), "c": c.get(name)}, selections
                )
                for rank, methods in scores.items():
                    by_rank[rank][label] = {
                        "indices": indices,
                        "extraction_errors": errors,
                        "gradients": {role: gradients[role] for role in ("a", "b")},
                        "selection": diagnostics,
                        "methods": methods,
                    }
            for rank, protocols in by_rank.items():
                rows.append(
                    {
                        "triplet": triplet_id,
                        "matrix": name,
                        "gradient_shape": list(weight.shape),
                        "rank": rank,
                        "c_indices": c_indices,
                        "c_extraction_error": error_c,
                        "gradient_c": gradients["c"],
                        "protocols": protocols,
                    }
                )
    return rows


def _historical_outcomes(protocol, fingerprint, task008_dir, task009_dir) -> dict:
    history = {}
    for label, directory, task, split in zip(
        SELECTIONS,
        (task008_dir, task009_dir),
        ("008", "009"),
        (VALIDATION, "test"),
        strict=True,
    ):
        path = directory / "experiment" / "summary.json"
        reference = protocol["historical"][label]
        summary = _verified_json(path, reference["summary_sha256"])
        primary = summary["primary"]
        if (
            summary["study"] != f"ReproCore Task {task}"
            or summary["phase"] != "experiment"
            or summary["dataset_split"] != split
            or summary["corpus_fingerprint"] != fingerprint
            or any(
                summary[key] != reference[key]
                for key in ("protocol_sha256", "sampling_plan_sha256")
            )
            or any(
                primary[key] != protocol["primary"][key]
                for key in ("step", "rank", "methods")
            )
            or [
                {
                    "initialization": row["initialization_seed"],
                    "shuffle": row["shuffle_seed"],
                }
                for row in summary["primary_by_seed"]
            ]
            != protocol["training_seeds"]
        ):
            raise ValueError(f"historical results do not match provenance: {path}")
        history[label] = {
            "study": summary["study"],
            "selection_protocol": label,
            "held_out_split": split,
            "label": f"Task {task} historical {split} C",
            "path": str(path.resolve()),
            "sha256": reference["summary_sha256"],
            "across_seeds": summary["primary_across_seeds"],
            "by_seed": [
                {
                    key: row[key]
                    for key in (
                        "initialization_seed",
                        "shuffle_seed",
                        "valid_triplets",
                        "invalid_triplets",
                        "difference",
                        REPRO,
                        "baseline_capture",
                    )
                }
                for row in summary["primary_by_seed"]
            ],
        }
    return history


def run_study(
    output, corpus_dir, task008_dir, task009_dir, *, profile, progress
) -> dict:
    from .sensitivity_report import write_results

    started = perf_counter()
    frozen, inputs, c_plan = _load_frozen(output, corpus_dir, task008_dir, task009_dir)
    runtime = inputs.protocol["runtime"]
    if not profile:
        profile_record = json.loads((output / "profile" / "runtime.json").read_bytes())
        if profile_record["frozen_inputs_sha256"] != sha256_file(output / FROZEN_FILE):
            raise ValueError("profile did not use these frozen Task 010 inputs")
    directory = output / ("profile" if profile else "experiment")
    directory.mkdir(exist_ok=False)
    seeds = inputs.protocol["training_seeds"]
    c_triplets = c_plan["triplets"]
    steps = inputs.settings.checkpoint_steps
    if profile:
        seeds = [
            pair
            for pair in seeds
            if pair["initialization"] == runtime["profile_initialization_seed"]
        ]
        c_triplets = c_triplets[: runtime["profile_triplets"]]
        steps = (inputs.protocol["primary"]["step"],)
    rows = []
    for pair in seeds:
        seed = pair["initialization"]
        for step in steps:
            progress(
                f"Measuring seed {seed}, step {step}, {len(c_triplets)} validation triplets"
            )
            rows.extend(
                {
                    "initialization_seed": seed,
                    "shuffle_seed": pair["shuffle"],
                    "step": step,
                    **row,
                }
                for row in measure(
                    inputs.models[seed, step],
                    inputs.validation,
                    inputs.selection_plans,
                    c_triplets,
                    inputs.settings,
                )
            )
    measurement_seconds = perf_counter() - started
    if not profile:
        raw = {
            "schema_version": 1,
            "study": STUDY,
            "split": VALIDATION,
            "frozen_sha256": frozen["sha256"],
            "primary": inputs.protocol["primary"],
            "design": {
                "training_seeds": seeds,
                "steps": list(steps),
                "ranks": list(inputs.settings.ranks),
                "candidate_rank": inputs.settings.candidate_rank,
                "triplet_ids": [triplet["triplet"] for triplet in c_triplets],
                "matrices": inputs.matrices,
            },
            "measurements": rows,
        }
        history = _historical_outcomes(
            inputs.protocol, c_plan["corpus_fingerprint"], task008_dir, task009_dir
        )
        write_results(directory, raw, history)
    return {
        **analysis_runtime(),
        "phase": "profile" if profile else "experiment",
        "frozen_inputs_sha256": sha256_file(output / FROZEN_FILE),
        "seeds": [pair["initialization"] for pair in seeds],
        "steps": list(steps),
        "triplets_per_seed_step": len(c_triplets),
        "rows": len(rows),
        "elapsed_seconds_through_measurement_including_verification": measurement_seconds,
        "elapsed_seconds": perf_counter() - started,
    }
