"""Freeze verified inputs and measure Task 011 without opening the test shard."""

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
from .multiplan_sampling import (
    AB_PLANS,
    C_PLANS,
    PLAN_ROLES,
    SamplingExhausted,
    make_crossed_plans,
)
from .multiseed import _verified_json
from .multiseed import load_protocol as load_task008_protocol
from .multiseed_report import BASELINES, REPRO, _score
from .predictive import evaluate_bases, select_bases
from .predictive_pilot import PROJECTIONS, PredictiveSettings, _extract, _projections
from .reproducibility import analysis_runtime, write_report
from .sensitivity_sampling import VALIDATION

STUDY = "ReproCore Task 011"
POOLED = BASELINES[0]
METHODS = (REPRO, POOLED)
CONTROLS = BASELINES[1:3]
PROTOCOL_FILE = "analysis_protocol.json"
FROZEN_FILE = "frozen_inputs.json"
CORPUS_FILE = "dataset_manifest.json"
CHECKPOINT_FILE = "checkpoint_verification.json"
AUDIT_FILE = "sampling_audit.json"
SOURCE_FILE = "source_revision.json"


@dataclass(frozen=True)
class Inputs:
    protocol: dict
    settings: PredictiveSettings
    corpus_manifest: dict
    validation: ArticleDataset
    models: dict
    checkpoints: list[dict]
    matrices: dict


def load_protocol(path: Path) -> dict:
    protocol = json.loads(path.read_bytes())
    primary = protocol["primary"]
    sampling = protocol["sampling"]
    runtime = protocol["runtime"]
    if (
        protocol["schema_version"] != 1
        or protocol["study"] != STUDY
        or primary["split"] != VALIDATION
        or (primary["step"], primary["candidate_rank"], primary["rank"]) != (80, 8, 2)
        or primary["projection_count"] != 12
        or primary["projections"] != list(PROJECTIONS)
        or primary["methods"] != list(METHODS)
        or [
            tuple(pair[key] for key in ("initialization", "shuffle"))
            for pair in protocol["training_seeds"]
        ]
        != [(180, 181), (182, 183), (184, 185)]
        or sampling["ab_seeds"] != [200, 201, 202]
        or sampling["c_seeds"] != [210, 211, 212]
        or (
            sampling["ab_plan_count"],
            sampling["c_plan_count"],
            sampling["plan_combinations_per_seed"],
        )
        != (3, 3, 9)
        or (
            sampling["batch_size"],
            sampling["triplet_count"],
            sampling["distinct_articles_per_index"],
        )
        != (2, 12, 18)
        or protocol["invalid_cases"]["minimum_complete_triplets"] != 6
        or protocol["secondary"]["checkpoint_rank_pairs"] != [[80, 4], [40, 2], [40, 4]]
        or protocol["secondary"]["controls"] != list(CONTROLS)
        or (runtime["profile_initialization_seed"], runtime["profile_triplets"])
        != (180, 2)
    ):
        raise ValueError("protocol disagrees with the frozen Task 011 design")
    return protocol


def _load_inputs(protocol, corpus_dir, task008_dir, reference_dir) -> Inputs:
    provenance = protocol["provenance"]
    training_hashes = {
        key: provenance[f"task008_{key}"]
        for key in (
            "protocol_sha256",
            "sampling_plan_sha256",
            "dataset_manifest_sha256",
        )
    }
    path8 = task008_dir / PROTOCOL_FILE
    _verified_json(path8, training_hashes["protocol_sha256"])
    task008, experiment, settings = load_task008_protocol(path8)
    pairs = protocol["training_seeds"]
    primary = protocol["primary"]
    sampling = protocol["sampling"]
    if (
        task008["training_seeds"]
        != [{key: pair[key] for key in ("initialization", "shuffle")} for pair in pairs]
        or task008["historical"]["dataset_manifest_sha256"]
        != provenance["audited_full_manifest_sha256"]
        or any(
            task008["experiment"][key] != provenance[field]
            for key, field in (
                ("model", "architecture"),
                ("dataset", "dataset"),
                ("tokenizer", "tokenizer"),
            )
        )
        or settings.checkpoint_steps != (40, 80)
        or settings.ranks != (2, 4)
        or settings.candidate_rank != primary["candidate_rank"]
        or list(settings.projections) != primary["projections"]
        or settings.batch_size != sampling["batch_size"]
        or settings.triplet_count != sampling["triplet_count"]
    ):
        raise ValueError(
            "Task 008 training or analysis settings differ from Task 011 provenance"
        )

    # The full-corpus reference is a historical manifest. The verified loader
    # opens train and validation for provenance and never opens the test shard.
    reference = _verified_json(
        reference_dir / CORPUS_FILE, provenance["audited_full_manifest_sha256"]
    )
    training_manifest = _verified_json(
        task008_dir / CORPUS_FILE, training_hashes["dataset_manifest_sha256"]
    )
    corpus = load_wikitext_train_validation(
        corpus_dir, experiment.dataset, experiment.data.context_length, reference
    )
    manifest = corpus.manifest
    if (
        manifest != training_manifest
        or manifest["train_validation_fingerprint"]
        != provenance["train_validation_fingerprint"]
        or manifest["splits"][VALIDATION]["content_sha256"]
        != provenance["validation_content_sha256"]
        or manifest["shards"][VALIDATION]["sha256"]
        != provenance["validation_shard_sha256"]
        or set(corpus.datasets) != {"train", VALIDATION}
        or manifest["test_shard_opened"] is not False
    ):
        raise ValueError("local corpus differs from the frozen Task 011 corpus")
    models, checked, matrices = _verify_checkpoints(
        task008_dir,
        experiment,
        pairs,
        settings.checkpoint_steps,
        training_hashes,
        settings,
        mmap=True,
    )
    if len(matrices) != primary["projection_count"]:
        raise ValueError("checkpoint projection count differs from the Task 011 design")
    for expected, actual in zip(pairs, checked, strict=True):
        if (
            any(
                actual[key] != expected[key]
                for key in ("metrics_sha256", "training_metadata_sha256")
            )
            or [
                {
                    field: record[field]
                    for field in ("step", "sha256", "metrics_prefix_sha256")
                }
                for record in actual["checkpoints"]
            ]
            != expected["checkpoints"]
        ):
            raise ValueError(
                f"checkpoint or metrics provenance mismatch for seed {expected['initialization']}"
            )
    return Inputs(
        protocol,
        settings,
        manifest,
        corpus.datasets[VALIDATION],
        models,
        checked,
        matrices,
    )


def _input_records(inputs, source) -> dict:
    plans, audit = make_crossed_plans(
        inputs.validation,
        inputs.corpus_manifest["corpus_fingerprint"],
        inputs.protocol["sampling"],
    )
    return {
        **{f"plan-{label}.json": plan for label, plan in plans.items()},
        AUDIT_FILE: audit,
        CORPUS_FILE: inputs.corpus_manifest,
        CHECKPOINT_FILE: {
            "schema_version": 1,
            "load_mode": "Memory-mapped checkpoint input. Only model state is restored.",
            "architecture": inputs.protocol["provenance"]["architecture"],
            "tokenizer": inputs.protocol["provenance"]["tokenizer"],
            "matrices": inputs.matrices,
            "checkpoints_by_seed": inputs.checkpoints,
        },
        SOURCE_FILE: source,
    }


def prepare_study(protocol_path, corpus_dir, task008_dir, reference_dir, output):
    """Publish the exact protocol and six plans before any gradient extraction."""
    if output.exists():
        raise FileExistsError(f"Task 011 output directory already exists: {output}")
    started = perf_counter()
    protocol_bytes = protocol_path.read_bytes()
    protocol = load_protocol(protocol_path)
    source = _source_revision()
    if source["git_head"] != protocol["git_head"]:
        raise ValueError("repository HEAD differs from the Task 011 protocol")
    inputs = _load_inputs(protocol, corpus_dir, task008_dir, reference_dir)
    try:
        records = _input_records(inputs, source)
    except SamplingExhausted as exc:
        output.mkdir(parents=True)
        write_report(
            output / "sampling_failure.json",
            {"error": str(exc), "partial_plans": exc.plans},
        )
        raise
    if protocol_path.read_bytes() != protocol_bytes:
        raise ValueError("protocol changed during preparation")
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


def _load_frozen(output, corpus_dir, task008_dir, reference_dir):
    frozen = json.loads((output / FROZEN_FILE).read_bytes())
    hashes = frozen["sha256"]
    names = [
        *(f"plan-{label}.json" for label in PLAN_ROLES),
        AUDIT_FILE,
        CORPUS_FILE,
        CHECKPOINT_FILE,
        SOURCE_FILE,
    ]
    if frozen["schema_version"] != 1 or set(hashes) != {PROTOCOL_FILE, *names}:
        raise ValueError("invalid Task 011 frozen inputs")
    records = {name: _verified_json(output / name, hashes[name]) for name in names}
    _verified_json(output / PROTOCOL_FILE, hashes[PROTOCOL_FILE])
    protocol = load_protocol(output / PROTOCOL_FILE)
    source = _source_revision()
    if source != records[SOURCE_FILE] or source["git_head"] != protocol["git_head"]:
        raise ValueError("analysis source differs from the frozen Task 011 revision")
    inputs = _load_inputs(protocol, corpus_dir, task008_dir, reference_dir)
    for name, expected in _input_records(inputs, source).items():
        if records[name] != expected:
            raise ValueError(f"verified inputs disagree with frozen {name}")
    return (
        frozen,
        inputs,
        {label: records[f"plan-{label}.json"] for label in PLAN_ROLES},
    )


def paired_scores(row, baseline):
    """Preserve fit and input statuses, then check eligibility for this pair."""
    reasons = [
        f"gradient_{role}:{record['status']}"
        for role, record in row["gradients"].items()
        if record["status"] != "ok"
    ]
    captures = {}
    for method in (REPRO, baseline):
        record = row["methods"][method]
        status = record["selection_status"]
        captures[method] = _score(row, method)
        if status != "ok":
            reasons.append(f"{method}:{status}")
        elif record["selected_rank"] != row["rank"]:
            reasons.append(f"{method}:selected_rank_mismatch")
        elif captures[method] is None and row["gradients"]["c"]["status"] == "ok":
            reasons.append(f"{method}:invalid_c_score")
    advantage = None if reasons else captures[REPRO] - captures[baseline]
    return captures, advantage, reasons


def _extract_plan(model, validation, plan, index):
    triplet = plan["triplets"][index]
    indices = {
        role: [entry["index"] for entry in triplet[f"batch_{role}"]]
        for role in PLAN_ROLES[plan["plan"]]
    }
    extracted = {
        role: _extract(model, validation, batch) for role, batch in indices.items()
    }
    return {
        role: (indices[role], gradients, error)
        for role, (gradients, error) in extracted.items()
    }


def measure(model, validation, plans, triplet_count, settings, ranks, *, controls):
    """Fit every A/B basis before extracting any C for this seed/checkpoint."""
    if (
        settings.split != VALIDATION
        or any(
            not article.document_id.startswith("validation:")
            for article in validation.articles
        )
        or any(plan["split"] != VALIDATION for plan in plans.values())
    ):
        raise ValueError("Task 011 gradient evaluation requires validation only")
    weights = _projections(model, settings)
    methods = (*METHODS, *CONTROLS) if controls else METHODS
    prepared = {}
    for index in range(triplet_count):
        for ab in AB_PLANS:
            extracted = _extract_plan(model, validation, plans[ab], index)
            a, b = extracted["a"][1], extracted["b"][1]
            fits = {}
            for name in weights:
                selected, diagnostics = select_bases(
                    a.get(name),
                    b.get(name),
                    ranks,
                    settings.candidate_rank,
                    include_a_only=controls,
                )
                fits[name] = (
                    {
                        rank: {method: choices[method] for method in methods}
                        for rank, choices in selected.items()
                    },
                    diagnostics,
                )
            prepared[index, ab] = (extracted, fits)

    for index in range(triplet_count):
        for c in C_PLANS:
            target = _extract_plan(model, validation, plans[c], index)
            for ab in AB_PLANS:
                extracted, fits = prepared[index, ab]
                evidence = {**extracted, **target}
                for name, weight in weights.items():
                    selections, diagnostics = fits[name]
                    scores, gradients = evaluate_bases(
                        {
                            role: gradient.get(name)
                            for role, (_, gradient, _) in evidence.items()
                        },
                        selections,
                    )
                    for rank, results in scores.items():
                        row = {
                            "ab_plan": ab,
                            "c_plan": c,
                            "triplet": index + 1,
                            "matrix": name,
                            "gradient_shape": list(weight.shape),
                            "rank": rank,
                            "indices": {
                                role: batch for role, (batch, _, _) in evidence.items()
                            },
                            "extraction_errors": {
                                role: error for role, (_, _, error) in evidence.items()
                            },
                            "gradients": gradients,
                            "selection": diagnostics,
                            "methods": results,
                        }
                        _, advantage, reasons = paired_scores(row, POOLED)
                        yield {
                            **row,
                            "invalid_reasons": reasons,
                            "advantage": advantage,
                        }
        for ab in AB_PLANS:
            del prepared[index, ab]


def run_study(output, corpus_dir, task008_dir, reference_dir, *, phase, progress):
    from .multiplan_report import write_results

    started = perf_counter()
    frozen, inputs, plans = _load_frozen(output, corpus_dir, task008_dir, reference_dir)
    frozen_hash = sha256_file(output / FROZEN_FILE)
    protocol = inputs.protocol
    runtime = protocol["runtime"]
    primary = protocol["primary"]
    pairs = protocol["training_seeds"]
    triplet_count = protocol["sampling"]["triplet_count"]
    controls = phase == "secondary"
    steps = {primary["step"]: (primary["rank"],)}
    if phase != "profile":
        profile = json.loads((output / "profile/runtime.json").read_bytes())
        if (
            profile["frozen_inputs_sha256"] != frozen_hash
            or not profile["within_resource_limits"]
        ):
            raise ValueError(
                "Task 011 requires a successful profile of these frozen inputs"
            )
    if phase == "profile":
        pairs = [
            pair
            for pair in pairs
            if pair["initialization"] == runtime["profile_initialization_seed"]
        ]
        triplet_count = runtime["profile_triplets"]
    if controls:
        primary_runtime = json.loads((output / "primary/runtime.json").read_bytes())
        if primary_runtime["frozen_inputs_sha256"] != frozen_hash:
            raise ValueError(
                "secondary measurements require the matching completed primary run"
            )
        steps = {
            step: inputs.settings.ranks for step in inputs.settings.checkpoint_steps
        }

    directory = output / phase
    directory.mkdir(exist_ok=False)
    rows = []
    measurement_started = perf_counter()
    for pair in pairs:
        seed, shuffle = pair["initialization"], pair["shuffle"]
        for step, ranks in steps.items():
            progress(
                f"Measuring seed {seed}, step {step}, ranks {ranks}, {triplet_count} matched validation indices"
            )
            rows.extend(
                {
                    "initialization_seed": seed,
                    "shuffle_seed": shuffle,
                    "step": step,
                    **row,
                }
                for row in measure(
                    inputs.models[seed, step],
                    inputs.validation,
                    plans,
                    triplet_count,
                    inputs.settings,
                    ranks,
                    controls=controls,
                )
            )
    measurement_seconds = perf_counter() - measurement_started
    if phase != "profile":
        raw = {
            "schema_version": 1,
            "study": STUDY,
            "split": VALIDATION,
            "phase": phase,
            "primary": primary,
            "frozen_sha256": frozen["sha256"],
            "design": {
                "training_seeds": [
                    {key: pair[key] for key in ("initialization", "shuffle")}
                    for pair in pairs
                ],
                "triplet_ids": list(range(1, triplet_count + 1)),
                "ab_plans": list(AB_PLANS),
                "c_plans": list(C_PLANS),
                "checkpoint_rank_pairs": [
                    [step, rank] for step, ranks in steps.items() for rank in ranks
                ],
                "matrices": inputs.matrices,
            },
            "measurements": rows,
        }
        write_results(directory, raw, protocol)
    return {
        **analysis_runtime(),
        "phase": phase,
        "frozen_inputs_sha256": frozen_hash,
        "rows": len(rows),
        "gradient_extractions": len(pairs)
        * len(steps)
        * sum(map(len, PLAN_ROLES.values()))
        * triplet_count,
        "measurement_seconds": measurement_seconds,
        "elapsed_seconds": perf_counter() - started,
    }
