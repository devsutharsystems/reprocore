"""Task 025 input identity, deterministic sampling and write-once freeze."""

import json
import math
import os
import platform
import random
import subprocess
from collections import defaultdict
from dataclasses import asdict, dataclass
from hashlib import new, sha256
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from reprocore.analysis.gradients import projection_weights
from reprocore.analysis.reproducibility import _batch
from reprocore.data.wikitext import (
    WikitextSource,
    load_wikitext_train_validation,
    sha256_file,
)
from reprocore.models.transformer import Transformer, TransformerConfig

from ._macos_hardware import HardwareIdentityError, kernel_hardware
from .dynamic_allocation import (
    MatrixChoices,
    MatrixSpec,
    RankChoice,
    account_state,
    common_parameter_bytes,
    count_exact_allocations,
    partition_trainable_parameters,
)
from .dynamic_checkpoint import (
    _json_bytes,
    _publish_manifest,
    record_sha256,
    runtime_identity,
)
from .dynamic_runner import FrozenBatches, _batch_hashes
from .dynamic_study_policy import (
    POLICY_RATIONALE,
    POLICY_SOURCE,
    execution_binding,
    load_execution_fields,
)
from .dynamic_study_preflight import ARCHIVES, ESTIMATOR, SAMPLES, TIMING_BOUND

ROOT = Path(__file__).resolve().parents[2]
CONFIG = "configs/wikitext2_dynamic_allocation_study_v1.json"
CONFIG_SHA256 = "a4da010d465a2c57823d2d9fd6e1383628a170ff2dd14c495f53f85c735c64cc"
PROTOCOL = "docs/task022_dynamic_evaluation_protocol.md"
DESIGN = "docs/task022_dynamic_allocation_design.md"
SCRIPT = "scripts/run_dynamic_allocation_study.py"
FREEZE_SCHEMA = "reprocore.task025.freeze.v6"
V3_SCHEMA = "reprocore.task025.freeze.v3"
V4_SCHEMA = "reprocore.task025.freeze.v4"
V5_SCHEMA = "reprocore.task025.freeze.v5"
HISTORICAL_FREEZES = {
    "reprocore.task025.freeze.v1": "ff1426c7eed66a82f13b084b337f744b282da1e6a2fb0029c7f919bcdceec8b4",
    "reprocore.task025.freeze.v2": "c3171c58742b51013b2970ec3d1d410ac1f82b1c1be23be429aacebef8f55ace",
    V3_SCHEMA: "fecb7c23b275621c60554255a379c3dc58f845078c32886c71a534e5d6250d5c",
    V4_SCHEMA: "eaab2bd1cacef7bcf6ed3fae88b1cad21507019b1df2ae9566657e1c5f69f7c9",
    V5_SCHEMA: "cfc33bac27fb9dbe4e12de495e5fbf4a6b3996d501555f2eae7ea2a037d86c4b",
}
REFERENCE_SCHEMA = "reprocore.task025.freeze.v2"
REFERENCE_V2 = ROOT / "results/task025_dynamic_study/v2/inputs"
REFERENCE_V4 = ROOT / "results/task025_dynamic_study/v4/inputs"
REFERENCE_V5 = ROOT / "results/task025_dynamic_study/v5/inputs"
REFRESH_MODES = {"refit", "reproducibility", "pooled", "random"}
HARDWARE_FIELDS = ("cpu", "memory", "hardware_model")


def private_seed(key):
    return int.from_bytes(sha256(key.encode("utf-8")).digest()[:8], "big", signed=False)


def _verified_json(path, digest):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != digest:
        raise ValueError(f"SHA-256 mismatch: {path}")
    return json.loads(raw)


def load_config():
    config = _verified_json(ROOT / CONFIG, CONFIG_SHA256)
    for path, field in ((PROTOCOL, "protocol_sha256"), (DESIGN, "design_sha256")):
        if sha256_file(ROOT / path) != config[field]:
            raise ValueError(f"Task 022 protocol/design SHA-256 mismatch: {path}")
    return config


def configure_runtime(config):
    runtime = config["runtime"]
    torch.set_num_threads(runtime["threads"])
    if torch.get_num_interop_threads() != runtime["interop_threads"]:
        torch.set_num_interop_threads(runtime["interop_threads"])
    torch.use_deterministic_algorithms(True)
    torch.set_default_dtype(torch.float32)
    torch.set_float32_matmul_precision("highest")


def _hardware_identity(receipt):
    started = perf_counter()
    timings = receipt["native_seconds"] = {}
    try:
        if platform.system() != "Darwin":
            raise HardwareIdentityError(
                "INCOMPLETE", "Task 025 hardware verification requires macOS"
            )
        return kernel_hardware(timings)
    finally:
        receipt["query_seconds"] = perf_counter() - started


def environment(config, *, hardware_receipt=None):
    identity = runtime_identity()
    if any(
        identity[key] != value
        for key, value in config["runtime"].items()
        if key != "dtype"
    ):
        raise ValueError("configured CPU runtime differs")
    if identity["default_dtype"] != config["runtime"]["dtype"]:
        raise ValueError("configured CPU dtype differs")
    import pyarrow

    return {
        **identity,
        **_hardware_identity({} if hardware_receipt is None else hardware_receipt),
        "torch_build": torch.__config__.show(),
        "torch_parallel": torch.__config__.parallel_info(),
        "numpy_build": np.show_config(mode="dicts"),
        "pyarrow": pyarrow.__version__,
        "device": "cpu",
    }


def verify_frozen_runtime(config, expected, *, hardware_receipt=None):
    """Collect fresh live evidence, then match the entire sealed runtime."""
    receipt = {} if hardware_receipt is None else hardware_receipt
    receipt.clear()
    receipt.update(status="INCOMPLETE", method="in_process_sysctlbyname")
    try:
        actual = environment(config, hardware_receipt=receipt)
        started = perf_counter()
        try:
            mismatch = _json_bytes(actual) != _json_bytes(expected)
            if mismatch:
                fields = [
                    field
                    for field in sorted(actual.keys() | expected.keys())
                    if field not in actual
                    or field not in expected
                    or _json_bytes(actual[field]) != _json_bytes(expected[field])
                ]
                receipt["mismatched_fields"] = fields
                raise HardwareIdentityError(
                    "CONTRADICTORY", "freeze runtime mismatch: " + ", ".join(fields)
                )
        finally:
            receipt["comparison_seconds"] = perf_counter() - started
        receipt["identity"] = {field: actual[field] for field in HARDWARE_FIELDS}
    except (ValueError, OSError, RuntimeError, TypeError, KeyError, ImportError) as exc:
        receipt["status"] = (
            exc.status if isinstance(exc, HardwareIdentityError) else "FAILED"
        )
        if isinstance(exc, HardwareIdentityError):
            receipt["reason"] = str(exc)
        else:
            receipt["reason"] = type(exc).__name__
        raise
    receipt["status"] = "COMPLETE"
    return actual


def _git(*args):
    env = os.environ.copy()
    for name in (
        "GIT_DIR",
        "GIT_WORK_TREE",
        "GIT_INDEX_FILE",
        "GIT_COMMON_DIR",
        "GIT_OBJECT_DIRECTORY",
        "GIT_ALTERNATE_OBJECT_DIRECTORIES",
        "GIT_NAMESPACE",
    ):
        env.pop(name, None)
    try:
        return subprocess.check_output(
            [
                "git",
                "--no-optional-locks",
                "--no-replace-objects",
                "-C",
                str(ROOT),
                *args,
            ],
            env=env,
            stderr=subprocess.PIPE,
            timeout=10,
        )
    except subprocess.SubprocessError as exc:
        raise ValueError(f"could not verify Git checkout with git {args[0]}") from exc


def checkout_head():
    return _git("rev-parse", "--verify", "HEAD^{commit}").decode().strip()


def _require_clean_checkout():
    changed = _git(
        "status",
        "--porcelain=v1",
        "-z",
        "--untracked-files=all",
        "--ignore-submodules=none",
    )
    if changed:
        first = changed.split(b"\0", maxsplit=1)[0].decode(errors="backslashreplace")
        raise ValueError(
            f"scientific freeze requires a clean committed checkout (first Git status entry: {first!r})"
        )


def source_identity():
    """Bind each live study source file byte-for-byte to the clean HEAD tree."""
    if (
        Path(_git("rev-parse", "--show-toplevel").decode().strip()).resolve()
        != ROOT.resolve()
    ):
        raise ValueError("study source is outside the expected Git checkout")
    head = checkout_head()
    _require_clean_checkout()
    object_format = _git("rev-parse", "--show-object-format").decode().strip()
    tree = {}
    for raw in _git("ls-tree", "-r", "-z", head).split(b"\0"):
        if raw:
            metadata, name = raw.split(b"\t", maxsplit=1)
            mode, kind, blob = metadata.decode().split()
            if kind == "blob" and mode in {"100644", "100755"}:
                tree[name.decode(errors="surrogateescape")] = blob
    files = sorted((ROOT / "reprocore").rglob("*.py"))
    files.extend(
        ROOT / name
        for name in (
            CONFIG,
            POLICY_SOURCE,
            POLICY_RATIONALE,
            SCRIPT,
            PROTOCOL,
            DESIGN,
            "pyproject.toml",
            "configs/wikitext2_pilot.yaml",
        )
    )
    entries = {}
    for path in files:
        name = path.relative_to(ROOT).as_posix()
        if name not in tree or path.is_symlink():
            raise ValueError(
                f"study source is not a regular file in HEAD {head}: {name}"
            )
        data = path.read_bytes()
        blob = new(object_format, f"blob {len(data)}\0".encode())
        blob.update(data)
        if blob.hexdigest() != tree[name]:
            raise ValueError(f"working source bytes differ from HEAD {head}: {name}")
        entries[name] = sha256(data).hexdigest()
    committed_python = {
        name for name in tree if name.startswith("reprocore/") and name.endswith(".py")
    }
    if not committed_python <= entries.keys():
        raise ValueError("working checkout is missing committed ReproCore source files")
    _require_clean_checkout()
    if checkout_head() != head:
        raise ValueError("Git HEAD changed during source verification")
    return {
        "kind": "clean_committed_git_tree",
        "git_head": head,
        "files": entries,
        "sha256": record_sha256(entries),
    }


def load_corpus(config, corpus_dir, full_manifest, train_validation_manifest):
    """Open only the two pinned shards after verifying the historical metadata."""
    for path in (full_manifest, train_validation_manifest):
        if path.name != "dataset_manifest.json" or path.is_symlink():
            raise ValueError(
                f"expected a regular historical dataset_manifest.json: {path}"
            )
    full = _verified_json(full_manifest, config["historical_full_manifest_sha256"])
    expected = _verified_json(
        train_validation_manifest, config["historical_train_validation_manifest_sha256"]
    )
    for split in ("train", "validation"):
        path = corpus_dir / f"{split}-00000-of-00001.parquet"
        if path.is_symlink():
            raise ValueError(f"pinned shard must not be a symbolic link: {path}")
        if not path.is_file():
            raise FileNotFoundError(f"pinned {split} shard unavailable: {path}")
    corpus = load_wikitext_train_validation(
        corpus_dir,
        WikitextSource(**config["dataset"]),
        config["model"]["context_length"],
        full,
    )
    if corpus.manifest != expected or set(corpus.datasets) != {"train", "validation"}:
        raise ValueError(
            "verified partitions differ from the historical train/validation manifest"
        )
    return corpus


def _groups(values, size):
    return [values[start : start + size] for start in range(0, len(values), size)]


def calibration_plan(dataset, records, steps, root_seed, batch_size, max_attempts):
    """Use one local stream per event and reject a whole collided draw."""
    used_indices, used_hashes, events = set(), set(), []
    for step in steps:
        key = f"task022/v1|{root_seed}|calibration|{step}"
        rng = random.Random(private_seed(key))
        rejected = []
        for attempt in range(1, max_attempts + 1):
            articles = rng.sample(range(len(dataset.articles)), 3 * batch_size)
            indices = [
                rng.choice(dataset.document_indices(article)) for article in articles
            ]
            hashes = {records[index]["example_sha256"] for index in indices}
            repeated_indices = sorted(used_indices.intersection(indices))
            repeated_hashes = sorted(used_hashes.intersection(hashes))
            if (
                repeated_indices
                or repeated_hashes
                or len(set(indices)) != len(indices)
                or len(hashes) != len(indices)
            ):
                rejected.append(
                    {
                        "attempt": attempt,
                        "indices": indices,
                        "repeated_indices": repeated_indices,
                        "repeated_hashes": repeated_hashes,
                        "within_draw_duplicate": len(hashes) != len(indices),
                    }
                )
                continue
            used_indices.update(indices)
            used_hashes.update(hashes)
            events.append(
                {
                    "step": step,
                    "key": key,
                    "private_seed": private_seed(key),
                    "attempts": attempt,
                    "rejections": rejected,
                    "batches": dict(
                        zip("ABC", _groups(indices, batch_size), strict=True)
                    ),
                }
            )
            break
        else:
            raise ValueError(
                f"calibration step {step} exhausted {max_attempts} data-only attempts"
            )
    return events, used_indices


def sampling_plan(config, dataset):
    records = [dataset.example_record(index) for index in range(len(dataset))]
    if len(records) != config["train_windows"]:
        raise ValueError(
            f"expected {config['train_windows']} train windows, found {len(records)}"
        )
    size = config["batch_size"]
    events, excluded = calibration_plan(
        dataset,
        records,
        config["calibration_steps"],
        config["sampling_seed"],
        size,
        config["max_calibration_draws"],
    )
    eligible = sorted(set(range(len(records))) - excluded)
    key = f"task022/v1|{config['sampling_seed']}|training_schedule"
    count = config["training"]["max_steps"] * size
    training = random.Random(private_seed(key)).sample(eligible, 2 * count)
    warm, continuation = training[:count], training[count:]
    calibration = [
        index
        for event in events
        for batch in event["batches"].values()
        for index in batch
    ]
    if set(calibration) != excluded:
        raise ValueError("calibration windows differ from the training exclusion set")
    roles = {
        "calibration": sorted(calibration),
        "warm_start": warm,
        "continuation": continuation,
    }
    audit = validate_sampling_roles(roles, records)
    return {
        "calibration": events,
        "training_key": key,
        "training_private_seed": private_seed(key),
        "warm_start": _groups(warm, size),
        "continuation": _groups(continuation, size),
        "documents": [article.record() for article in dataset.articles],
        "windows": records,
        "audit": {
            "population": len(records),
            "eligible": len(eligible),
            "eligible_indices_sha256": record_sha256(eligible),
            **audit,
        },
    }


def validate_sampling_roles(roles, records):
    """Reject index reuse and prohibited content collisions after the one training draw."""
    by_text, by_article = defaultdict(list), defaultdict(set)
    seen_indices = {}
    for role, indices in roles.items():
        for index in indices:
            if index in seen_indices:
                raise ValueError(
                    f"exact-window index overlap at {index} between {seen_indices[index]} and {role}"
                )
            seen_indices[index] = role
            row = records[index]
            by_text[row["example_sha256"]].append({"role": role, "index": index})
            by_article[row["document_id"]].add(role)
    duplicates = {digest: rows for digest, rows in by_text.items() if len(rows) > 1}
    for digest, rows in duplicates.items():
        distinct_roles = {row["role"] for row in rows}
        if len(distinct_roles) > 1 or "calibration" in distinct_roles:
            raise ValueError(
                f"duplicate example content {digest} in sampled assignments: {rows}"
            )
    return {
        "role_counts": {k: len(v) for k, v in roles.items()},
        "exact_window_overlap_count": 0,
        "duplicate_text_groups": duplicates,
        "cross_role_articles": {
            k: sorted(v) for k, v in by_article.items() if len(v) > 1
        },
    }


def model_factory(config):
    return Transformer(TransformerConfig(**config["model"])).to(
        device="cpu", dtype=torch.float32
    )


def model_layout(config):
    # Inspect the layout with a throwaway initialization and preserve caller RNG.
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(config["pilot_seed"])
        model = model_factory(config)
    if (
        sum(p.numel() for p in model.parameters()) != config["parameter_count"]
        or model.lm_head.weight is not model.token_embedding.weight
    ):
        raise ValueError("frozen parameter count or weight tie differs")
    selected, common = partition_trainable_parameters(model, projection_weights(model))
    matrices = tuple(
        MatrixSpec(name, *p.shape, *config["rank_bounds"])
        for name, p in selected.items()
    )
    ranks = dict.fromkeys(selected, config["initial_rank"])
    common_elements = {name: p.numel() for name, p in common.items()}
    ledger = account_state(matrices, ranks, common_elements=common_elements)
    full = sum(common_parameter_bytes(p.numel()) for p in model.parameters())
    tail = ledger.common_reserved_bytes + sum(
        4 * m.rows * ranks[m.name] for m in matrices
    )
    for arm in config["arms"]:
        expected = {
            "tail_only": tail,
            "first_order": ledger.common_reserved_bytes,
            "adamw": full,
        }
        if arm["state_bytes"] != expected.get(arm["mode"], ledger.reserved_bytes):
            raise ValueError(f"wrong frozen optimizer-state reserve for {arm['id']}")
    choices = [
        MatrixChoices(
            m,
            ranks[m.name],
            tuple(RankChoice(r, 0) for r in range(m.min_rank, m.max_rank + 1)),
        )
        for m in matrices
    ]
    count = count_exact_allocations(
        choices,
        budget_bytes=config["projected_budget_bytes"],
        common_reserved_bytes=ledger.common_reserved_bytes,
    )
    if (
        len(matrices) != 12
        or ledger.reserved_bytes != config["projected_budget_bytes"]
        or not count
    ):
        raise ValueError("invalid selected partition or infeasible exact budget")
    return {
        "matrices": [asdict(matrix) for matrix in matrices],
        "initial_ranks": ranks,
        "initial_ledger": asdict(ledger),
        "common_elements": common_elements,
        "exact_feasible_rank_vectors": count,
    }


def random_streams(config, arm, seed, layout):
    if "draw_seed" not in arm:
        return []
    events = []
    for step in config["calibration_steps"][1:]:
        suffix = f"{arm['draw_seed']}|{seed}|{step}"
        rank = f"{config['stream_scheme']}|random_rank|{suffix}"
        basis = {
            name: f"{config['stream_scheme']}|random_basis|{suffix}|{name}"
            for name in layout["initial_ranks"]
        }
        events.append(
            {
                "step": step,
                "rank_key": rank,
                "rank_private_seed": private_seed(rank),
                "basis_keys": basis,
                "basis_private_seeds": {n: private_seed(k) for n, k in basis.items()},
            }
        )
    return events


def run_matrix(config, layout, hashes=None):
    rows = []
    for seed in config["initialization_seeds"]:
        for arm in config["arms"]:
            refresh = arm["mode"] in REFRESH_MODES
            rows.append(
                {
                    "id": config["run_id_scheme"].format(seed=seed, arm=arm["id"]),
                    "status": "PLANNED",
                    "seed": seed,
                    "arm": arm,
                    "warm_start_id": f"task025-v1-seed-{seed}-warm-step-80",
                    "warm_model_sha256": None,
                    "batch_sha256": hashes,
                    "evaluation_steps": config["evaluation_steps"],
                    "validation_tokens": config["validation_tokens"],
                    "calibration_steps": config["calibration_steps"]
                    if refresh
                    else [0]
                    if arm["shared_basis"]
                    else [],
                    "random_streams": random_streams(config, arm, seed, layout),
                }
            )
    if len(rows) != config["expected_runs"] or len({row["id"] for row in rows}) != len(
        rows
    ):
        raise ValueError("incomplete or duplicate cohort run matrix")
    return rows


@dataclass(frozen=True)
class StudyInputs:
    continuation: FrozenBatches
    warm_start: tuple
    validation_targets_sha256: str
    validation_tokens: int

    @property
    def hashes(self):
        return {
            **self.continuation.hashes,
            "warm_start_training": record_sha256(_batch_hashes(self.warm_start)),
            "validation_targets": self.validation_targets_sha256,
        }


def materialize(corpus, config, plan):
    train, val = (corpus.datasets[name] for name in ("train", "validation"))
    warm = tuple(_batch(train, indices) for indices in plan["warm_start"])
    continuation = tuple(_batch(train, indices) for indices in plan["continuation"])
    calibration = {
        row["step"]: tuple(_batch(train, row["batches"][key]) for key in "ABC")
        for row in plan["calibration"]
    }
    validation = tuple(
        _batch(val, indices)
        for indices in _groups(range(len(val)), config["batch_size"])
    )
    target_digest = sha256()
    for _, targets in validation:
        target_digest.update(targets.numpy().astype(">u2").tobytes())
    tokens = sum(targets.numel() for _, targets in validation)
    if tokens != config["validation_tokens"]:
        raise ValueError(
            f"expected {config['validation_tokens']} validation target tokens, found {tokens}"
        )
    return StudyInputs(
        FrozenBatches(continuation, calibration, validation),
        warm,
        target_digest.hexdigest(),
        tokens,
    )


def build_scientific_inputs(config, corpus):
    """Independently reconstruct the science fields without claiming a source commit."""
    layout = model_layout(config)
    plan = sampling_plan(config, corpus.datasets["train"])
    inputs = materialize(corpus, config, plan)
    hashes = inputs.hashes
    scientific = {
        "config": config,
        "config_sha256": CONFIG_SHA256,
        "protocol_sha256": config["protocol_sha256"],
        "corpus": corpus.manifest,
        "layout": layout,
        "sampling": plan,
        "batch_sha256": hashes,
        "validation_batches": math.ceil(
            len(corpus.datasets["validation"]) / config["batch_size"]
        ),
        "validation_order": "ascending window indices; big-endian unsigned 16-bit target IDs",
        "run_matrix": run_matrix(config, layout, hashes),
    }
    return scientific, inputs


def compare_v2(scientific, reference_v2):
    reference, digest = read_freeze(reference_v2, historical=True)
    if reference["schema"] != REFERENCE_SCHEMA:
        raise ValueError("scientific comparison requires the archived v2 input seal")
    fields = (
        "config",
        "config_sha256",
        "protocol_sha256",
        "corpus",
        "layout",
        "sampling",
        "batch_sha256",
        "validation_batches",
        "validation_order",
        "run_matrix",
    )
    hashes = {}
    for field in fields:
        if _json_bytes(scientific[field]) != _json_bytes(reference[field]):
            raise ValueError(
                f"scientific field differs from the archived v2 seal: {field}"
            )
        hashes[field] = record_sha256(scientific[field])
    return {"reference_freeze_sha256": digest, "matched_fields_sha256": hashes}


def _freeze_lineage(scientific, runtime, reference_v2):
    v2 = compare_v2(scientific, reference_v2)
    v4, digest = read_freeze(REFERENCE_V4, historical=True)
    v5, predecessor = read_freeze(REFERENCE_V5, historical=True)
    if v4["schema"] != V4_SCHEMA or v5["schema"] != V5_SCHEMA:
        raise ValueError("v6 freeze requires the archived v4 and v5 input seals")
    if _json_bytes(runtime) != _json_bytes(v5["runtime"]) or _json_bytes(
        runtime
    ) != _json_bytes(v4["runtime"]):
        raise ValueError("v6 runtime differs from the archived v4 or v5 seal")
    hashes = v2["matched_fields_sha256"]
    for field in hashes:
        if _json_bytes(scientific[field]) != _json_bytes(v4[field]):
            raise ValueError(
                f"scientific field differs from the archived v4 seal: {field}"
            )
        if _json_bytes(scientific[field]) != _json_bytes(v5[field]):
            raise ValueError(
                f"scientific field differs from the archived v5 seal: {field}"
            )
    return {
        "supersedes_freeze_sha256": predecessor,
        "v5_comparison": {
            "reference_freeze_sha256": predecessor,
            "matched_fields_sha256": hashes,
        },
        "v2_comparison": v2,
        "v4_comparison": {
            "reference_freeze_sha256": digest,
            "matched_fields_sha256": hashes,
        },
        "resource_preflight": {
            "estimator": ESTIMATOR,
            "samples": list(SAMPLES),
            "archives_sha256": ARCHIVES,
            "timing_bound": TIMING_BOUND,
        },
    }


def _freeze_bundle(scientific, source, runtime, reference_v2):
    return {
        "schema": FREEZE_SCHEMA,
        **_freeze_lineage(scientific, runtime, reference_v2),
        "source": source,
        "runtime": runtime,
        **scientific,
        **load_execution_fields(ROOT, scientific["config"]),
    }


def build_freeze(config, corpus, reference_v2=REFERENCE_V2):
    source = source_identity()
    scientific, inputs = build_scientific_inputs(config, corpus)
    return _freeze_bundle(scientific, source, environment(config), reference_v2), inputs


def seal_freeze(directory, bundle, reference_v2=REFERENCE_V2):
    if directory.exists():
        raise FileExistsError(f"frozen input directory already exists: {directory}")
    if (
        bundle.get("schema") != FREEZE_SCHEMA
        or bundle.get("source") != source_identity()
    ):
        raise ValueError("scientific freeze source fingerprint or Git HEAD mismatch")
    lineage = _freeze_lineage(bundle, bundle["runtime"], reference_v2)
    if any(bundle.get(key) != value for key, value in lineage.items()):
        raise ValueError(
            "scientific freeze is missing verified v6 lineage or estimator provenance"
        )
    execution_binding(bundle)
    directory.mkdir()
    digest = _publish_manifest(directory / "freeze.json", bundle)
    _publish_manifest(
        directory / "seal.json", {"schema": FREEZE_SCHEMA, "freeze_sha256": digest}
    )
    return digest


def read_freeze(directory, *, historical=False):
    seal = json.loads((directory / "seal.json").read_bytes())
    if set(seal) != {"schema", "freeze_sha256"}:
        raise ValueError("invalid input seal format")
    schema = seal["schema"]
    if schema != FREEZE_SCHEMA and (
        not historical or HISTORICAL_FREEZES.get(schema) != seal["freeze_sha256"]
    ):
        raise ValueError(
            "invalid input seal format for this operation; v1/v2/v3/v4/v5 are historical"
        )
    bundle = _verified_json(directory / "freeze.json", seal["freeze_sha256"])
    if bundle.get("schema") != schema or record_sha256(bundle) != seal["freeze_sha256"]:
        raise ValueError("invalid input freeze format or noncanonical bytes")
    if schema == FREEZE_SCHEMA:
        execution_binding(bundle)
    return bundle, seal["freeze_sha256"]


def validate_freeze(
    directory, config, corpus, reference_v2=REFERENCE_V2, *, hardware_receipt=None
):
    bundle, digest = read_freeze(directory)
    if bundle["protocol_sha256"] != config["protocol_sha256"]:
        raise ValueError("freeze protocol hash mismatch")
    source = source_identity()
    if bundle["source"] != source:
        raise ValueError("freeze source fingerprint or Git HEAD mismatch")
    runtime = verify_frozen_runtime(
        config, bundle["runtime"], hardware_receipt=hardware_receipt
    )
    scientific, inputs = build_scientific_inputs(config, corpus)
    expected = _freeze_bundle(scientific, source, runtime, reference_v2)
    if _json_bytes(bundle) != _json_bytes(expected):
        raise ValueError("freeze configuration, corpus, plans or run matrix differ")
    return bundle, digest, inputs
