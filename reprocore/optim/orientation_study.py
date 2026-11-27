"""Freeze and run Task 014 using Task 013's historical inputs and arm audits."""

import json
import math
from hashlib import sha256
from itertools import product
from pathlib import Path
from time import perf_counter, process_time

import torch

from reprocore.analysis.multiseed import _verified_json
from reprocore.analysis.reproducibility import write_report
from reprocore.data.wikitext import sha256_file

from . import optimizer_study as study
from .checkpoint import CPU, tensor_sha256
from .pilot import _without_timings

CANONICAL = "canonical"
PHASES = ("freeze", "prepare", "profile", "run")
NAMESPACE = "reprocore.task014.haar.v1"


def rotation_key(seed: int, parameter: str) -> int:
    encoded = json.dumps([NAMESPACE, seed, parameter], separators=(",", ":")).encode()
    return int.from_bytes(sha256(encoded).digest()[:8], "big") & ((1 << 63) - 1)


def haar_rotation(seed: int, parameter: str, rank: int) -> torch.Tensor:
    generator = torch.Generator(device=CPU).manual_seed(rotation_key(seed, parameter))
    gaussian = torch.randn(
        rank, rank, generator=generator, device=CPU, dtype=torch.float64
    )
    q, r = torch.linalg.qr(gaussian, mode="reduced")
    diagonal = r.diagonal()
    if not torch.isfinite(diagonal).all() or (diagonal == 0).any():
        raise study.InvalidRun("rotation_generation_failure", "degenerate QR diagonal")
    return q * diagonal.sign()


def make_rotations(protocol: dict) -> dict:
    rank = protocol["selection"]["rank"]
    records = {}
    for orientation, seed in protocol["orientations"]["seeds"].items():
        records[orientation] = {}
        for name in protocol["selection"]["eligible_matrices"]:
            record = {
                "orientation_seed": seed,
                "local_seed": None if seed is None else rotation_key(seed, name),
            }
            try:
                q = (
                    torch.eye(rank, dtype=torch.float64, device=CPU)
                    if seed is None
                    else haar_rotation(seed, name, rank)
                )
                error = (
                    (q.T @ q - torch.eye(rank, dtype=q.dtype, device=CPU))
                    .abs()
                    .max()
                    .item()
                )
                if (
                    not math.isfinite(error)
                    or error > protocol["orientations"]["absolute_tolerance"]
                ):
                    raise study.InvalidRun(
                        "orthogonality_failure", f"Q Gram error {error}"
                    )
                record.update(
                    status="valid",
                    matrix=q.tolist(),
                    sha256=tensor_sha256(q),
                    gram_max_abs=error,
                    determinant=torch.linalg.det(q).item(),
                )
            except study.RUN_ERRORS as exc:
                record.update(
                    status="invalid",
                    failure=study.failure(exc, "rotation_generation_failure"),
                )
            records[orientation][name] = record
    return records


def basis_diagnostics(basis, rotated, q, gradients, settings) -> dict:
    """Check the actual FP32 bases against the same train gradients in FP64."""
    if basis.shape != rotated.shape or basis.shape[1] != q.shape[0]:
        raise study.InvalidRun("orthogonality_failure", "basis rank or shape changed")
    u, v = basis.double(), rotated.double()
    eye = torch.eye(u.shape[1], dtype=u.dtype, device=CPU)
    record = {
        "rank": u.shape[1],
        "canonical_gram_max_abs": (u.T @ u - eye).abs().max().item(),
        "oriented_gram_max_abs": (v.T @ v - eye).abs().max().item(),
        "projector_max_abs": (u @ u.T - v @ v.T).abs().max().item(),
        "gradients": {},
    }
    for role, gradient in gradients.items():
        g = gradient.double()
        norm = torch.linalg.vector_norm(g).item()
        scale = norm or 1.0
        a, b = u.T @ g, v.T @ g
        p, z = u @ a, v @ b
        record["gradients"][role] = {
            "canonical_energy_fraction": (a / scale).square().sum().item(),
            "oriented_energy_fraction": (b / scale).square().sum().item(),
            "captured_energy_abs_diff": abs(
                (a / scale).square().sum().item() - (b / scale).square().sum().item()
            ),
            "coordinate_relative_error": torch.linalg.vector_norm(b - q.T @ a).item()
            / scale,
            "projection_relative_error": torch.linalg.vector_norm(z - p).item() / scale,
            "residual_relative_error": torch.linalg.vector_norm(
                (g - z) - (g - p)
            ).item()
            / scale,
        }
    checks = [
        (record[k], settings["absolute_tolerance"])
        for k in (
            "canonical_gram_max_abs",
            "oriented_gram_max_abs",
            "projector_max_abs",
        )
    ]
    checks.extend(
        (measurements[k], settings["relative_tolerance"])
        for measurements in record["gradients"].values()
        for k in (
            "captured_energy_abs_diff",
            "coordinate_relative_error",
            "projection_relative_error",
            "residual_relative_error",
        )
    )
    # Preserve failed diagnostics in JSON, including any nonfinite values as nulls.
    record["passed"] = all(
        math.isfinite(value) and value <= limit for value, limit in checks
    )
    for measurements in (record, *record["gradients"].values()):
        for name, value in measurements.items():
            if isinstance(value, float) and not math.isfinite(value):
                measurements[name] = None
    return record


def crossed_blocks(protocol: dict) -> list[dict]:
    blocks = []
    for block, orientation in product(
        study.crossed_blocks(protocol), protocol["orientations"]["seeds"]
    ):
        identifier = f"{block['block_id']}-{orientation}"
        blocks.append(
            {
                **block,
                "block_id": identifier,
                "orientation": orientation,
                "orientation_seed": protocol["orientations"]["seeds"][orientation],
                "runs": {
                    method: f"{identifier}-{method}" for method in study.PROJECTED
                },
            }
        )
    return blocks


def verify_plans(protocol, artifacts, corpus):
    """Verify the archived examples directly without drawing any replacement windows."""
    dataset = corpus.datasets["train"]
    selection, continuation = protocol["selection"], protocol["continuation"]
    indices, documents, contexts = set(), set(), set()

    def check_header(record, name, label, seed):
        if (
            record["schema_version"] != 1
            or record[name] != label
            or record["seed"] != seed
            or record["split"] != "train"
            or record["context_length"] != corpus.context_length
            or record["corpus_fingerprint"] != corpus.source.corpus_fingerprint
        ):
            raise ValueError(f"historical {name} {label} provenance differs")

    for plan, seed in selection["plans"].items():
        record = artifacts[f"calibration_{plan}.json"]
        check_header(record, "plan", plan, seed)
        if (
            record["status"] != "valid"
            or record["failures"]
            or len(record["pairs"]) != 1
        ):
            raise ValueError(f"historical calibration {plan} is invalid")
        for role in ("batch_a", "batch_b"):
            batch = record["pairs"][0][role]
            if len(batch) != selection["batch_size"]:
                raise ValueError(
                    f"historical calibration {plan} has the wrong batch size"
                )
            for entry in batch:
                index = entry["index"]
                expected = dataset.example_record(index)
                x, _ = dataset[index]
                context = sha256(bytes(x.tolist())).hexdigest()
                if (
                    entry != {**expected, "context_sha256": context}
                    or index in indices
                    or entry["document_id"] in documents
                    or context in contexts
                ):
                    raise ValueError(
                        f"historical calibration {plan} has a changed or repeated example"
                    )
                indices.add(index)
                documents.add(entry["document_id"])
                contexts.add(context)

    schedule = artifacts["schedule_1.json"]
    check_header(schedule, "schedule", "1", continuation["schedules"]["1"])
    if (
        schedule["excluded_window_indices"] != sorted(indices)
        or len(schedule["batches"]) != continuation["training"]["max_steps"]
    ):
        raise ValueError("historical continuation schedule exclusions or length differ")
    for batch in schedule["batches"]:
        if len(batch) != continuation["batch_size"]:
            raise ValueError(
                "historical continuation schedule has the wrong batch size"
            )
        for entry in batch:
            index = entry["index"]
            if index in indices or entry != dataset.example_record(index):
                raise ValueError(
                    "historical continuation schedule has a changed or repeated example"
                )
            indices.add(index)


def _seal(path: Path) -> str:
    digest = sha256_file(path)
    with path.with_suffix(".sha256").open("x", encoding="utf-8") as stream:
        stream.write(f"{digest}  {path.name}\n")
    return digest


def _read_sealed(path: Path) -> tuple[dict, str]:
    digest = path.with_suffix(".sha256").read_text(encoding="utf-8").split()[0]
    return _verified_json(path, digest), digest


def freeze(output, config, history, paths, revision, environment):
    protocol = json.loads(config.read_bytes())
    if protocol["schema_version"] != 1 or protocol["git_head"] != revision["git_head"]:
        raise ValueError("protocol schema or starting Git HEAD differs")
    design = crossed_blocks(protocol)
    study._profile_block(protocol, design)
    write_report(output / "design.json", {"blocks": design})
    pins = protocol["historical_task013"]
    prior = _verified_json(history / "protocol.json", pins["protocol_sha256"])
    for key in ("source", "checkpoints", "dataset", "model", "model_parameter_count"):
        if protocol[key] != prior[key]:
            raise ValueError(f"Task 013 historical setting differs for {key}")
    for key in (
        "rank",
        "candidate_rank",
        "batch_size",
        "eligible_matrices",
        "plans",
        "projection_count",
    ):
        if protocol["selection"][key] != prior["selection"][key]:
            raise ValueError(f"Task 013 selection setting differs for {key}")
    for key in (
        "training",
        "evaluation_steps",
        "tail_scale",
        "batch_size",
        "context_length",
    ):
        if protocol["continuation"][key] != prior["continuation"][key]:
            raise ValueError(f"Task 013 continuation setting differs for {key}")
    if protocol["continuation"]["schedules"] != {
        "1": prior["continuation"]["schedules"]["1"]
    } or protocol["expected_state_bytes"] != {
        m: prior["expected_state_bytes"][m] for m in study.PROJECTED
    }:
        raise ValueError("Task 013 schedule identity or projected state budget differs")
    for name, digest in pins["plan_sha256"].items():
        if prior["frozen_artifact_sha256"][name] != digest:
            raise ValueError(
                f"Task 013 protocol did not freeze {name} at the pinned hash"
            )
        archived = (history / name).read_bytes()
        if sha256(archived).hexdigest() != digest:
            raise ValueError(f"SHA-256 mismatch for archived {name}")
        with (output / name).open("xb") as stream:
            stream.write(archived)
    verification, corpus = study.verify_checkpoints(protocol, paths)
    write_report(output / "checkpoint_verification.json", verification)
    if any(record["status"] != "valid" for record in verification.values()):
        raise ValueError(
            "checkpoint or corpus prerequisite failed; see checkpoint_verification.json"
        )
    artifacts = {
        name: _verified_json(output / name, digest)
        for name, digest in pins["plan_sha256"].items()
    }
    verify_plans(protocol, artifacts, corpus)
    write_report(output / "dataset_manifest.json", corpus.manifest)
    write_report(output / "rotations.json", make_rotations(protocol))
    frozen_names = (
        "design.json",
        "checkpoint_verification.json",
        "dataset_manifest.json",
        "rotations.json",
        *artifacts,
    )
    write_report(
        output / "protocol.json",
        {
            **protocol,
            "versioned_config_sha256": sha256_file(config),
            "source_revision": revision,
            "environment": environment,
            "frozen_artifact_sha256": {
                name: sha256_file(output / name) for name in frozen_names
            },
        },
    )
    return _seal(output / "protocol.json")


def load_frozen(output, revision, environment):
    protocol, digest = _read_sealed(output / "protocol.json")
    if (
        protocol["source_revision"] != revision
        or protocol["environment"] != environment
    ):
        raise ValueError("source revision or execution environment differs from freeze")
    artifacts = {
        name: _verified_json(output / name, checksum)
        for name, checksum in protocol["frozen_artifact_sha256"].items()
    }
    if artifacts["design.json"]["blocks"] != crossed_blocks(protocol):
        raise ValueError("frozen design differs from the protocol")
    return protocol, digest, artifacts


def _verified_model(protocol, checkpoint, artifacts, paths):
    seed = str(checkpoint["initialization_seed"])
    initial, corpus, model = study.verified_model(protocol, checkpoint, *paths)
    if {"status": "valid", **json.loads(json.dumps(model))} != artifacts[
        "checkpoint_verification.json"
    ][seed] or corpus.manifest != artifacts["dataset_manifest.json"]:
        raise ValueError("historical checkpoint or corpus differs from freeze")
    return initial, corpus, model


def calibration_key(seed, plan):
    return f"seed-{seed}-plan-{plan}"


def _orient(directory, bases, gradients, rotations, settings, keys):
    measurements, tensors = {}, {}
    for orientation, entries in rotations.items():
        measurements[orientation], tensors[orientation] = {}, {}
        for method, canonical in bases.items():
            checked, diagnostics, failures = {}, {}, []
            for name, u in canonical.items():
                entry = entries[name]
                if entry["status"] != "valid":
                    failures.append({"parameter": name, **entry["failure"]})
                    continue
                try:
                    q = torch.tensor(entry["matrix"], dtype=torch.float64, device=CPU)
                    if tensor_sha256(q) != entry["sha256"]:
                        raise ValueError("Q tensor hash mismatch")
                    v = u if orientation == CANONICAL else (u.double() @ q).to(u.dtype)
                    check = basis_diagnostics(
                        u,
                        v,
                        q,
                        {role: values[name] for role, values in gradients.items()},
                        settings,
                    )
                    diagnostics[name] = check
                    if not check["passed"]:
                        raise study.InvalidRun(
                            "orthogonality_failure",
                            "basis, projector or gradient invariant failed",
                        )
                    if tensor_sha256(u) != keys[method][name]:
                        raise ValueError("canonical basis differs from selection hash")
                    checked[name] = v
                except study.RUN_ERRORS as exc:
                    failures.append(
                        {
                            "parameter": name,
                            **study.failure(exc, "rotation_application_failure"),
                        }
                    )
            record = {
                "status": "invalid" if failures else "valid",
                "failures": failures,
                "diagnostics": diagnostics,
                "basis_sha256": {name: tensor_sha256(v) for name, v in checked.items()},
            }
            measurements[orientation][method] = record
            if not failures:
                tensors[orientation][method] = checked
    path = directory / "bases.pt"
    with path.open("xb") as stream:
        torch.save(tensors, stream)
    return {
        "file": path.name,
        "sha256": sha256_file(path),
        "orientations": measurements,
    }


def prepare(output, protocol, digest, artifacts, paths, progress):
    calibrations = {}
    for checkpoint in protocol["checkpoints"]:
        seed = checkpoint["initialization_seed"]
        preflight = None
        try:
            initial, corpus, _ = _verified_model(protocol, checkpoint, artifacts, paths)
        except study.RUN_ERRORS as exc:
            preflight = study.failure(exc, "checkpoint_provenance")
        expected = artifacts["checkpoint_verification.json"][str(seed)]
        for plan in protocol["selection"]["plans"]:
            key = calibration_key(seed, plan)
            filename = f"calibration_{plan}.json"
            identity = {
                "initialization_seed": seed,
                "plan": plan,
                "protocol_sha256": digest,
                "initial_model_tensor_sha256": expected["model_tensor_sha256"],
                "calibration_sha256": protocol["frozen_artifact_sha256"][filename],
            }
            progress(f"prepare {key}")
            gradients = {}
            directory = output / key
            if preflight is not None:
                record = {
                    "identity": identity,
                    "status": "blocked",
                    "failure": preflight,
                }
                write_report(directory / "calibration.json", record)
                calibrations[key] = record
                continue
            bases, record = study._fit(
                directory,
                initial,
                corpus,
                artifacts[filename],
                protocol,
                identity,
                on_gradients=gradients.update,
            )
            if bases is not None:
                try:
                    record["prepared_bases"] = _orient(
                        directory,
                        bases,
                        gradients,
                        artifacts["rotations.json"],
                        protocol["orientations"],
                        record["basis_sha256"],
                    )
                except study.RUN_ERRORS as exc:
                    record.update(
                        status="invalid",
                        failure=study.failure(exc, "basis_preparation_failure"),
                    )
                    write_report(
                        directory / "preparation_failure.json", record["failure"]
                    )
            calibrations[key] = record
    write_report(
        output / "manifest.json",
        {"protocol_sha256": digest, "calibrations": calibrations},
    )
    return _seal(output / "manifest.json")


def _load_bases(directory, record):
    path = directory / record["file"]
    checksum = record["sha256"]
    if sha256_file(path) != checksum:
        raise ValueError(f"SHA-256 mismatch for {path}")
    tensors = torch.load(path, map_location=CPU, weights_only=True)
    if sha256_file(path) != checksum:
        raise ValueError(f"changed basis bundle {path}")
    expected = {
        orientation: {
            method: detail["basis_sha256"]
            for method, detail in methods.items()
            if detail["status"] == "valid"
        }
        for orientation, methods in record["orientations"].items()
    }
    measured = {
        orientation: {
            method: {name: tensor_sha256(v) for name, v in bases.items()}
            for method, bases in methods.items()
        }
        for orientation, methods in tensors.items()
    }
    if measured != expected:
        raise ValueError(f"frozen basis tensor hashes differ for {path}")
    return tensors


def _profile_estimate(protocol, design, runs, output, elapsed):
    runtime = protocol["runtime"]
    steps = protocol["continuation"]["training"]["max_steps"]
    evals = protocol["continuation"]["evaluation_steps"]
    if not all(
        r["status"] == "valid" and r["replay"]["verified"] for r in runs.values()
    ):
        return {
            "within_limits": False,
            "failure": "Prespecified profile arm or replay failed.",
        }
    max_step = max(
        row["step_excluding_diagnostics_and_validation_seconds"]
        for r in runs.values()
        for row in r["training"]
    )
    max_eval = max(row["seconds"] for r in runs.values() for row in r["validation"])
    resume = runtime["replay_interruption_step"]
    count = len(design) * len(study.PROJECTED)
    estimated_seconds = (
        elapsed
        + count
        * (
            steps * max_step
            + len(evals) * max_eval
            + max(r["wall_seconds"] for r in runs.values())
        )
        + len(study.PROJECTED)
        * ((steps - resume) * max_step + sum(s > resume for s in evals) * max_eval)
    )
    arm_dirs = [output / "runs" / identifier for identifier in runs]
    snapshot = max((directory / "final.pt").stat().st_size for directory in arm_dirs)
    fixed = max((directory / "result.json").stat().st_size for directory in arm_dirs)
    rows = sum(
        n
        * max(
            len(json.dumps(row, indent=8).encode()) + 128
            for run in runs.values()
            for row in run[key]
        )
        for n, key in ((steps, "training"), (len(evals), "validation"))
    )
    estimated_bytes = (
        8 * 1024**2
        + _artifact_bytes(output.parent)
        + (count + len(study.PROJECTED)) * snapshot
        + count * (2 * fixed + 3 * rows)
    )
    return {
        "estimated_study_seconds": estimated_seconds,
        "estimated_artifact_bytes": estimated_bytes,
        "within_limits": (
            study.peak_rss_bytes() <= runtime["max_profile_peak_rss_bytes"]
            and estimated_seconds <= runtime["max_estimated_study_seconds"]
            and estimated_bytes <= runtime["max_estimated_artifact_bytes"]
        ),
    }


def _artifact_bytes(path):
    return sum(file.stat().st_size for file in path.rglob("*") if file.is_file())


def _blocked(identity, reason, started, *, directory=None):
    result = {
        "identity": identity,
        "status": "blocked",
        "failure": reason,
        "training": [],
        "validation": [],
        "replay": None,
        "wall_seconds": perf_counter() - started,
        "process_peak_rss_bytes": study.peak_rss_bytes(),
    }
    if directory is not None:
        write_report(directory / "result.json", result)
    return result


def _check_profile_prefix(result, prior, steps):
    if _without_timings(result["training"][:steps]) == _without_timings(
        prior["training"]
    ) and _without_timings(result["validation"][:1]) == _without_timings(
        prior["validation"][:1]
    ):
        result["profile_prefix_verified"] = True
    else:
        result.update(
            status="invalid",
            failure={
                "code": "profile_prefix_mismatch",
                "detail": "profile and full-run numerical prefixes differ",
            },
        )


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
    command,
    progress,
):
    from .orientation_study_report import compare, export, write_markdown

    profile = phase == "profile"
    prepared, prepared_digest = _read_sealed(
        output.parent / "prepare" / "manifest.json"
    )
    if prepared["protocol_sha256"] != digest:
        raise ValueError("prepared bases refer to a different frozen protocol")
    prior = None
    if not profile:
        profile_dir = output.parent / "profile"
        runtime, _ = _read_sealed(profile_dir / "runtime.json")
        if (
            runtime["protocol_sha256"] != digest
            or runtime["prepared_sha256"] != prepared_digest
            or not runtime["profile"]["within_limits"]
        ):
            raise ValueError(
                "full study requires a successful profile of these inputs and bases"
            )
        prior = _verified_json(
            profile_dir / "raw_results.json", runtime["raw_results_sha256"]
        )
    full_design = artifacts["design.json"]["blocks"]
    target = study._profile_block(protocol, full_design)
    design = [target] if profile else full_design
    write_report(
        output / "planned_blocks.json", {"blocks": design, "protocol_sha256": digest}
    )
    runs = {}
    limit = protocol["runtime"]["max_profile_peak_rss_bytes"]
    calibrations = prepared["calibrations"]
    for checkpoint in protocol["checkpoints"]:
        seed = checkpoint["initialization_seed"]
        blocks = [b for b in design if b["initialization_seed"] == seed]
        if not blocks:
            continue
        preflight = None
        try:
            initial, corpus, model = _verified_model(
                protocol, checkpoint, artifacts, paths
            )
        except study.RUN_ERRORS as exc:
            preflight = study.failure(exc, "checkpoint_provenance")
        for plan in dict.fromkeys(b["plan"] for b in blocks):
            key = calibration_key(seed, plan)
            calibration = calibrations[key]
            preparation_failure = calibration.get("failure")
            bundle = calibration.get("prepared_bases")
            tensors = None
            if preflight is None and preparation_failure is None:
                try:
                    if (
                        bundle is None
                        or model["model_tensor_sha256"]
                        != calibration["identity"]["initial_model_tensor_sha256"]
                    ):
                        raise ValueError(
                            "prepared bases are missing or refer to different checkpoint tensors"
                        )
                    tensors = _load_bases(output.parent / "prepare" / key, bundle)
                except study.RUN_ERRORS as exc:
                    preparation_failure = study.failure(exc, "basis_integrity_failure")
            for block in (b for b in blocks if b["plan"] == plan):
                orientation = block["orientation"]
                rotation_ids = {
                    name: r.get("sha256")
                    for name, r in artifacts["rotations.json"][orientation].items()
                }
                for method, identifier in block["runs"].items():
                    arm_started = perf_counter()
                    identity = {
                        **calibration["identity"],
                        "run_id": identifier,
                        "method": method,
                        "shuffle_seed": checkpoint["shuffle_seed"],
                        "checkpoint_sha256": checkpoint["checkpoint_sha256"],
                        "schedule": "1",
                        "schedule_sha256": protocol["frozen_artifact_sha256"][
                            "schedule_1.json"
                        ],
                        "phase": phase,
                        "orientation": orientation,
                        "orientation_seed": block["orientation_seed"],
                        "rotation_sha256": rotation_ids,
                        "prepared_sha256": prepared_digest,
                    }
                    directory = output / "runs" / identifier
                    reason = preflight or preparation_failure
                    if reason is None and study.peak_rss_bytes() > limit:
                        reason = {
                            "code": "resource_limit",
                            "detail": "process peak RSS exceeded the frozen limit",
                        }
                    if reason is None:
                        detail = bundle["orientations"][orientation][method]
                        identity["basis_sha256"] = detail["basis_sha256"]
                        if detail["status"] != "valid":
                            reason = {
                                **detail["failures"][0],
                                "parameters": detail["failures"],
                            }
                    if reason is not None:
                        runs[identifier] = _blocked(
                            identity, reason, arm_started, directory=directory
                        )
                        progress(f"{phase} {identifier} blocked ({reason['code']})")
                        continue
                    progress(f"{phase} {identifier}")
                    result = study.run_arm(
                        directory,
                        initial,
                        corpus,
                        artifacts["schedule_1.json"],
                        protocol,
                        method,
                        tensors[orientation][method],
                        identity,
                        profile=profile,
                        replay=block["block_id"] == target["block_id"],
                    )
                    if (
                        prior is not None
                        and identifier in prior["runs"]
                        and result["status"] == "valid"
                    ):
                        _check_profile_prefix(
                            result,
                            prior["runs"][identifier],
                            protocol["runtime"]["profile_steps"],
                        )
                        write_report(
                            directory / "profile_prefix.json",
                            {
                                "verified": result.get(
                                    "profile_prefix_verified", False
                                ),
                                "failure": result.get("failure"),
                            },
                        )
                    runs[identifier] = result
                    if result["status"] != "valid":
                        progress(
                            f"{phase} {identifier} invalid ({result['failure']['code']})"
                        )
    endpoint = (
        protocol["runtime"]["profile_steps"]
        if profile
        else protocol["primary"]["endpoint"]
    )
    blocks, shifts = compare(design, runs, endpoint)
    raw = {
        "phase": phase,
        "protocol_sha256": digest,
        "prepared_sha256": prepared_digest,
        "runs": runs,
        "blocks": blocks,
        "orientation_shifts": shifts,
        "calibrations": calibrations,
    }
    write_report(output / "raw_results.json", raw)
    if not profile:
        summary = export(output, protocol, raw)
    elapsed = perf_counter() - started
    measurement = {
        "phase": phase,
        "command": command,
        "protocol_sha256": digest,
        "prepared_sha256": prepared_digest,
        "raw_results_sha256": sha256_file(output / "raw_results.json"),
        "wall_seconds": elapsed,
        "process_cpu_seconds": process_time() - cpu_started,
        "process_peak_rss_bytes": study.peak_rss_bytes(),
        "artifact_bytes_before_runtime_record": _artifact_bytes(output),
        "profile": _profile_estimate(protocol, full_design, runs, output, elapsed)
        if profile
        else None,
    }
    write_report(output / "runtime.json", measurement)
    _seal(output / "runtime.json")
    if not profile:
        write_markdown(output, protocol, raw, summary, measurement, runtime)
    elif not measurement["profile"]["within_limits"]:
        raise ValueError(
            "prespecified profile failed arm validity, replay or resource limits; see profile/runtime.json"
        )
    return measurement
