"""Frozen Task 015 provenance, sequential continuations, and endpoint diagnostics."""

import json
from hashlib import sha256
from time import perf_counter

import torch

from reprocore.analysis.multiseed import _verified_json
from reprocore.analysis.reproducibility import write_report
from reprocore.data.wikitext import sha256_file

from . import optimizer_study as study
from . import orientation_study as orientation
from . import orientation_study_report as matched
from .checkpoint import CPU, FORMAT, tensor_sha256
from .column_isotropic_profile import tensor_errors
from .fixed_subspace import ColumnIsotropicProjectedAdamW, measure_state
from .optimizer_study_report import _aligned, _endpoint, _memory_flat


def _archives(protocol, task013, task014):
    plan_pins = protocol["historical_task013"]
    prior = _verified_json(task013 / "protocol.json", plan_pins["protocol_sha256"])
    references = _verified_json(
        task013 / "run/raw_results.json", protocol["historical_task013_results_sha256"]
    )
    archives = {
        name: _verified_json(task014 / name, digest)
        for name, digest in protocol["historical_task014"].items()
    }
    p14 = archives["protocol.json"]
    for field in ("source", "checkpoints", "dataset", "model", "model_parameter_count"):
        if protocol[field] != prior[field] or protocol[field] != p14[field]:
            raise ValueError(f"historical {field} differs")
    for field, value in protocol["selection"].items():
        if field != "procedure" and (
            value != prior["selection"][field] or value != p14["selection"][field]
        ):
            raise ValueError(f"historical selection differs for {field}")
    for field, value in protocol["continuation"].items():
        if field != "procedure" and value != p14["continuation"][field]:
            raise ValueError(f"Task 014 continuation differs for {field}")
        if (
            field not in {"procedure", "schedules"}
            and value != prior["continuation"][field]
        ):
            raise ValueError(f"Task 013 continuation differs for {field}")
    pins = protocol["historical_task014"]
    if (
        protocol["continuation"]["schedules"]
        != {"1": prior["continuation"]["schedules"]["1"]}
        or protocol["orientations"] != p14["orientations"]
        or protocol["primary"]["endpoint"]
        != protocol["continuation"]["training"]["max_steps"]
        or any(
            prior["frozen_artifact_sha256"][name] != digest
            or p14["frozen_artifact_sha256"][name] != digest
            for name, digest in plan_pins["plan_sha256"].items()
        )
        or p14["frozen_artifact_sha256"]["rotations.json"] != pins["rotations.json"]
        or archives["prepare/manifest.json"]["protocol_sha256"] != pins["protocol.json"]
        or archives["run/raw_results.json"]["protocol_sha256"] != pins["protocol.json"]
        or archives["run/raw_results.json"]["prepared_sha256"]
        != pins["prepare/manifest.json"]
        or references["protocol_sha256"] != plan_pins["protocol_sha256"]
    ):
        raise ValueError("historical study identities differ from the frozen design")
    return prior, references, archives


def _historical_reference(
    protocol, prior, references, task013, checkpoint, frozen_model, schedule
):
    seed = checkpoint["initialization_seed"]
    endpoint = protocol["primary"]["endpoint"]
    identifier = study.run_id(seed, None, "1", study.REFERENCE)
    run = references["runs"][identifier]
    initial_hashes = frozen_model["model_tensor_sha256"]
    identity = run["identity"]
    schedule_hash = protocol["historical_task013"]["plan_sha256"]["schedule_1.json"]
    if (
        identity["checkpoint_sha256"] != checkpoint["checkpoint_sha256"]
        or identity["shuffle_seed"] != checkpoint["shuffle_seed"]
        or identity["schedule_sha256"] != schedule_hash
        or identity["method"] != study.REFERENCE
        or run["initial_model_tensor_sha256"] != initial_hashes
        or not run["fresh_optimizer_state_verified"]
        or _endpoint(run, endpoint) is None
    ):
        raise ValueError(f"historical full AdamW arm differs for {identifier}")
    study.verify_schedule(
        run,
        tuple(tuple(row["index"] for row in batch) for batch in schedule["batches"]),
        protocol["continuation"]["evaluation_steps"],
        protocol["dataset"]["validation_target_tokens"],
    )
    saved = _verified_snapshot(task013 / "run/runs", run, endpoint)
    names = saved["parameter_names"]
    ordinary = study._ordinary_groups(
        saved["optimizer"],
        names,
        study.adamw_options(study.TrainingConfig(**prior["continuation"]["training"])),
    )
    selected, common = {}, {}
    for index, name in enumerate(names):
        state = ordinary[index]
        (selected if name in protocol["selection"]["eligible_matrices"] else common)[
            name
        ] = state
        if state["step"].item() != endpoint:
            raise ValueError(
                f"historical full AdamW counter differs for {identifier}/{name}"
            )
    measured = measure_state(selected, common)
    if (
        measured != run["memory_final"]
        or measured["total_state_bytes"]
        != protocol["historical_state_bytes"]["restarted_adamw"]
    ):
        raise ValueError(f"historical full AdamW memory differs for {identifier}")
    return {
        "run_id": identifier,
        "training": prior["continuation"]["training"],
        "validation": run["validation"],
        "checkpoint_sha256": checkpoint["checkpoint_sha256"],
        "schedule_sha256": schedule_hash,
        "final_snapshot_sha256": run["final_checkpoint"]["sha256"],
        "model_parameter_bytes": run["model_parameter_bytes"],
        **_memory_flat(measured),
        "process_peak_rss_bytes": run["process_peak_rss_bytes"],
    }


def _verified_snapshot(directory, run, endpoint):
    identity = run["identity"]
    final = run["final_checkpoint"]
    path = directory / identity["run_id"] / final["file"]
    if sha256_file(path) != final["sha256"]:
        raise ValueError(f"snapshot SHA-256 differs for {path}")
    saved = torch.load(path, map_location=CPU, weights_only=True)
    if (
        sha256_file(path) != final["sha256"]
        or saved["format"] != FORMAT
        or saved["identity"] != identity
        or saved["completed_step"] != endpoint
        or {name: tensor_sha256(t) for name, t in saved["model"].items()}
        != run["final_model_tensor_sha256"]
    ):
        raise ValueError(f"snapshot provenance differs for {path}")
    return saved


def freeze(output, config, task013, task014, paths, revision, environment):
    protocol = json.loads(config.read_bytes())
    if protocol["schema_version"] != 1 or protocol["git_head"] != revision["git_head"]:
        raise ValueError("Task 015 configuration version or starting HEAD differs")
    prior, references, archives = _archives(protocol, task013, task014)
    p14 = archives["protocol.json"]
    artifacts = {}
    for name, digest in protocol["historical_task013"]["plan_sha256"].items():
        data = (task013 / name).read_bytes()
        if sha256(data).hexdigest() != digest:
            raise ValueError(f"SHA-256 mismatch for archival {name}")
        with (output / name).open("xb") as stream:
            stream.write(data)
        artifacts[name] = json.loads(data)
    checkpoints, corpus = study.verify_checkpoints(protocol, paths)
    write_report(output / "checkpoint_verification.json", checkpoints)
    if any(r["status"] != "valid" for r in checkpoints.values()):
        raise ValueError(
            "checkpoint or corpus verification failed; see checkpoint_verification.json"
        )
    historical_checkpoints = _verified_json(
        task014 / "checkpoint_verification.json",
        p14["frozen_artifact_sha256"]["checkpoint_verification.json"],
    )
    for seed, record in checkpoints.items():
        historical = historical_checkpoints[seed]
        if any(
            value != historical[key]
            for key, value in record.items()
            if key != "checkpoint_path"
        ):
            raise ValueError(
                f"historical warm-start provenance differs for seed {seed}"
            )
    orientation.verify_plans(protocol, artifacts, corpus)
    rotations = orientation.make_rotations(protocol)
    write_report(output / "rotations.json", rotations)
    if rotations != archives["rotations.json"]:
        raise ValueError("recreated rotations differ from the Task 014 archive")

    design = orientation.crossed_blocks(protocol)
    replay = protocol["runtime"]["replay_block"]
    if not any(
        all(block[key] == value for key, value in replay.items()) for block in design
    ):
        raise ValueError("prespecified replay block missing from the design")
    write_report(output / "design.json", {"blocks": design})
    write_report(output / "dataset_manifest.json", corpus.manifest)
    write_report(
        output / "full_adamw_reference.json",
        {
            str(c["initialization_seed"]): _historical_reference(
                protocol,
                prior,
                references,
                task013,
                c,
                checkpoints[str(c["initialization_seed"])],
                artifacts["schedule_1.json"],
            )
            for c in protocol["checkpoints"]
        },
    )
    names = (
        *artifacts,
        "checkpoint_verification.json",
        "rotations.json",
        "design.json",
        "dataset_manifest.json",
        "full_adamw_reference.json",
    )
    write_report(
        output / "protocol.json",
        {
            **protocol,
            "versioned_config_sha256": sha256_file(config),
            "source_revision": revision,
            "environment": environment,
            "frozen_artifact_sha256": {
                name: sha256_file(output / name) for name in names
            },
        },
    )
    return orientation._seal(output / "protocol.json")


def _verify_prepared(root, task014, protocol, digest, prepared, historical):
    if prepared["protocol_sha256"] != digest:
        raise ValueError("prepared basis manifest refers to a different protocol")
    audit = {}
    expected_calibrations = historical["calibrations"]
    if prepared["calibrations"].keys() != expected_calibrations.keys():
        raise ValueError("Task 014 seed/plan calibration grid differs")
    for key, record in prepared["calibrations"].items():
        old = expected_calibrations[key]
        if record["status"] != "valid" or old["status"] != "valid":
            raise ValueError(
                f"{key}: calibration failed: {record.get('failure') or old.get('failure')}"
            )
        if record["basis_sha256"] != old["basis_sha256"]:
            raise ValueError(f"{key}: canonical basis hash mismatch")
        identity = record["identity"]
        if any(
            v != old["identity"][name]
            for name, v in identity.items()
            if name != "protocol_sha256"
        ):
            raise ValueError(f"{key}: calibration identity mismatch")
        a, b = (
            _verified_json(
                directory / entry["provenance_file"], entry["provenance_sha256"]
            )
            for directory, entry in ((root, record), (task014, old))
        )
        a.pop("timings")
        b.pop("timings")
        if (
            a != b
            or a["rank"] != protocol["selection"]["rank"]
            or a["split"] != "train"
        ):
            raise ValueError(
                f"{key}: Task 014 selector or training-gradient provenance differs"
            )
        bundles = (record["prepared_bases"], old["prepared_bases"])
        for directory, bundle in zip((root, task014), bundles, strict=True):
            orientation._load_bases(directory / "prepare" / key, bundle)
        if bundles[0]["orientations"] != bundles[1]["orientations"]:
            raise ValueError(
                f"{key}: basis orientation, orthogonality or captured-energy diagnostics differ"
            )
        for methods in bundles[0]["orientations"].values():
            for detail in methods.values():
                if detail["status"] != "valid" or set(detail["basis_sha256"]) != set(
                    protocol["selection"]["eligible_matrices"]
                ):
                    raise ValueError(
                        f"{key}: invalid or incomplete rotation: {detail['failures']}"
                    )
        audit[key] = {
            "status": "valid",
            "archived_basis_bundle_sha256": bundles[1]["sha256"],
            "new_basis_bundle_sha256": bundles[0]["sha256"],
            "archived_selector_provenance_sha256": old["provenance_sha256"],
            "new_selector_provenance_sha256": record["provenance_sha256"],
            "canonical_and_rotated_tensor_hashes_exact": True,
            "train_gradient_hashes_and_selector_diagnostics_exact": True,
        }
    return audit


def _model_errors(canonical, rotated):
    if canonical["parameter_names"] != rotated["parameter_names"]:
        raise ValueError("snapshot parameter names differ")
    details = []
    base, other = [], []
    for name in canonical["parameter_names"]:
        a, b = canonical["model"][name], rotated["model"][name]
        max_abs, l2, relative = tensor_errors(a, b)
        details.append(
            {"parameter": name, "max_abs": max_abs, "l2": l2, "relative_l2": relative}
        )
        base.append(a.flatten())
        other.append(b.flatten())
    return tensor_errors(torch.cat(base), torch.cat(other)), details


def _endpoint_diagnostics(output, protocol, runs, shifts, blocks, old_runs):
    endpoint = protocol["primary"]["endpoint"]
    thresholds = protocol["numerical_tolerances"]["full_model"]
    canonical = {
        (b["initialization_seed"], b["plan"]): b["runs"]
        for b in blocks
        if b["orientation"] == orientation.CANONICAL
    }
    snapshots = {
        key: _verified_snapshot(output / "runs", run, endpoint)
        for key, run in runs.items()
        if run["status"] == "valid"
    }
    diagnostics = []
    for shift in shifts:
        identifier = shift["run_id"]
        if shift["orientation"] == orientation.CANONICAL:
            continue
        key = shift["initialization_seed"], shift["plan"]
        method = shift["method"]
        record = {
            "run_id": identifier,
            "initialization_seed": key[0],
            "plan": key[1],
            "orientation": shift["orientation"],
            "method": method,
        }
        if shift["shift"] is None:
            diagnostics.append(
                {**record, "status": "unavailable", "failure": shift["failure"]}
            )
            continue
        a, b = snapshots[canonical[key][method]], snapshots[identifier]
        (max_abs, l2, relative), details = _model_errors(a, b)
        errors = {
            "validation_loss_abs_shift": shift["absolute_shift"],
            "parameter_max_abs": max_abs,
            "parameter_relative_l2": relative,
        }
        failures = [k for k, value in errors.items() if not value <= thresholds[k]]
        diagnostics.append(
            {
                **record,
                **errors,
                "validation_loss_shift": shift["shift"],
                "parameter_l2": l2,
                "parameters": details,
                "failed_checks": failures,
                "status": "failed_tolerance" if failures else "passed",
            }
        )

    comparisons = []
    old_blocks, old_shifts = matched.compare(blocks, old_runs, endpoint)
    old_shift_by_id = {s["run_id"]: s for s in old_shifts}
    new_shift_by_id = {s["run_id"]: s for s in shifts}
    for block, old in zip(blocks, old_blocks, strict=True):
        row = {k: block[k] for k in ("initialization_seed", "plan", "orientation")}
        for method, identifier in block["runs"].items():
            a, b = runs[identifier], old_runs[identifier]
            if (
                b["status"] != "valid"
                or b["memory_final"]["total_state_bytes"]
                != protocol["historical_state_bytes"]["coordinatewise"]
            ):
                raise ValueError(
                    f"invalid historical coordinatewise reference for {identifier}"
                )
            if a["status"] == "valid" and (
                not _aligned(a, b)
                or any(
                    a["identity"][key] != b["identity"][key]
                    for key in (
                        "checkpoint_sha256",
                        "calibration_sha256",
                        "basis_sha256",
                        "rotation_sha256",
                    )
                )
            ):
                raise ValueError(
                    f"coordinatewise comparison does not have exact matching inputs for {identifier}"
                )
            for label, source in (
                ("column_isotropic", new_shift_by_id),
                ("coordinatewise", old_shift_by_id),
            ):
                measured = source[identifier]
                row[f"{label}_{method}_loss"] = measured["final_loss"]
                row[f"{label}_{method}_shift"] = measured["shift"]
                row[f"{label}_{method}_absolute_shift"] = measured["absolute_shift"]
        for label, source in (("column_isotropic", block), ("coordinatewise", old)):
            row[f"{label}_delta"] = source[matched.DELTA]
            row[f"{label}_delta_change"] = source[matched.EFFECT]
        change = block["absolute_change_in_delta"]
        row["matched_delta_abs_change"] = change
        row["delta_tolerance_passed"] = (
            None if change is None else change <= thresholds["matched_delta_abs_change"]
        )
        comparisons.append(row)
    return diagnostics, comparisons


def execute(output, protocol, digest, artifacts, paths, task013, task014, progress):
    from .column_isotropic_report import export

    root = output.parent
    profile, _ = orientation._read_sealed(root / "profile/profile.json")
    if profile["protocol_sha256"] != digest or not profile["passed"]:
        raise ValueError("the frozen synthetic profile did not pass")
    _, _, historical = _archives(protocol, task013, task014)
    prepared_digest = orientation.prepare(
        root / "prepare", protocol, digest, artifacts, paths, progress
    )
    prepared = _verified_json(root / "prepare/manifest.json", prepared_digest)
    audit = _verify_prepared(
        root, task014, protocol, digest, prepared, historical["prepare/manifest.json"]
    )
    write_report(output / "basis_verification.json", audit)
    blocks = artifacts["design.json"]["blocks"]
    runs = {}
    replay_block = protocol["runtime"]["replay_block"]
    max_rss = protocol["runtime"]["max_process_peak_rss_bytes"]
    interrupted = False
    for checkpoint in protocol["checkpoints"]:
        seed = checkpoint["initialization_seed"]
        initial, corpus, _ = orientation._verified_model(
            protocol, checkpoint, artifacts, paths
        )
        for plan in protocol["selection"]["plans"]:
            key = orientation.calibration_key(seed, plan)
            calibration = prepared["calibrations"][key]
            bundle = calibration["prepared_bases"]
            bases = orientation._load_bases(root / "prepare" / key, bundle)
            for block in (
                b
                for b in blocks
                if b["initialization_seed"] == seed and b["plan"] == plan
            ):
                q = block["orientation"]
                replay = all(
                    block[field] == value for field, value in replay_block.items()
                )
                for method, identifier in block["runs"].items():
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
                        "orientation": q,
                        "orientation_seed": block["orientation_seed"],
                        "rotation_sha256": {
                            n: r["sha256"]
                            for n, r in artifacts["rotations.json"][q].items()
                        },
                        "basis_sha256": bundle["orientations"][q][method][
                            "basis_sha256"
                        ],
                        "prepared_sha256": prepared_digest,
                        "optimizer": protocol["optimizer"]["name"],
                    }
                    directory = output / "runs" / identifier
                    if interrupted or study.peak_rss_bytes() > max_rss:
                        reason = {
                            "code": "interrupted" if interrupted else "resource_limit",
                            "detail": "study interrupted"
                            if interrupted
                            else "process peak RSS exceeded the frozen limit",
                        }
                        runs[identifier] = orientation._blocked(
                            identity, reason, perf_counter(), directory=directory
                        )
                        continue
                    progress(f"run {identifier}")
                    try:
                        runs[identifier] = study.run_arm(
                            directory,
                            initial,
                            corpus,
                            artifacts["schedule_1.json"],
                            protocol,
                            method,
                            bases[q][method],
                            identity,
                            profile=False,
                            replay=replay,
                            projected_optimizer=ColumnIsotropicProjectedAdamW,
                        )
                    except KeyboardInterrupt:
                        interrupted = True
                        runs[identifier] = json.loads(
                            (directory / "result.json").read_bytes()
                        )
    endpoint = protocol["primary"]["endpoint"]
    pairs, shifts = matched.compare(blocks, runs, endpoint)
    raw = {
        "protocol_sha256": digest,
        "prepared_sha256": prepared_digest,
        "calibrations": prepared["calibrations"],
        "runs": runs,
        "blocks": pairs,
        "orientation_shifts": shifts,
    }
    write_report(output / "raw_results.json", raw)
    diagnostics, comparisons = _endpoint_diagnostics(
        output,
        protocol,
        runs,
        shifts,
        pairs,
        historical["run/raw_results.json"]["runs"],
    )
    export(
        output,
        protocol,
        raw,
        diagnostics,
        comparisons,
        profile,
        artifacts["full_adamw_reference.json"],
    )
    return sum(r["status"] == "valid" for r in runs.values())
