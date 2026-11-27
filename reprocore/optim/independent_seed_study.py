"""Execute the fixed, crossed Task 016 continuation grid."""

import json
import random
from time import perf_counter

import numpy as np
import torch

from reprocore.analysis.multiseed import _verified_json
from reprocore.analysis.reproducibility import write_report
from reprocore.data.wikitext import sha256_file
from reprocore.training.checkpoint import capture_rng
from reprocore.training.config import TrainingConfig

from . import optimizer_study as legacy
from .checkpoint import CPU, model_hashes, restore_snapshot, same_state, tensor_sha256
from .fixed_subspace import ColumnIsotropicProjectedAdamW
from .independent_seed_inputs import resource_check, seal_json
from .optimizer_study_report import block_results
from .orientation_study import _artifact_bytes, _blocked, _read_sealed

METHODS = legacy.pilot.METHODS


def prepare_calibrations(directory, protocol, lock_digest, artifacts, models, progress):
    """Fit each selector pair once and seal the canonical bases before updates."""
    prepared = {}
    for seed, model in models.items():
        for plan in protocol["selection"]["plans"]:
            key = f"seed-{seed}-plan-{plan}"
            plan_file = f"calibration_{plan}.json"
            destination = directory / key
            progress(f"Calibrate {key}")
            identity = {
                "initialization_seed": seed,
                "plan": plan,
                "initial_model_tensor_sha256": model_hashes(model),
                "calibration_sha256": protocol["artifact_sha256"][plan_file],
                "input_lock_sha256": lock_digest,
            }
            corpus, plan_artifact = artifacts["corpus"], artifacts[plan_file]
            bases, record = legacy._fit(
                destination, model, corpus, plan_artifact, protocol, identity
            )
            if bases is not None:
                provenance = _verified_json(
                    destination / "basis_provenance.json", record["provenance_sha256"]
                )
                record["gradient_sha256"] = {
                    name: row["gradient_sha256"]
                    for name, row in provenance["measurements"].items()
                }
                path = destination / "bases.pt"
                with path.open("xb") as stream:
                    torch.save(bases, stream)
                record["basis_bundle_sha256"] = sha256_file(path)
            prepared[key] = record
    return seal_json(
        directory / "manifest.json",
        {"input_lock_sha256": lock_digest, "calibrations": prepared},
    )


def fetch_bases(path, calibration, selection):
    if calibration["status"] != "valid":
        return None
    digest = calibration["basis_bundle_sha256"]
    if sha256_file(path) != digest:
        raise ValueError("canonical basis archive hash mismatch")
    provenance = _verified_json(
        path.with_name("basis_provenance.json"), calibration["provenance_sha256"]
    )
    if calibration["gradient_sha256"] != {
        name: row["gradient_sha256"] for name, row in provenance["measurements"].items()
    }:
        raise ValueError(
            "calibration gradient provenance differs from the sealed basis manifest"
        )
    bundle = torch.load(path, map_location=CPU, weights_only=True)
    matrices = selection["eligible_matrices"]
    if sha256_file(path) != digest or tuple(bundle) != legacy.PROJECTED:
        raise ValueError("canonical basis archive changed or has unexpected methods")
    for method, bases in bundle.items():
        expected_hashes = calibration["basis_sha256"][method]
        if bases.keys() != matrices.keys() or expected_hashes.keys() != matrices.keys():
            raise ValueError("canonical bases have unexpected parameter identities")
        for name, basis in bases.items():
            if (
                basis.shape != (matrices[name][0], selection["rank"])
                or basis.dtype != torch.float32
                or not torch.isfinite(basis).all()
                or tensor_sha256(basis) != expected_hashes[name]
            ):
                raise ValueError(
                    f"canonical basis differs from frozen {method} / {name}"
                )
    return bundle


def verify_replay_restore(directory, initial, bases, protocol, result):
    """Audit the restored snapshot fields in addition to Task 013's exact replay."""
    settings = TrainingConfig(**protocol["continuation"]["training"])
    arm = legacy.pilot.new_arm(
        initial,
        bases,
        settings,
        protocol["continuation"]["tail_scale"],
        projected_optimizer=ColumnIsotropicProjectedAdamW,
    )
    path = directory / "interruption.pt"
    recorded = result["interruption_checkpoint"]
    digest = recorded["sha256"]
    if sha256_file(path) != digest:
        raise ValueError("interruption payload differs from recorded SHA-256")
    expected = torch.load(path, map_location=CPU, weights_only=True)
    random.random()
    np.random.random()
    torch.rand(1, device=CPU)
    step = restore_snapshot(
        path, arm, result["identity"], digest, max_steps=settings.max_steps
    )
    checks = {
        "model_weights": same_state(expected["model"], arm.model.state_dict()),
        "optimizer_state_including_moments_bases_and_counters": same_state(
            expected["optimizer"], arm.optimizer.state_dict()
        ),
        "rng": same_state(expected["rng"], capture_rng(CPU)),
        "step": step == result["replay"]["resumed_after_step"],
    }
    if not all(checks.values()):
        raise legacy.InvalidRun(
            "replay_failure", f"snapshot restoration differs: {checks}"
        )
    return checks


def matched_results(design, runs, endpoint):
    blocks = block_results(design, runs, endpoint)
    for block in blocks:
        projected = [runs[block["runs"][method]] for method in legacy.PROJECTED]
        if block["status"] != "valid":
            continue
        left, right = projected
        fields = (
            "checkpoint_sha256",
            "plan",
            "calibration_gradient_sha256",
            "validation_examples_sha256",
            "optimizer_settings",
            "selected_matrices",
            "rank",
        )
        shared = {
            field: bool(left["identity"].get(field))
            and left["identity"][field] == right["identity"].get(field)
            for field in fields
        }
        shared["fresh_optimizer_state"] = all(
            arm.get("fresh_optimizer_state_verified") for arm in projected
        )
        shared["reference_validation_examples"] = (
            runs[block["runs"][legacy.REFERENCE]]["status"] != "valid"
            or left["identity"]["validation_examples_sha256"]
            == runs[block["runs"][legacy.REFERENCE]]["identity"][
                "validation_examples_sha256"
            ]
        )
        block["fairness"] = shared
        if not all(shared.values()):
            block.update(status="invalid", delta_repro_minus_pooled=None, winner=None)
            block["pair_failures"].append(
                {
                    "code": "pairing_mismatch",
                    "detail": f"paired fairness checks failed: {shared}",
                }
            )
    return blocks


def run_grid(
    directory,
    protocol,
    digest,
    lock,
    lock_digest,
    artifacts,
    models,
    *,
    profile,
    progress,
):
    root = directory.parent
    prefix = "profile" if profile else "run"
    prep_dir = root / "profile" / "calibrations"
    if profile:
        prepare_calibrations(
            prep_dir, protocol, lock_digest, artifacts, models, progress
        )
    prepared, prepared_digest = _read_sealed(prep_dir / "manifest.json")
    if prepared["input_lock_sha256"] != lock_digest:
        raise ValueError("calibration inputs differ from the checkpoint lock")
    calibrations = prepared["calibrations"]
    design = artifacts["design.json"]["blocks"]
    replay_block = protocol["runtime"]["replay_block"]
    preferred = next(
        b for b in design if all(b[k] == v for k, v in replay_block.items())
    )
    prior = None
    if profile:
        candidates = [preferred, *(b for b in design if b != preferred)]
        target = next(
            (
                b
                for b in candidates
                if calibrations[f"seed-{b['initialization_seed']}-plan-{b['plan']}"][
                    "status"
                ]
                == "valid"
            ),
            None,
        )
        if target is None:
            raise ValueError(
                "all frozen calibrations failed, so a matched profile is unavailable"
            )
        design = [target]
    else:
        profile_result, _ = _read_sealed(root / "profile" / "feasibility.json")
        if (
            not profile_result["passed"]
            or profile_result["input_lock_sha256"] != lock_digest
            or profile_result["prepared_sha256"] != prepared_digest
        ):
            raise ValueError(
                "full study requires a successful profile on the frozen inputs"
            )
        prior = _verified_json(
            root / "profile/raw_results.json", profile_result["raw_results_sha256"]
        )
    settings = protocol["continuation"]
    selection = protocol["selection"]
    val_fingerprint = artifacts["dataset_manifest.json"]["splits"]["validation"][
        "content_sha256"
    ]
    write_report(
        directory / "planned_blocks.json", {"blocks": design, "protocol_sha256": digest}
    )
    runs, bundles = {}, {}
    stopped = None
    for block in design:
        seed, plan, schedule = (
            block[key] for key in ("initialization_seed", "plan", "schedule")
        )
        cal_key = f"seed-{seed}-plan-{plan}"
        calibration = calibrations[cal_key]
        if cal_key not in bundles:
            try:
                bundles[cal_key] = fetch_bases(
                    prep_dir / cal_key / "bases.pt", calibration, selection
                )
            except legacy.RUN_ERRORS as exc:
                bundle_failure = legacy.failure(exc, "basis_provenance")
                calibrations[cal_key] = calibration = {
                    **calibration,
                    "status": "invalid",
                    "failure": bundle_failure,
                }
                bundles[cal_key] = None
        bases = bundles[cal_key]
        schedule_file = f"schedule_{schedule}.json"
        for method, identifier in block["runs"].items():
            if identifier in runs:
                continue
            projected = method in legacy.PROJECTED
            warm = lock["checkpoint_records"][str(seed)]["step_80"]
            identity = {
                "run_id": identifier,
                "initialization_seed": seed,
                "shuffle_seed": block["shuffle_seed"],
                "checkpoint_sha256": warm["sha256"],
                "initial_model_tensor_sha256": warm["model_tensor_sha256"],
                "plan": plan if projected else None,
                "calibration_sha256": calibration["identity"]["calibration_sha256"]
                if projected
                else None,
                "calibration_gradient_sha256": calibration.get("gradient_sha256")
                if projected
                else None,
                "basis_sha256": calibration.get("basis_sha256", {}).get(method)
                if projected
                else None,
                "schedule": schedule,
                "schedule_sha256": protocol["artifact_sha256"][schedule_file],
                "validation_examples_sha256": val_fingerprint,
                "method": method,
                "optimizer": protocol["optimizer"]["name"] if projected else "AdamW",
                "optimizer_settings": {
                    "training": settings["training"],
                    "tail_scale": settings["tail_scale"],
                },
                "selected_matrices": selection["eligible_matrices"]
                if projected
                else {},
                "rank": selection["rank"] if projected else None,
                "orientation": "canonical" if projected else None,
                "protocol_sha256": digest,
                "input_lock_sha256": lock_digest,
                "prepared_sha256": prepared_digest,
                "phase": prefix,
            }
            destination = directory / "runs" / identifier
            try:
                resource_check(root, protocol)
            except legacy.InvalidRun as exc:
                stopped = legacy.failure(exc, "resource_limit")
            reason = stopped or (
                calibration["failure"] if projected and bases is None else None
            )
            if reason is not None:
                runs[identifier] = _blocked(
                    identity, reason, perf_counter(), directory=destination
                )
                continue
            progress(f"{prefix} {identifier}")
            start = perf_counter()
            seed_rng = protocol["runtime"]["cpu_rng_seed"]
            random.seed(seed_rng)
            np.random.seed(seed_rng)
            torch.random.default_generator.manual_seed(seed_rng)
            arm_bases = bases[method] if projected else None
            result = None
            try:
                result = legacy.run_arm(
                    destination,
                    models[seed],
                    artifacts["corpus"],
                    artifacts[schedule_file],
                    protocol,
                    method,
                    arm_bases,
                    identity,
                    profile=profile,
                    replay=profile or block == preferred,
                    projected_optimizer=ColumnIsotropicProjectedAdamW,
                )
                if result.get("replay") is not None:
                    if result["replay"]["verified"]:
                        result["replay"]["restore_checks"] = verify_replay_restore(
                            destination, models[seed], arm_bases, protocol, result
                        )
                    else:
                        result["failure"]["code"] = "replay_failure"
                if (
                    prior is not None
                    and identifier in prior["runs"]
                    and result["status"] == "valid"
                ):
                    check_profile_prefix(
                        result,
                        prior["runs"][identifier],
                        protocol["runtime"]["profile_steps"],
                    )
                resource_check(root, protocol)
            except KeyboardInterrupt:
                stopped = {
                    "code": "interrupted",
                    "detail": "optimizer study interrupted",
                }
                path = destination / "result.json"
                if result is None:
                    result = (
                        json.loads(path.read_bytes())
                        if path.is_file()
                        else _blocked(identity, stopped, start, directory=destination)
                    )
                else:
                    result.update(status="invalid", failure=stopped)
            except legacy.RUN_ERRORS as exc:
                failure = legacy.failure(
                    exc, "replay_failure" if result is not None else "training_failure"
                )
                if result is None:
                    result = {**_blocked(identity, failure, start), "status": "invalid"}
                else:
                    result.update(status="invalid", failure=failure)
                if (
                    result.get("replay") is not None
                    and result["failure"]["code"] == "replay_failure"
                ):
                    result["replay"].update(verified=False, failure=result["failure"])
                if result["failure"]["code"] == "resource_limit":
                    stopped = result["failure"]
            result["end_to_end_wall_seconds"] = perf_counter() - start
            result["process_peak_rss_bytes"] = legacy.peak_rss_bytes()
            seal_json(destination / "verified_result.json", result)
            runs[identifier] = result
    endpoint = (
        protocol["runtime"]["profile_steps"]
        if profile
        else protocol["primary"]["endpoint"]
    )
    pairs = matched_results(design, runs, endpoint)
    raw = {
        "schema_version": 1,
        "phase": prefix,
        "protocol_sha256": digest,
        "input_lock_sha256": lock_digest,
        "prepared_sha256": prepared_digest,
        "calibrations": calibrations,
        "runs": runs,
        "blocks": pairs,
    }
    raw_digest = seal_json(directory / "raw_results.json", raw)
    if profile:
        validate_profile(
            root, directory, protocol, lock_digest, prepared_digest, raw, raw_digest
        )
    return raw


def check_profile_prefix(result, prior, steps):
    if (
        legacy.pilot._without_timings(prior["training"])
        != legacy.pilot._without_timings(result["training"][:steps])
        or prior["validation"][0]["loss"] != result["validation"][0]["loss"]
        or prior["identity"]["basis_sha256"] != result["identity"]["basis_sha256"]
    ):
        raise legacy.InvalidRun(
            "profile_prefix_mismatch", "full run differs from diagnostic prefix"
        )
    result["profile_prefix_verified"] = True


def validate_profile(
    root, directory, protocol, lock_digest, prepared_digest, raw, raw_digest
):
    budget = protocol["runtime"]
    full_steps = protocol["continuation"]["training"]["max_steps"]
    design = legacy.crossed_blocks(protocol)
    unique = {method: {b["runs"][method] for b in design} for method in METHODS}
    valid = all(run["status"] == "valid" for run in raw["runs"].values())
    seconds = sum(
        run["end_to_end_wall_seconds"]
        * len(unique[run["identity"]["method"]])
        * (full_steps / budget["profile_steps"])
        for run in raw["runs"].values()
    )
    artifact_estimate = _artifact_bytes(root) + sum(
        _artifact_bytes(directory / "runs" / key)
        * len(unique[run["identity"]["method"]])
        * 2
        for key, run in raw["runs"].items()
    )
    passed = (
        valid
        and raw["blocks"][0]["status"] == "valid"
        and seconds <= budget["max_estimated_wall_seconds_per_phase"]
        and artifact_estimate <= budget["max_artifact_bytes"]
        and legacy.peak_rss_bytes() <= budget["max_process_peak_rss_bytes"]
    )
    seal_json(
        directory / "feasibility.json",
        {
            "passed": passed,
            "input_lock_sha256": lock_digest,
            "prepared_sha256": prepared_digest,
            "raw_results_sha256": raw_digest,
            "estimated_study_wall_seconds": seconds,
            "estimated_total_artifact_bytes": artifact_estimate,
            "process_peak_rss_bytes": legacy.peak_rss_bytes(),
            "profile_block": raw["blocks"][0]["block_id"],
            "planned_unique_runs": {method: len(ids) for method, ids in unique.items()},
        },
    )
    if not passed:
        raise ValueError(
            "matched optimizer feasibility profile failed; see feasibility.json"
        )
