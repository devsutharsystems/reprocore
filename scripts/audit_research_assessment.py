"""Recompute Task 017 from saved measurements, using only the standard library."""

import argparse
import csv
import hashlib
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, stdev
from tempfile import NamedTemporaryFile

REPRO = "reproducibility"
POOLED = "energy_pooled"
FULL = "restarted_adamw"
ENERGY = "capture_percentage_points"
LOSS = "validation_nats_per_token"
OUTPUT = Path("results/task017_research_assessment")
STUDIES = dict(
    enumerate(
        (
            "task006_final",
            "task007_predictive_pooled",
            "task008_multiseed",
            "task009_heldout_test",
            "task010_sampling_sensitivity",
            "task011_multiplan_predictive",
            "task012_fixed_subspace",
            "task013_optimizer_study",
            "task014_orientation_study",
            "task015_column_isotropic_study",
            "task016_independent_seed_study",
        ),
        6,
    )
)


def cohort(rows, value, favorable):
    """Describe conditions within each seed before summarizing across seeds."""
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["seed"]].append(row[value])
    seeds = [
        {"seed": seed, "mean": mean(values), **describe(values, favorable)}
        for seed, values in sorted(grouped.items())
    ]
    means = [seed["mean"] for seed in seeds]
    return {
        "unit": ENERGY if value == "advantage_pp" else LOSS,
        "equal_seed_mean": mean(means),
        "sample_sd_across_seeds": stdev(means) if len(means) > 1 else None,
        "favorable_seeds": sum(favorable * value > 0 for value in means),
        "n_seeds": len(seeds),
        "seeds": seeds,
        **describe([row[value] for row in rows], favorable),
    }


def describe(values, favorable):
    return {
        "n": len(values),
        "favorable": sum(favorable * x > 0 for x in values),
        "unfavorable": sum(favorable * x < 0 for x in values),
        "ties": values.count(0),
        "min": min(values),
        "max": max(values),
    }


def capture_triplets(
    rows, step, rank, seed=None, plan=None, comparator=POOLED, matrix_count=12
):
    grouped = defaultdict(dict)
    for row in rows:
        if (row["step"], row["rank"]) != (step, rank):
            continue
        key = (
            row.get("initialization_seed", seed),
            row.get("ab_plan", plan or "single"),
            row.get("c_plan", "single"),
            row["triplet"],
        )
        methods = row["protocols"][plan]["methods"] if plan else row["methods"]
        values = tuple(methods[m]["energy"]["c"] for m in (REPRO, comparator))
        matrices = grouped[key]
        if row["matrix"] in matrices:
            raise ValueError(f"Duplicate matrix for {key}: {row['matrix']}")
        matrices[row["matrix"]] = values
    triplets = []
    for (model, ab, c, index), matrices in sorted(grouped.items()):
        if len(matrices) != matrix_count:
            raise ValueError(
                f"Expected {matrix_count} matrix records for {model}/{ab}/{c}/{index}"
            )
        valid = [v for v in matrices.values() if None not in v]
        repro, other = (
            (mean(v) for v in zip(*valid, strict=True)) if valid else (None, None)
        )
        triplets.append(
            {
                "seed": model,
                "ab_plan": ab,
                "c_plan": c,
                "triplet": index,
                "valid_matrices": len(valid),
                "repro_capture": repro,
                "comparison_capture": other,
                "advantage_pp": mean(100 * (a - b) for a, b in valid)
                if valid
                else None,
            }
        )
    return triplets


def capture_cells(triplets, policy):
    """Crossed data use one common triplet-index set per seed under balance."""
    slots = Counter(
        (row["seed"], row["triplet"]) for row in triplets if row["valid_matrices"] == 12
    )
    eligible = {
        "balanced": lambda row: slots[row["seed"], row["triplet"]] == 9,
        "complete": lambda row: row["valid_matrices"] == 12,
        "pairwise": lambda row: row["valid_matrices"] > 0,
    }[policy]
    used = [row for row in triplets if eligible(row)]
    grouped = defaultdict(list)
    for row in used:
        grouped[row["seed"], row["ab_plan"], row["c_plan"]].append(row)
    cells = [
        {
            "seed": seed,
            "ab_plan": ab,
            "c_plan": c,
            "n_triplets": len(items),
            **{
                field: mean(row[field] for row in items)
                for field in ("repro_capture", "comparison_capture", "advantage_pp")
            },
        }
        for (seed, ab, c), items in sorted(grouped.items())
    ]
    return used, cells


def recorded_overlap(record):
    nulls = record["null_distributions"]
    groups = defaultdict(list)
    checkpoints = record.get(
        "checkpoints", [{"completed_step": 0, "pairs": record.get("pairs")}]
    )
    for checkpoint in checkpoints:
        for pair in checkpoint["pairs"]:
            for entry in pair["parameters"].values():
                for rank, item in entry["by_rank"].items():
                    if item["status"] != "compared":
                        continue
                    comparison = item["comparison"]
                    null = nulls[comparison["null_key"]]
                    denom = min(
                        item[side]["effective_rank"] for side in ("batch_a", "batch_b")
                    )
                    trace = sum(cos**2 for cos in comparison["cosines"])
                    if "sorted_squared_overlaps" in null:
                        overlaps = null["sorted_squared_overlaps"]
                        null_mean = mean(overlaps)
                        # Use the stored trace for exact ties in the empirical tail.
                        tail = (
                            1
                            + sum(x >= comparison["squared_overlap"] for x in overlaps)
                        ) / (len(overlaps) + 1)
                    else:
                        null_mean = null["mean_squared_overlap"]
                        tail = comparison["null_upper_tail_probability"]
                    groups[checkpoint["completed_step"], int(rank)].append(
                        (trace / denom, null_mean / denom, tail)
                    )
    return [
        {
            "step": step,
            "rank": rank,
            "n_matrix_pairs": len(values),
            "mean_overlap": mean(a for a, _, _ in values),
            "mean_simulated_null": mean(b for _, b, _ in values),
            "above_null_mean": sum(a > b for a, b, _ in values),
            "empirical_tail_le_0_05": sum(p <= 0.05 for _, _, p in values),
        }
        for (step, rank), values in sorted(groups.items())
    ]


def final_loss(run):
    return next(row["loss"] for row in run["validation"] if row["step"] == 40)


def paired_block(seed, plan, schedule, orientation, losses):
    repro, pooled = losses[REPRO], losses[POOLED]
    full = losses[FULL]
    return {
        "seed": seed,
        "plan": plan,
        "schedule": schedule,
        "orientation": orientation,
        "repro_loss": repro,
        "pooled_loss": pooled,
        "full_loss": full,
        "delta": repro - pooled,
        "repro_minus_full": repro - full,
        "pooled_minus_full": pooled - full,
    }


def optimizer_outcomes(number, raw, references):
    runs = raw.get("runs", raw.get("arms"))
    if number == 12:
        blocks = [
            paired_block(
                180,
                "single",
                "single",
                "canonical",
                {method: final_loss(run) for method, run in runs.items()},
            )
        ]
    else:
        blocks = []
        for block in raw["blocks"]:
            losses = {
                method: final_loss(runs[key]) for method, key in block["runs"].items()
            }
            seed, schedule = block["initialization_seed"], block["schedule"]
            if FULL not in losses:
                losses[FULL] = final_loss(
                    references[f"seed-{seed}-schedule-{schedule}-{FULL}"]
                )
            blocks.append(
                paired_block(
                    seed,
                    block["plan"],
                    schedule,
                    block.get("orientation", "canonical"),
                    losses,
                )
            )
    by_orientation = {}
    for orientation in sorted({row["orientation"] for row in blocks}):
        selected = [row for row in blocks if row["orientation"] == orientation]
        result = cohort(selected, "delta", -1)
        for gap in ("repro_minus_full", "pooled_minus_full"):
            result[gap] = cohort(selected, gap, -1)
        by_orientation[orientation] = result
    return blocks, by_orientation


def shifts(blocks):
    canonical = {
        (b["seed"], b["plan"], b["schedule"]): b
        for b in blocks
        if b["orientation"] == "canonical"
    }
    result = []
    for block in blocks:
        if block["orientation"] == "canonical":
            continue
        base = canonical[block["seed"], block["plan"], block["schedule"]]
        result.append(
            {
                **block,
                "repro_shift": block["repro_loss"] - base["repro_loss"],
                "pooled_shift": block["pooled_loss"] - base["pooled_loss"],
                "delta_shift": block["delta"] - base["delta"],
                "winner_reversal": block["delta"] * base["delta"] < 0,
            }
        )
    return result


def factor_contrasts(blocks):
    contrasts = []
    for factor, fixed in (("plan", "schedule"), ("schedule", "plan")):
        grouped = defaultdict(list)
        for b in blocks:
            if b["orientation"] == "canonical":
                grouped[b["seed"], b[fixed]].append(b)
        for (seed, condition), items in sorted(grouped.items()):
            if len(items) == 2:
                first, second = sorted(items, key=lambda b: b[factor])
                contrasts.append(
                    {
                        "seed": seed,
                        "factor": factor,
                        "fixed_condition": condition,
                        "first": first[factor],
                        "second": second[factor],
                        "second_minus_first_delta": second["delta"] - first["delta"],
                        "winner_reversal": first["delta"] * second["delta"] < 0,
                    }
                )
    return contrasts


def memory_counts(run):
    memory = run["memory_final"]
    detail = Counter()
    for parameter in memory["parameters"].values():
        for name, tensor in parameter["tensors"].items():
            size = tensor["storage_bytes"]
            item_size = {"torch.float32": 4, "torch.int64": 8}[tensor["dtype"]]
            if (
                size != tensor["bytes"]
                or size != math.prod(tensor["shape"]) * item_size
            ):
                raise ValueError(f"Inconsistent tensor allocation: {tensor}")
            detail[parameter["path"], name] += size
    total = sum(detail.values())
    if total != memory["total_state_bytes"]:
        raise ValueError(f"Tensor sum {total} disagrees with recorded persistent state")
    known = ("exp_avg", "exp_avg_sq", "step", "basis")
    return {
        "model_parameter_bytes": run["model_parameter_bytes"],
        "selected_first_moment": detail["selected", "exp_avg"],
        "selected_second_moment": detail["selected", "exp_avg_sq"],
        "selected_step": detail["selected", "step"],
        "common_first_moment": detail["common", "exp_avg"],
        "common_second_moment": detail["common", "exp_avg_sq"],
        "common_step": detail["common", "step"],
        "common_state_total": sum(
            n for (path, _), n in detail.items() if path == "common"
        ),
        "fixed_basis": sum(n for (_, name), n in detail.items() if name == "basis"),
        "other": sum(n for (_, name), n in detail.items() if name not in known),
        "persistent_optimizer_state_bytes": total,
    }


class Archive:
    def __init__(self, root):
        self.root = root
        self.inventory = {}
        self.checks = []
        self.missing = []

    def path(self, path):
        path = Path(path)
        if path.suffix == ".parquet" and path.name.startswith("test-"):
            raise ValueError(f"Official test shard is metadata-only: {path}")
        return self.root / path

    def digest(self, path):
        key = Path(path).as_posix()
        if key not in self.inventory:
            with self.path(path).open("rb") as handle:
                digest = hashlib.file_digest(handle, "sha256").hexdigest()
            self.inventory[key] = digest
        return self.inventory[key]

    def read(self, path):
        self.digest(path)
        with self.path(path).open(encoding="utf-8") as handle:
            return json.load(handle)

    def csv(self, path):
        self.digest(path)
        with self.path(path).open(encoding="utf-8", newline="") as handle:
            return list(csv.DictReader(handle))

    def verify(self, path, expected, source):
        try:
            actual = self.digest(path)
        except FileNotFoundError:
            actual = None
        status = (
            "match"
            if actual == expected
            else "missing"
            if actual is None
            else "mismatch"
        )
        record = {
            "path": str(path),
            "source": str(source),
            "expected": expected,
            "actual": actual,
            "status": status,
        }
        self.checks.append(record)
        if status != "match":
            self.missing.append(record)

    def group(self, directory, hashes, source):
        for name, expected in sorted(hashes.items()):
            self.verify(directory / name, expected, source)

    def sidecar(self, path):
        self.digest(path)
        self.verify(
            path.with_suffix(".json"), self.path(path).read_text().split()[0], path
        )


def records_for_gradients(archive, number, directory):
    phase = "primary" if number == 11 else "experiment"
    if number == 7:
        return archive.read(directory / "raw_measurements.json")["measurements"]
    path = directory / phase / "raw_measurements.json"
    raw = archive.read(path)
    if number != 9:
        return raw["measurements"]
    records = []
    for item in raw["measurement_shards"]:
        shard = path.parent / item["file"]
        archive.verify(shard, item["sha256"], path)
        records.extend(archive.read(shard)["measurements"])
    if len(records) != raw["measurement_count"]:
        raise ValueError(f"Wrong number of archived Task 009 rows: {len(records)}")
    return records


def gradient_outcomes(archive, number, directory):
    rows = records_for_gradients(archive, number, directory)
    if number == 11:
        secondary = archive.read(directory / "secondary/raw_measurements.json")[
            "measurements"
        ]
        primary_keys = {(row["step"], row["rank"]) for row in rows}
        rows += [
            row for row in secondary if (row["step"], row["rank"]) not in primary_keys
        ]
    analyses = []
    for step, rank in sorted({(row["step"], row["rank"]) for row in rows}):
        plans = ("S8", "S9") if number == 10 else (None,)
        comparators = (POOLED, "energy_average") if number == 7 else (POOLED,)
        for plan in plans:
            for comparator in comparators:
                triplets = capture_triplets(
                    rows, step, rank, seed=172, plan=plan, comparator=comparator
                )
                policies = (
                    ("balanced", "complete", "pairwise")
                    if number == 11
                    else ("complete",)
                )
                for policy in policies:
                    used, cells = capture_cells(triplets, policy)
                    # Within one cell, complete matrix means feed directly into the seed mean.
                    summaries = cohort(
                        cells if number == 11 else used, "advantage_pp", 1
                    )
                    if summaries["n_seeds"] != (1 if number == 7 else 3):
                        raise ValueError(
                            f"Incomplete model-seed denominator for Task {number:03d}"
                        )
                    analyses.append(
                        {
                            "step": step,
                            "rank": rank,
                            "plan": plan,
                            "comparator": comparator,
                            "policy": policy,
                            "population": "historical_official_test"
                            if number == 9
                            else "validation",
                            "attempted_triplets": len(triplets),
                            "invalid_matrix_pairs": sum(
                                12 - row["valid_matrices"] for row in triplets
                            ),
                            "cell_triplets": describe(
                                [row["advantage_pp"] for row in used], 1
                            ),
                            "summary": summaries,
                            "cells": cells,
                            "triplets": triplets,
                        }
                    )
        if number == 10:
            left, right = [setting["triplets"] for setting in analyses[-2:]]
            matched_capture(analyses, left, right)
        if number == 8:
            for layer in (0, 1):
                layer_rows = [row for row in rows if row["layer"] == layer]
                layer_triplets = capture_triplets(
                    layer_rows, step, rank, matrix_count=6
                )
                eligible = {
                    (row["seed"], row["triplet"])
                    for row in analyses[-1]["triplets"]
                    if row["valid_matrices"] == 12
                }
                used = [
                    row
                    for row in layer_triplets
                    if (row["seed"], row["triplet"]) in eligible
                ]
                analyses[-1].setdefault("transformer_blocks", {})[layer] = cohort(
                    used, "advantage_pp", 1
                )
    if number == 11:
        for setting in analyses:
            if setting["policy"] != "balanced":
                continue
            changes = {}
            for plan in ("ab_plan", "c_plan"):
                strata = defaultdict(list)
                for cell in setting["cells"]:
                    strata[cell["seed"], cell[plan]].append(cell["advantage_pp"])
                changes[f"sign_changes_at_fixed_{plan}"] = {
                    "changes": sum(
                        min(values) < 0 < max(values) for values in strata.values()
                    ),
                    "strata": len(strata),
                }
            setting["plan_sensitivity"] = changes
    return analyses


def matched_capture(analyses, left, right):
    # Task 010 compares both selection plans on exactly the same complete C indices.
    pairs = [
        (a, b)
        for a, b in zip(left, right, strict=True)
        if a["valid_matrices"] == b["valid_matrices"] == 12
    ]
    for a, b in pairs:
        if (a["seed"], a["triplet"]) != (b["seed"], b["triplet"]):
            raise ValueError("Misaligned Task 010 C indices")
    matched = {
        "S8": cohort([a for a, _ in pairs], "advantage_pp", 1),
        "S9": cohort([b for _, b in pairs], "advantage_pp", 1),
        "S8_minus_S9": cohort(
            [
                {
                    "seed": a["seed"],
                    "advantage_pp": a["advantage_pp"] - b["advantage_pp"],
                }
                for a, b in pairs
            ],
            "advantage_pp",
            1,
        ),
    }
    analyses[-2]["matched_c"] = matched


def timing(runs, calibrations, phase):
    by_method = defaultdict(list)
    for run_id, run in runs.items():
        method = run.get("identity", {}).get("method", run_id)
        by_method[method].append(run)
    return {
        "phase_wall_seconds": phase["wall_seconds"],
        "phase_peak_rss_bytes": phase["process_peak_rss_bytes"],
        "measurement_phase_wall_seconds": phase.get("measurement_phase_wall_seconds"),
        "joint_calibration_cells": len(calibrations),
        "calibration_gradient_seconds": sum(
            c["gradient_a_seconds"] + c["gradient_b_seconds"] for c in calibrations
        ),
        "joint_svd_basis_seconds": sum(
            c["joint_selection_seconds"] for c in calibrations
        ),
        "joint_calibration_seconds": sum(c["total_seconds"] for c in calibrations),
        "by_method": {
            method: {
                "unique_runs": len(items),
                "mean_optimizer_call_seconds": mean(
                    row["optimizer_seconds"]
                    for item in items
                    for row in item["training"]
                ),
                "mean_forward_backward_clip_seconds": mean(
                    row["forward_backward_and_clip_seconds"]
                    for item in items
                    for row in item["training"]
                ),
                "mean_validation_seconds_per_arm": mean(
                    sum(row["seconds"] for row in item["validation"]) for item in items
                ),
                "mean_run_wall_seconds": mean(item["wall_seconds"] for item in items)
                if "wall_seconds" in items[0]
                else None,
            }
            for method, items in sorted(by_method.items())
        },
    }


def invariance(archive, directory, rotations):
    limits = archive.read(directory / "protocol.json")["numerical_tolerances"][
        "full_model"
    ]
    rows = archive.csv(directory / "run/numerical_invariance.csv")
    # Rebuild parameter maxima from per-tensor distances. The global relative
    # denominator is the full canonical model norm, recorded in the endpoint metric.
    parameters = defaultdict(list)
    for row in archive.csv(directory / "run/parameter_differences.csv"):
        parameters[row["run_id"]].append(row)
    values = {
        "validation_loss_abs_shift": [
            abs(row[key])
            for row in rotations
            for key in ("repro_shift", "pooled_shift")
        ],
        "matched_delta_abs_change": [abs(row["delta_shift"]) for row in rotations],
        "parameter_max_abs": [
            max(float(p["max_abs"]) for p in parameters[row["run_id"]]) for row in rows
        ],
        "parameter_relative_l2": [float(row["parameter_relative_l2"]) for row in rows],
    }
    diagnosis = archive.read(directory / "run/parameter_drift_diagnosis.json")[
        "by_rotated_arm"
    ]
    return {
        **{
            key: {
                "limit": limits[key],
                "max": max(items),
                "pass": sum(item <= limits[key] for item in items),
                "fail": sum(item > limits[key] for item in items),
            }
            for key, items in values.items()
        },
        "post_hoc": {
            "key_bias_squared_distance_fraction_min": min(
                row["key_bias_squared_l2_fraction"] for row in diagnosis
            ),
            "key_bias_squared_distance_fraction_max": max(
                row["key_bias_squared_l2_fraction"] for row in diagnosis
            ),
            "non_key_bias_absolute_fail": sum(
                row["non_key_bias_max_abs"] > limits["parameter_max_abs"]
                for row in diagnosis
            ),
            "non_key_bias_relative_fail": sum(
                row["non_key_bias_relative_l2"] > limits["parameter_relative_l2"]
                for row in diagnosis
            ),
            "non_key_bias_both_fail": sum(
                row["non_key_bias_max_abs"] > limits["parameter_max_abs"]
                and row["non_key_bias_relative_l2"] > limits["parameter_relative_l2"]
                for row in diagnosis
            ),
        },
    }


def verify_checkpoints(archive, number, directory, raw):
    if number in (6, 7):
        for record in raw["checkpoints"]:
            path = Path(record["checkpoint_path"])
            archive.verify(path, record["checkpoint_sha256"], directory)
        return
    if number in (8, 9, 10, 11, 13, 14, 15):
        historical = Path("results") / STUDIES[8] / "experiment"
        source = (
            directory / "checkpoint_verification.json"
            if number != 8
            else directory / "experiment/raw_measurements.json"
        )
        checkpoint_index = archive.read(source)
        records = checkpoint_index.get("checkpoints_by_seed")
        if records is None:
            records = [
                {
                    "initialization_seed": seed,
                    "checkpoints": [record],
                    **{
                        key: record[key]
                        for key in (
                            "training_manifest_sha256",
                            "training_metadata_sha256",
                        )
                    },
                }
                for seed, record in checkpoint_index.items()
            ]
        for seed in records:
            base = historical / f"seed-{seed['initialization_seed']}"
            for checkpoint in seed["checkpoints"]:
                archive.verify(base / checkpoint["file"], checkpoint["sha256"], source)
            for key, file in (
                ("training_manifest_sha256", "training_manifest.json"),
                ("training_metadata_sha256", "metadata.json"),
                ("metrics_sha256", "metrics.jsonl"),
            ):
                if key in seed:
                    archive.verify(base / file, seed[key], source)
    if number == 12:
        source = directory / "initial_model_provenance.json"
        record = archive.read(source)
        base = Path("results") / STUDIES[8] / "experiment/seed-180"
        archive.verify(base / record["file"], record["sha256"], source)
    if number == 16:
        source = directory / "input_lock.json"
        for record in archive.read(source)["checkpoint_records"].values():
            base = directory / record["directory"]
            manifest = base / "training_manifest.json"
            archive.verify(manifest, record["training_manifest_sha256"], source)
            contents = archive.read(manifest)
            archive.verify(
                base / "metadata.json", contents["training_metadata_sha256"], manifest
            )
            archive.verify(base / "metrics.jsonl", contents["metrics_sha256"], manifest)
            for key in ("step_40", "step_80"):
                checkpoint = record[key]
                archive.verify(base / checkpoint["file"], checkpoint["sha256"], source)


def verify_protocol(archive, number, directory, raw):
    if number in (6, 7):
        files = ("analysis_config",) if number == 6 else ("experiment", "sampling_plan")
        for name in files:
            archive.verify(directory / f"{name}.json", raw[f"{name}_sha256"], directory)
    elif number in (8, 9, 10, 11, 12):
        source = directory / "frozen_inputs.json"
        files = {
            "protocol": "evaluation_protocol" if number == 9 else "analysis_protocol",
            "sampling_plan": "sampling_plan",
            "dataset_manifest": "dataset_manifest",
            "source_revision": "source_revision",
            "checkpoint_verification": "checkpoint_verification",
        }
        frozen = archive.read(source)
        if number == 12:
            archive.group(
                directory,
                {f"{k}.json": v for k, v in frozen["input_sha256"].items()},
                source,
            )
        elif number in (10, 11):
            archive.group(directory, frozen["sha256"], source)
        else:
            archive.group(
                directory,
                {
                    f"{file}.json": frozen[f"{key}_sha256"]
                    for key, file in files.items()
                    if f"{key}_sha256" in frozen
                },
                source,
            )
    else:
        name = "pre_training_protocol" if number == 16 else "protocol"
        source = directory / f"{name}.json"
        archive.sidecar(source.with_suffix(".sha256"))
        archive.verify(
            source, raw["protocol_sha256"], directory / "run/raw_results.json"
        )
        protocol = archive.read(source)
        hashes = protocol[
            "artifact_sha256" if number == 16 else "frozen_artifact_sha256"
        ]
        archive.group(directory, hashes, source)
        if number == 16:
            archive.sidecar(directory / "input_lock.sha256")
            archive.sidecar(directory / "run/raw_results.sha256")
            archive.verify(
                directory / "input_lock.json",
                raw["input_lock_sha256"],
                directory / "run/raw_results.json",
            )
        if number in (13, 14):
            runtime = directory / "run/runtime.json"
            archive.verify(
                directory / "run/raw_results.json",
                archive.read(runtime)["raw_results_sha256"],
                runtime,
            )


def optimizer_study(archive, number, directory, raw):
    runs = raw.get("runs", raw.get("arms"))
    reference_dir = Path("results") / STUDIES[13] / "run"
    references = (
        archive.read(reference_dir / "raw_results.json")["runs"]
        if number in (14, 15)
        else {}
    )
    phase = archive.read(directory / "run/runtime.json")
    memory = {}
    for run_id, run in sorted(runs.items()):
        source = directory / "run/raw_results.json"
        base = directory / "run"
        if number != 12:
            base = base / "runs" / run_id
        snapshot = run["final_checkpoint"]
        archive.verify(base / snapshot["file"], snapshot["sha256"], source)
        interruption = run.get("interruption_checkpoint")
        if interruption:
            archive.verify(base / interruption["file"], interruption["sha256"], source)
        per_run = base / (f"{run_id}.json" if number == 12 else "result.json")
        if final_loss(archive.read(per_run)) != final_loss(run):
            raise ValueError(
                f"Endpoint disagrees with consolidated raw record: {per_run}"
            )
        method = run.get("identity", {}).get("method", run_id)
        counts = memory_counts(run)
        if method in memory and counts != memory[method]:
            raise ValueError(
                f"Nonconstant persistent storage for Task {number:03d} / {method}"
            )
        memory[method] = counts
    if number == 15:
        for reference in archive.read(directory / "full_adamw_reference.json").values():
            if final_loss(reference) != final_loss(references[reference["run_id"]]):
                raise ValueError("Task 015 saved reference disagrees with Task 013")
    for filename in (
        "state_memory.csv",
        "state_accounting.csv",
        "memory.csv",
        "state_tensors.csv",
    ):
        path = directory / "run" / filename
        if archive.path(path).is_file():
            archive.digest(path)
    calibrations = [
        c["selection_timings"] for c in raw.get("calibrations", {}).values()
    ]
    if number == 12:
        calibrations = [phase["shared_calibration"]]
    for calibration in raw.get("calibrations", {}).values():
        base = (
            directory
            if number in (14, 15)
            else directory / ("profile" if number == 16 else "run")
        )
        path = base / calibration["provenance_file"]
        archive.verify(
            path, calibration["provenance_sha256"], directory / "run/raw_results.json"
        )
        if number == 16:
            archive.verify(
                path.parent / "bases.pt", calibration["basis_bundle_sha256"], path
            )
    if number in (14, 15):
        source = directory / "prepare/manifest.json"
        archive.sidecar(source.with_suffix(".sha256"))
        archive.verify(
            source, raw["prepared_sha256"], directory / "run/raw_results.json"
        )
        for calibration in archive.read(source)["calibrations"].values():
            basis = calibration["prepared_bases"]
            path = (directory / calibration["provenance_file"]).parent / basis["file"]
            archive.verify(path, basis["sha256"], source)
    if number == 16:
        archive.sidecar(directory / "profile/calibrations/manifest.sha256")
        archive.verify(
            directory / "profile/calibrations/manifest.json",
            raw["prepared_sha256"],
            directory / "run/raw_results.json",
        )
    blocks, estimates = optimizer_outcomes(number, raw, references)
    rotations = shifts(blocks)
    result = {
        "blocks": blocks,
        "by_orientation": estimates,
        "calibration_schedule_contrasts": factor_contrasts(blocks),
        "rotation_shifts": rotations,
        "rotation_summary": {
            "winner_reversals": sum(row["winner_reversal"] for row in rotations),
            "comparisons": len(rotations),
            "mean_abs_delta_shift": mean(abs(row["delta_shift"]) for row in rotations),
            "max_abs_delta_shift": max(abs(row["delta_shift"]) for row in rotations),
            "mean_abs_arm_loss_shift": mean(
                abs(row[key])
                for row in rotations
                for key in ("repro_shift", "pooled_shift")
            ),
            "max_abs_arm_loss_shift": max(
                abs(row[key])
                for row in rotations
                for key in ("repro_shift", "pooled_shift")
            ),
        }
        if rotations
        else None,
        "memory_by_method": memory,
        "timing": timing(runs, calibrations, phase),
    }
    if number != 12:
        result["timing"]["calibration_wall_seconds"] = sum(
            c["wall_seconds"] for c in raw["calibrations"].values()
        )
    if number == 15:
        result["invariance"] = invariance(archive, directory, rotations)
    return result


def verify_corpus(archive, path):
    manifest = archive.read(path)
    directory = Path("data/wikitext-2-raw-v1")
    for split in ("train", "validation"):
        shard = manifest["shards"][split]
        archive.verify(directory / shard["filename"], shard["sha256"], path)


def collect(root):
    archive = Archive(root)
    metrics = {"overlap": {}, "gradient_capture": {}, "optimizer": {}}
    for number in (3, 5, *STUDIES):
        task = f"{number:03d}"
        try:
            if number == 3:
                for mode in ("adamw_tiny", "adamw_mps_smoke"):
                    for file in ("metadata.json", "metrics.jsonl"):
                        archive.digest(Path("results") / mode / file)
                continue
            if number == 5:
                path = Path("results/gradient_sanity/task005.json")
                metrics["overlap"][task] = recorded_overlap(archive.read(path))
                continue
            directory = Path("results") / STUDIES[number]
            if number == 12:
                directory /= "run"
            if number == 6:
                raw = archive.read(directory / "raw_pairs.json")
                metrics["overlap"][task] = recorded_overlap(raw)
            elif number <= 11:
                metrics["gradient_capture"][task] = gradient_outcomes(
                    archive, number, directory
                )
                phase = (
                    "." if number == 7 else "primary" if number == 11 else "experiment"
                )
                raw = archive.read(directory / phase / "raw_measurements.json")
            else:
                raw = archive.read(
                    directory
                    / ("raw_results.json" if number == 12 else "run/raw_results.json")
                )
                metrics["optimizer"][task] = optimizer_study(
                    archive, number, Path("results") / STUDIES[number], raw
                )
            verify_protocol(archive, number, directory, raw)
            verify_checkpoints(archive, number, directory, raw)
            verify_corpus(archive, directory / "dataset_manifest.json")
        except FileNotFoundError as error:
            path = Path(error.filename).relative_to(root)
            archive.missing.append(
                {"task": task, "path": str(path), "status": "missing_required_input"}
            )
            print(f"Task {task}: required artifact missing: {path}", file=sys.stderr)
    return archive, metrics


DECISIONS = [
    (
        "A",
        "Strong baselines and tail ablation",
        "Select",
        "Isolates learned direction choice and the contribution of projected adaptation",
        "Matched runner and several new controls, medium implementation and run cost",
        "Paired seed, calibration and schedule design; prespecified random draws and endpoint",
    ),
    (
        "B",
        "More independent seeds",
        "Postpone",
        "Tests whether the selector gap generalizes",
        "Existing runner, low implementation cost; runtime grows with seeds",
        "Easy to reproduce; even a stable gap leaves random and first-order alternatives unresolved",
    ),
    (
        "C",
        "State Pareto study",
        "Postpone",
        "Tests competitiveness across rank, accuracy, memory and amortized compute",
        "Needs baseline and rank protocols plus isolated profiling; broad run cost",
        "Interpretable with baseline controls; many interactions and tuning choices",
    ),
    (
        "D",
        "Dynamic subspaces",
        "Defer",
        "Could test tracking of useful directions after fixed-selection utility is established",
        "Refresh, transport and allocation policies plus replay and numerical checks; high cost",
        "Changes geometry, state, timing and update rules together",
    ),
    (
        "E",
        "Diagnostic research pivot",
        "Retain as fallback",
        "Preserves supported diagnostic and engineering results",
        "Low resource burden and relies on existing tools",
        "Reproducible; leaves the most direct mechanism test unperformed",
    ),
]

EVIDENCE_LIMITS = {
    "001–004": "No canonical model/data snapshot for the synthetic smoke outputs; CPU checkpoint fidelity verified by the test suite.",
    "005–011": "Original gradient matrices and singular-vector inputs are absent; only derived observations, plans and model checkpoints are available.",
    "009": "Official test shard checked by path metadata only. Saved test-gradient measurements are historical exposure.",
    "012–016": "No independent end-to-end performance repeats, isolated peak RSS, or raw token-level validation logits; the stored evaluations and tensor accounting support arithmetic verification.",
    "012–013": "No standalone binary calibration basis bundles; final optimizer snapshots and selection provenance are archived.",
    "015": "Post hoc functional probes are archived; no comparable probe exists for all fresh runs, accelerators or longer horizons.",
}


def memory_comparison(metrics):
    rows = []
    for task, method, label in (
        ("013", FULL, "full_adamw"),
        ("013", REPRO, "coordinatewise_projected"),
        ("015", REPRO, "column_isotropic_projected"),
    ):
        study = metrics["optimizer"].get(task)
        if study is None:
            continue
        rows.append(
            {
                "task": task,
                "optimizer": label,
                **study["memory_by_method"][method],
                "source_phase_peak_rss_bytes": study["timing"]["phase_peak_rss_bytes"],
            }
        )
    reference = next(
        (
            row["persistent_optimizer_state_bytes"]
            for row in rows
            if row["optimizer"] == "full_adamw"
        ),
        None,
    )
    if reference is not None:
        for row in rows:
            row["fraction_of_full_state"] = (
                row["persistent_optimizer_state_bytes"] / reference
            )
            row["bytes_saved_vs_full"] = (
                reference - row["persistent_optimizer_state_bytes"]
            )
    return rows


def write_file(path, content, *, csv_rows=False):
    # Replace the destination rather than writing through an existing link.
    with NamedTemporaryFile(
        mode="w", encoding="utf-8", newline="", dir=path.parent, delete=False
    ) as handle:
        staged = Path(handle.name)
        try:
            if csv_rows:
                writer = csv.DictWriter(
                    handle, fieldnames=list(content[0]) if content else []
                )
                writer.writeheader()
                writer.writerows(content)
            else:
                json.dump(content, handle, indent=2, sort_keys=True, allow_nan=False)
                handle.write("\n")
            handle.close()
            staged.replace(path)
        finally:
            staged.unlink(missing_ok=True)


def export(root, archive, metrics):
    output = root / OUTPUT
    if output.resolve() != output:
        raise ValueError(
            f"Task 017 output must be inside the workspace without symlink redirects: {output}"
        )
    output.mkdir(parents=True, exist_ok=True)
    seeds, blocks, gradient_seeds = [], [], []
    for task, study in sorted(metrics["optimizer"].items()):
        blocks.extend(
            {"task": task, "unit": LOSS, **block} for block in study["blocks"]
        )
        for orientation, summary in sorted(study["by_orientation"].items()):
            seeds.extend(
                {"task": task, "orientation": orientation, "unit": LOSS, **seed}
                for seed in summary["seeds"]
            )
    for task, settings in sorted(metrics["gradient_capture"].items()):
        for setting in settings:
            keys = ("step", "rank", "plan", "comparator", "policy", "population")
            label = {key: setting[key] for key in keys}
            gradient_seeds.extend(
                {"task": task, "unit": ENERGY, **label, **seed}
                for seed in setting["summary"]["seeds"]
            )
    write_file(output / "recomputed_metrics.json", metrics)
    for filename, rows in (
        ("optimizer_seed_evidence.csv", seeds),
        ("optimizer_blocks.csv", blocks),
        ("gradient_seed_evidence.csv", gradient_seeds),
        ("memory_comparison.csv", memory_comparison(metrics)),
        (
            "source_inventory.csv",
            [{"path": p, "sha256": h} for p, h in sorted(archive.inventory.items())],
        ),
        ("hash_verification.csv", archive.checks),
        (
            "decision_matrix.csv",
            [
                dict(
                    zip(
                        (
                            "option",
                            "direction",
                            "decision",
                            "scientific_value",
                            "resources_dependencies",
                            "confounding_reproducibility",
                        ),
                        row,
                        strict=True,
                    )
                )
                for row in DECISIONS
            ],
        ),
    ):
        write_file(output / filename, rows, csv_rows=True)
    write_file(
        output / "missing_evidence.json",
        {"scope_limits": EVIDENCE_LIMITS, "artifact_issues": archive.missing},
    )
    test = root / "data/wikitext-2-raw-v1/test-00000-of-00001.parquet"
    write_file(
        output / "verification.json",
        {
            "official_test_shard_present_metadata_only": test.is_file(),
            "official_test_shard_opened": False,
            "experiment_execution": "none",
            "hash_status_counts": dict(
                Counter(check["status"] for check in archive.checks)
            ),
            "inventory_count": len(archive.inventory),
            "evidence_scope": "Saved numeric records, source byte SHA-256, and metadata. Checkpoints and basis bundles hashed without deserialization.",
            "missing_evidence": "missing_evidence.json",
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root", type=Path, default=Path(__file__).resolve().parents[1]
    )
    args = parser.parse_args()
    root = args.root.resolve()
    archive, metrics = collect(root)
    export(root, archive, metrics)
    for issue in archive.missing:
        print(f"{issue['status']}: {issue['path']}", file=sys.stderr)
    return int(bool(archive.missing))


if __name__ == "__main__":
    sys.exit(main())
