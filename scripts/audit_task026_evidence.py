"""Verify the public Task 025B v6 records without reading the scientific archive."""

import argparse
import csv
import io
import json
import math
import re
from collections import Counter
from hashlib import sha256
from itertools import product
from pathlib import Path
from statistics import mean, stdev

PREFIX = "task025b_v6_"
PROVENANCE = PREFIX + "provenance.json"
PROVENANCE_SHA256 = "bbb03e4067b64ccc5a683f2676b6ddf073658897753615421da480ca60517672"
REPO_EVIDENCE = Path(__file__).resolve().parents[1] / "docs/evidence"

SEEDS = (260, 262, 264, 266)
STEPS = (0, 20, 40, 60, 80)
REFRESH_STEPS = (20, 40, 60)
ENDPOINTS = (40, 80)
DYNAMIC = "dynamic_repro"
RANDOM_ARMS = ("dynamic_random_r1", "dynamic_random_r2")
PRIMARY = ("fixed_repro", "rank4_refit")
REFRESHING = {"rank4_refit", DYNAMIC, "dynamic_pooled", *RANDOM_ARMS}
STATE_BYTES = {
    "fixed_repro": 209088,
    "rank4_refit": 209088,
    DYNAMIC: 209088,
    "dynamic_pooled": 209088,
    "dynamic_random_r1": 209088,
    "dynamic_random_r2": 209088,
    "residual_tail": 191072,
    "hybrid_first_order": 176736,
    "restarted_adamw": 701072,
}
COMPARATORS = {
    **{arm: (arm,) for arm in STATE_BYTES if arm != DYNAMIC},
    "random_within_seed_mean": RANDOM_ARMS,
}
PLANNED = {
    f"task025-v1-seed-{seed}-{arm}": (seed, arm)
    for seed, arm in product(SEEDS, STATE_BYTES)
}

IDENTITY = ("run_id", "seed", "arm")
LOSS_COLUMNS = tuple(f"loss_step_{step}" for step in STEPS)
DELTA_COLUMNS = tuple(f"delta_{seed}" for seed in SEEDS)
REFRESH_PHASES = (
    "allocate",
    "candidate_other",
    "extraction",
    "fit",
    "refresh_transaction",
    "score",
)
UPDATE_PHASES = ("clipping", "forward_backward", "optimizer")
OTHER_PHASES = ("checkpoint", "diagnostics", "evaluation", "startup")
REMAINDERS = ("outside_timed_rows_seconds", "phase_unattributed_seconds")
MOMENTS = (
    "basis_bytes",
    "selected_age_bytes",
    "selected_first_moment_bytes",
    "selected_second_moment_bytes",
)
MEMORY_DETAILS = ("rank_dependent_bytes", "selected_bytes", "selected_fixed_bytes")
SCHEMAS = {
    "completion_matrix": (
        *IDENTITY,
        "status",
        "completed_updates",
        "warm_model_sha256",
        *LOSS_COLUMNS,
    ),
    "validation_trajectories": (
        *IDENTITY,
        "step",
        "loss_nats_per_token",
        "target_tokens",
        "targets_sha256",
        "runner_elapsed_seconds",
        "standalone_elapsed_seconds",
    ),
    "paired_comparisons": (
        "step",
        "comparator",
        *DELTA_COLUMNS,
        "mean",
        "sample_sd",
        "min",
        "max",
        "favorable",
        "adverse",
        "ties",
    ),
    "rank_and_reset_history": (
        *IDENTITY,
        "step",
        "matrix",
        "old_rank",
        "new_rank",
        "old_sha256",
        "new_sha256",
        "old_age",
        "new_age",
        "action",
        "kind",
    ),
    "optimizer_memory": (
        *IDENTITY,
        "step",
        "boundary",
        "reserved_bytes",
        "live_bytes",
        "common_live_bytes",
        "common_reserved_bytes",
        *MOMENTS,
        *MEMORY_DETAILS,
    ),
    "wall_timing": (
        *IDENTITY,
        "elapsed_seconds",
        *REMAINDERS,
        *REFRESH_PHASES,
        *UPDATE_PHASES,
        *OTHER_PHASES,
        "refresh_compute_seconds",
        "refresh_compute_fraction",
        "attributed_shared_startup_seconds",
        "peak_rss_bytes",
        "baseline_rss_bytes",
    ),
}

FROZEN_IDENTITY = {
    "branch": "research/dynamic-allocation-v0.2",
    "commit": "337371e59848339928f5b0dd6311d3141d61e9bf",
    "freeze_sha256": "55b93a15d6ecc95c4e4ec92f258cd1aacfc3022e56983fbbd3ffa698bc3e13ab",
    "preflight_sha256": "e2701b43fd5e38208f091706cbe0d710edc56df3b07d0aecd549ff7ad933e6a7",
    "execution_policy_sha256": "e15dc6b02cc157c704a819e2e39fda71a6427cd09ec66e308962addcc4105a50",
    "stage_b_approval_sha256": "e5e8195dcc3c2562b9d14280263eb5728ca0f7c54a3bd0df7093bf4e64025907",
    "review_zip_sha256": "d31ccd39bbb750e390f1f71f30764438553ae0214ce2381e28d8e55502ec2778",
}
VALIDATION_SHA256 = "1a309c5facdf0fd48bd597e0ad398b3209104c4b6fcf6f01b5251a96775907d0"
VALIDATION_TOKENS = 119040
SCHEMA = "reprocore.task026.public_evidence.v1"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def parse_int(value):
    require(re.fullmatch(r"0|[1-9][0-9]*", value), "invalid integer field")
    return int(value)


def parse_float(value):
    require(
        re.fullmatch(r"-?[0-9]+(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?", value),
        "invalid numeric field",
    )
    number = float(value)
    require(math.isfinite(number), "nonfinite numeric field")
    return number


def valid_hash(value):
    return isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value) is not None


def same_time(left, right):
    return math.isclose(left, right, rel_tol=0, abs_tol=1e-8)


def index_records(rows, fields, expected, label):
    index = {}
    for row in rows:
        key = tuple(row[field] for field in fields)
        require(key not in index, f"duplicate {label}: {key!r}")
        index[key] = row
    missing = expected - index.keys()
    extra = index.keys() - expected
    require(not missing, f"missing {label}: {min(missing, default=())!r}")
    require(not extra, f"unexpected {label}: {min(extra, default=())!r}")
    return index


def paired_statistics(losses, step, comparator):
    """Return descriptive differences in frozen seed order."""
    references = COMPARATORS[comparator]
    values = [
        losses[seed, DYNAMIC, step]
        - mean(losses[seed, arm, step] for arm in references)
        for seed in SEEDS
    ]
    return {
        **dict(zip(DELTA_COLUMNS, values, strict=True)),
        "mean": mean(values),
        "sample_sd": stdev(values),
        "min": min(values),
        "max": max(values),
        "favorable": sum(value < 0 for value in values),
        "adverse": sum(value > 0 for value in values),
        "ties": sum(value == 0 for value in values),
    }


def advancement_passed(pairs, rank_changes):
    return rank_changes > 0 and all(
        pairs[80, arm]["mean"] < 0 and pairs[80, arm]["favorable"] >= 3
        for arm in PRIMARY
    )


def public_tables(root, provenance):
    expected = {PREFIX + name + ".csv" for name in SCHEMAS}
    require(
        {path.name for path in root.glob(PREFIX + "*")} == expected | {PROVENANCE},
        "unexpected or missing public evidence file",
    )
    hashes = provenance["export_sha256"]
    require(hashes.keys() == expected, "incorrect public export inventory")
    tables = {}
    for name, fields in SCHEMAS.items():
        filename = PREFIX + name + ".csv"
        path = root / filename
        require(path.is_file() and not path.is_symlink(), f"unsafe export: {filename}")
        data = path.read_bytes()
        require(
            sha256(data).hexdigest() == hashes[filename],
            f"export digest mismatch: {filename}",
        )
        # The CSV schemas only need identifiers, hashes, decimal numbers and commas.
        require(
            re.fullmatch(rb"[a-zA-Z0-9_.,+\-\n]+", data),
            f"unexpected characters in {filename}",
        )
        reader = csv.DictReader(io.StringIO(data.decode("ascii")), strict=True)
        require(tuple(reader.fieldnames or ()) == fields, f"invalid header: {filename}")
        rows = list(reader)
        require(
            all(None not in row and None not in row.values() for row in rows),
            f"malformed row: {filename}",
        )
        tables[name] = rows
    return tables


def check_run_identity(rows):
    for row in rows:
        require(
            PLANNED.get(row["run_id"]) == (parse_int(row["seed"]), row["arm"]),
            f"run identity mismatch: {row['run_id']!r}",
        )


def check_quality(tables, provenance):
    runs = index_records(
        tables["completion_matrix"],
        ("run_id",),
        {(run_id,) for run_id in PLANNED},
        "planned run",
    )
    schedule = {(run_id, str(step)) for run_id, step in product(PLANNED, STEPS)}
    points = index_records(
        tables["validation_trajectories"],
        ("run_id", "step"),
        schedule,
        "validation observation",
    )
    warm = {row["seed"]: row for row in provenance["warm_starts"]}
    require(
        tuple(row["seed"] for row in provenance["warm_starts"]) == SEEDS
        and len({row["initial_model_sha256"] for row in warm.values()}) == len(SEEDS)
        and len({row["endpoint_model_sha256"] for row in warm.values()}) == len(SEEDS)
        and all(
            row["recorded_exact_replay"] is True
            and row["updates"] == 80
            and valid_hash(row["initial_model_sha256"])
            and valid_hash(row["endpoint_model_sha256"])
            for row in warm.values()
        ),
        "invalid warm-start evidence",
    )
    losses = {}
    for run_id, (seed, arm) in PLANNED.items():
        run = runs[run_id,]
        require(
            run["status"] == "COMPLETE" and run["completed_updates"] == "80",
            f"incomplete run: {run_id}",
        )
        require(
            run["warm_model_sha256"] == warm[seed]["endpoint_model_sha256"],
            f"warm model mismatch: {run_id}",
        )
        for step in STEPS:
            row = points[run_id, str(step)]
            loss = parse_float(row["loss_nats_per_token"])
            require(
                loss >= 0
                and loss == parse_float(run[f"loss_step_{step}"])
                and parse_int(row["target_tokens"]) == VALIDATION_TOKENS
                and row["targets_sha256"] == VALIDATION_SHA256,
                f"validation value or target identity mismatch: {run_id} step {step}",
            )
            losses[seed, arm, step] = loss
    for seed in SEEDS:
        require(
            len({losses[seed, arm, 0] for arm in STATE_BYTES}) == 1,
            f"step-zero loss mismatch: {seed}",
        )
    return losses, points


def check_pairs(rows, losses):
    keys = {(str(step), arm) for step, arm in product(ENDPOINTS, COMPARATORS)}
    rows = index_records(rows, ("step", "comparator"), keys, "paired comparison")
    pairs = {}
    for step, comparator in product(ENDPOINTS, COMPARATORS):
        expected = paired_statistics(losses, step, comparator)
        row = rows[str(step), comparator]
        require(
            all(
                parse_float(row[field]) == value
                if isinstance(value, float)
                else parse_int(row[field]) == value
                for field, value in expected.items()
            ),
            f"paired comparison mismatch: step {step} {comparator}",
        )
        pairs[step, comparator] = expected
    return pairs


def check_refresh(rows, matrices):
    refreshing = [run_id for run_id, (_, arm) in PLANNED.items() if arm in REFRESHING]
    schedule = set(product(refreshing, map(str, REFRESH_STEPS), matrices))
    rows = index_records(
        rows, ("run_id", "step", "matrix"), schedule, "refresh transition"
    )
    counts = {
        arm: Counter(rank_changes=0, resets=0, preserved=0) for arm in STATE_BYTES
    }
    initial = {}
    for run_id, matrix in product(refreshing, matrices):
        seed, arm = PLANNED[run_id]
        last = None
        seen_age = 0
        for step in REFRESH_STEPS:
            row = rows[run_id, str(step), matrix]
            old = parse_int(row["old_rank"]), row["old_sha256"]
            new = parse_int(row["new_rank"]), row["new_sha256"]
            old_age = parse_int(row["old_age"])
            new_age = parse_int(row["new_age"])
            require(
                valid_hash(old[1]) and valid_hash(new[1]),
                f"invalid basis digest: {run_id}",
            )
            if step == REFRESH_STEPS[0]:
                require(
                    old[0] == 4 and initial.setdefault((seed, matrix), old) == old,
                    f"initial basis mismatch: {run_id}",
                )
            else:
                require(old == last, f"broken basis history: {run_id} step {step}")
            lo, hi = matrices[matrix]
            require(
                lo <= new[0] <= hi and (arm != "rank4_refit" or new[0] == 4),
                f"invalid rank: {run_id}",
            )
            require(
                old_age == seen_age + 20, f"invalid pre-refresh moment age: {run_id}"
            )
            changed = old != new
            if old[0] != new[0]:
                kinds = {"rank_increase" if new[0] > old[0] else "rank_decrease"}
                counts[arm]["rank_changes"] += 1
            else:
                kinds = {"same_span", "span_replacement"} if changed else {"unchanged"}
            require(
                row["kind"] in kinds
                and row["action"] == ("reset" if changed else "preserve")
                and new_age == (0 if changed else old_age),
                f"invalid refresh action or moment age: {run_id} step {step}",
            )
            counts[arm]["resets" if changed else "preserved"] += 1
            last, seen_age = new, new_age
    return {arm: dict(count) for arm, count in counts.items()}


def check_memory(rows):
    expected = {
        (run_id, str(step), boundary)
        for run_id, (_, arm) in PLANNED.items()
        for step, boundary in [
            (0, "start"),
            (1, "update"),
            (80, "update"),
            *(
                (step, side)
                for step, side in product(
                    REFRESH_STEPS, ("before_refresh", "after_refresh")
                )
                if arm in REFRESHING
            ),
        ]
    }
    index_records(rows, ("run_id", "step", "boundary"), expected, "memory observation")
    for row in rows:
        arm = row["arm"]
        selected = sum(parse_int(row[field]) for field in MOMENTS)
        live = parse_int(row["live_bytes"])
        reserve = parse_int(row["reserved_bytes"])
        common_live = parse_int(row["common_live_bytes"])
        common_reserved = parse_int(row["common_reserved_bytes"])
        require(
            reserve == STATE_BYTES[arm] == selected + common_reserved
            and live == selected + common_live <= reserve
            and (common_live == 0 if row["step"] == "0" else live == reserve)
            and common_live <= common_reserved,
            f"inconsistent optimizer memory: {row['run_id']}",
        )
        if arm in REFRESHING and row["step"] != "0":
            dependent, total, fixed = (
                parse_int(row[field]) for field in MEMORY_DETAILS
            )
            require(
                total == selected == dependent + fixed
                and dependent
                == parse_int(row["basis_bytes"])
                + parse_int(row["selected_first_moment_bytes"]),
                f"inconsistent selected memory: {row['run_id']}",
            )
        else:
            require(
                all(not row[field] for field in MEMORY_DETAILS),
                f"unexpected memory details: {row['run_id']}",
            )


def check_timing(rows, points, rss_limit):
    timing = index_records(
        rows, ("run_id",), {(run_id,) for run_id in PLANNED}, "timing observation"
    )
    for (run_id,), row in timing.items():
        parts = {
            part: parse_float(row[part])
            for part in (*REFRESH_PHASES, *UPDATE_PHASES, *OTHER_PHASES, *REMAINDERS)
        }
        refresh = sum(parts[part] for part in REFRESH_PHASES)
        compute = sum(parts[part] for part in UPDATE_PHASES)
        elapsed = parse_float(row["elapsed_seconds"])
        shared = parse_float(row["attributed_shared_startup_seconds"])
        require(
            all(value >= 0 for value in parts.values())
            and same_time(math.fsum(parts.values()), elapsed)
            and same_time(parse_float(row["refresh_compute_seconds"]), refresh)
            and compute > 0
            and same_time(
                parse_float(row["refresh_compute_fraction"]),
                refresh / (compute + refresh),
            )
            and shared >= 0
            and 0 < parse_int(row["peak_rss_bytes"]) < rss_limit
            and (
                not row["baseline_rss_bytes"]
                or 0 < parse_int(row["baseline_rss_bytes"]) < rss_limit
            ),
            f"invalid wall timing or RSS: {run_id}",
        )
        previous = 0
        for step in STEPS:
            point = points[run_id, str(step)]
            runner = parse_float(point["runner_elapsed_seconds"])
            standalone = parse_float(point["standalone_elapsed_seconds"])
            require(
                previous <= runner <= elapsed
                and same_time(standalone, runner + shared),
                f"invalid validation clock: {run_id} step {step}",
            )
            previous = runner


def audit_public(root):
    manifest = root / PROVENANCE
    require(
        manifest.is_file() and not manifest.is_symlink(),
        "missing or unsafe public provenance",
    )
    raw = manifest.read_bytes()
    require(
        sha256(raw).hexdigest() == PROVENANCE_SHA256,
        "public provenance digest mismatch",
    )
    provenance = json.loads(raw)
    require(
        provenance["schema"] == SCHEMA
        and provenance["frozen_identity"] == FROZEN_IDENTITY,
        "frozen evidence identity mismatch",
    )
    tables = public_tables(root, provenance)
    for name, rows in tables.items():
        if name != "paired_comparisons":
            check_run_identity(rows)
    losses, points = check_quality(tables, provenance)
    pairs = check_pairs(tables["paired_comparisons"], losses)
    ranks = check_refresh(
        tables["rank_and_reset_history"], provenance["matrix_rank_bounds"]
    )
    check_memory(tables["optimizer_memory"])
    check_timing(
        tables["wall_timing"], points, provenance["resource_limits"]["rss_bytes"]
    )
    decision = (
        "PASSED"
        if advancement_passed(pairs, ranks[DYNAMIC]["rank_changes"])
        else "FAILED"
    )
    require(
        decision == provenance["scientific_advancement"] == "FAILED",
        "scientific advancement mismatch",
    )
    replays = provenance["continuation_replays"]
    require(
        len(replays) == len(REFRESHING)
        and {row["arm"] for row in replays} == REFRESHING
        and all(
            row["run_id"] == f"task025-v1-seed-260-{row['arm']}"
            and row["cut_step"] == 40
            and row["recorded_exact_replay"] is True
            for row in replays
        ),
        "incorrect designated replay receipt inventory",
    )
    return {
        "status": "PASS",
        "planned_runs": len(PLANNED),
        "validation_observations": len(points),
        "paired_comparisons": len(pairs),
        "recorded_exact_warm_replays": len(SEEDS),
        "recorded_exact_continuation_replays": len(replays),
        "dynamic_repro_rank_changes": ranks[DYNAMIC]["rank_changes"],
        "dynamic_repro_selected_state_resets": ranks[DYNAMIC]["resets"],
        "scientific_advancement": decision,
        "public_provenance_sha256": PROVENANCE_SHA256,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence-dir", type=Path, default=REPO_EVIDENCE)
    args = parser.parse_args()
    try:
        result = audit_public(args.evidence_dir)
    except (OSError, ValueError, TypeError, KeyError, csv.Error) as exc:
        parser.exit(1, f"Public evidence audit failed: {exc}\n")
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
