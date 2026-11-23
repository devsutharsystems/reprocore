"""Report paired test-gradient results using training seeds as independent units."""

from collections import Counter
from pathlib import Path
from statistics import mean

from reprocore.data.wikitext import sha256_file

from .multiseed_report import (
    AMBIGUITY,
    BASELINES,
    REPRO,
    _describe,
    _score,
    _status,
    summarize,
    write_tables,
)
from .predictive_report import _flatten, _write_csv
from .reproducibility import write_report

METHODS = (REPRO, *BASELINES)
RANK_FAILURES = {
    "insufficient_candidate_rank",
    "insufficient_energy_rank",
    "unresolved_principal_alignment",
}


def _all_seed_statistics(values) -> dict:
    stats = _describe(values)
    if any(value is None for value in values):
        # Preserve signs and availability without presenting a partial seed cohort as primary.
        stats.update(
            dict.fromkeys(("mean", "sd", "median", "q10", "q90", "min", "max"))
        )
    return stats


def _matrix_counts(by_triplet, methods, expected_count):
    statuses = {method: Counter() for method in methods}
    valid = Counter()
    gradient_c = Counter()
    for matrices in by_triplet.values():
        for row in matrices:
            gradient_c[
                row.get("gradients", {}).get("c", {}).get("status", "missing")
            ] += 1
            for method, counts in statuses.items():
                counts[_status(row, method)] += 1
                valid[method] += _score(row, method) is not None
    recorded = sum(map(len, by_triplet.values()))
    if recorded != expected_count:
        gradient_c["missing_matrix"] += expected_count - recorded
    return {
        "evaluation_gradient_status_counts": dict(sorted(gradient_c.items())),
        "methods": {
            method: {
                "valid_matrix_scores": valid[method],
                "invalid_matrix_scores": expected_count - valid[method],
                "cutoff_failure_count": sum(counts[status] for status in AMBIGUITY),
                "numerical_rank_failure_count": sum(
                    counts[status] for status in RANK_FAILURES
                ),
                "selection_status_counts": dict(sorted(counts.items())),
            }
            for method, counts in statuses.items()
        },
    }


def _capture_by_seed(rows, triplet_ids, matrix_count):
    by_triplet = {triplet: [] for triplet in triplet_ids}
    for row in rows:
        by_triplet[row["triplet"]].append(row)
    triplets = []
    for triplet_id, matrices in by_triplet.items():
        if len(matrices) != matrix_count:
            continue
        scores = {
            method: [_score(row, method) for row in matrices] for method in METHODS
        }
        if all(None not in values for values in scores.values()):
            triplets.append(
                {"triplet": triplet_id, **{m: mean(v) for m, v in scores.items()}}
            )
    return {
        "attempted_triplets": len(by_triplet),
        "complete_all_method_triplets": len(triplets),
        "incomplete_all_method_triplets": len(by_triplet) - len(triplets),
        **_matrix_counts(by_triplet, METHODS, matrix_count * len(by_triplet)),
        "joint_cohort_capture": {
            method: _describe([triplet[method] for triplet in triplets])
            for method in METHODS
        },
        "triplets": triplets,
    }


def _matched_condition_change(first, second):
    triplets = [
        {
            "triplet": left["triplet"],
            "first": left["difference"],
            "second": right["difference"],
        }
        for left, right in zip(first["triplets"], second["triplets"], strict=True)
        if left["difference"] is not None and right["difference"] is not None
    ]
    return {
        "initialization_seed": first["initialization_seed"],
        "matched_triplets": len(triplets),
        "first": _describe([row["first"] for row in triplets]),
        "second": _describe([row["second"] for row in triplets]),
        "second_minus_first": _describe(
            [row["second"] - row["first"] for row in triplets]
        ),
        "triplets": triplets,
    }


def summarize_test(raw: dict, historical: dict) -> dict:
    summary = summarize(raw, include_projection_groups=True)
    summary["role_splits"] = raw["role_splits"]
    summary["task008_historical"] = historical
    design = raw["design"]
    pairs = design["training_seeds"]
    steps, ranks = design["checkpoint_steps"], design["ranks"]
    primary = design["primary"]
    triplet_ids = [triplet["triplet"] for triplet in design["triplet_indices"]]
    matrix_count = len(design["matrices"])
    records = {}
    for row in raw["measurements"]:
        records.setdefault(
            (row["initialization_seed"], row["step"], row["rank"]), []
        ).append(row)

    primary_seeds = summary["primary_by_seed"]
    summary["primary_across_seeds"] = _all_seed_statistics(
        [row["difference"]["mean"] for row in primary_seeds]
    )
    summary["primary_across_seeds"]["unavailable_seeds"] = sum(
        row["valid_triplets"] == 0 for row in primary_seeds
    )
    for row in primary_seeds:
        seed = row["initialization_seed"]
        measurements = records.get((seed, primary["step"], primary["rank"]), [])
        differences = [
            a - b
            for measurement in measurements
            if (a := _score(measurement, REPRO)) is not None
            and (b := _score(measurement, BASELINES[0])) is not None
        ]
        by_triplet = {triplet: [] for triplet in triplet_ids}
        for measurement in measurements:
            by_triplet[measurement["triplet"]].append(measurement)
        row.update(
            attempted_triplets=len(triplet_ids),
            complete_triplets=row["valid_triplets"],
            incomplete_triplets=row["invalid_triplets"],
            matrix_difference_signs={
                "positive": sum(value > 0 for value in differences),
                "negative": sum(value < 0 for value in differences),
                "zero": differences.count(0),
            },
            **_matrix_counts(
                by_triplet, (REPRO, BASELINES[0]), matrix_count * len(triplet_ids)
            ),
        )

    capture_conditions = []
    for step in steps:
        for rank in ranks:
            by_seed = [
                {
                    "initialization_seed": pair["initialization"],
                    "shuffle_seed": pair["shuffle"],
                    **_capture_by_seed(
                        records.get((pair["initialization"], step, rank), []),
                        triplet_ids,
                        matrix_count,
                    ),
                }
                for pair in pairs
            ]
            capture_conditions.append(
                {
                    "step": step,
                    "rank": rank,
                    "cohort": "All methods and all matrices valid in the same triplet",
                    "by_seed": by_seed,
                    "across_seeds": {
                        method: _all_seed_statistics(
                            [
                                row["joint_cohort_capture"][method]["mean"]
                                for row in by_seed
                            ]
                        )
                        for method in METHODS
                    },
                }
            )
    summary["method_capture_by_condition"] = capture_conditions

    all_matrix_pooled = {
        (row["initialization_seed"], row["step"], row["rank"]): row
        for row in summary["seed_summaries"]
        if row["matrix_group"] == "all" and row["baseline"] == BASELINES[0]
    }
    early, late = steps
    low, high = ranks
    summary["matched_pooled_condition_changes"] = [
        {
            "comparison": comparison,
            "fixed_value": fixed,
            "first": conditions[0],
            "second": conditions[1],
            "by_seed": [
                _matched_condition_change(
                    *(
                        all_matrix_pooled[pair["initialization"], *case]
                        for case in conditions
                    )
                )
                for pair in pairs
            ],
        }
        for comparison, fixed, conditions in (
            *[("checkpoint", rank, ((early, rank), (late, rank))) for rank in ranks],
            *[("rank", step, ((step, low), (step, high))) for step in steps],
        )
    ]
    return summary


def write_results(directory: Path, raw: dict, historical: dict) -> None:
    """Index the immutable JSON measurement shards and export complete summaries."""
    shards = [
        directory / f"raw_seed-{pair['initialization']}_step-{step}.json"
        for pair in raw["design"]["training_seeds"]
        for step in raw["design"]["checkpoint_steps"]
    ]
    write_report(
        directory / "raw_measurements.json",
        {
            **{key: value for key, value in raw.items() if key != "measurements"},
            "measurement_count": len(raw["measurements"]),
            "measurement_shards": [
                {"file": path.name, "sha256": sha256_file(path)} for path in shards
            ],
        },
    )
    summary = summarize_test(raw, historical)
    write_report(directory / "summary.json", summary)
    write_tables(directory, raw, summary)
    _write_csv(
        directory / "paired_triplets.csv",
        [
            {
                **{
                    key: condition[key]
                    for key in (
                        "initialization_seed",
                        "shuffle_seed",
                        "step",
                        "rank",
                        "matrix_group",
                        "baseline",
                    )
                },
                **triplet,
            }
            for condition in summary["seed_summaries"]
            for triplet in condition["triplets"]
        ],
    )
    _write_csv(
        directory / "method_capture.csv",
        [
            _flatten(
                "",
                {
                    "step": condition["step"],
                    "rank": condition["rank"],
                    "method": method,
                    "across_seeds": condition["across_seeds"][method],
                    "by_seed": {
                        str(row["initialization_seed"]): row["joint_cohort_capture"][
                            method
                        ]
                        for row in condition["by_seed"]
                    },
                },
            )
            for condition in summary["method_capture_by_condition"]
            for method in METHODS
        ],
    )

    from .heldout_plots import plot_results

    plot_results(directory / "plots", summary)
