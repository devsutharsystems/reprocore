"""Summarize matched predictions with triplet-level descriptive statistics."""

import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

from .pilot_report import distribution

PRIMARY = ("reproducibility", "energy_average")
POOLED = ("reproducibility", "energy_pooled")
POOLED_DIFFERENCE = "pooled_paired_difference"
METHOD_LABELS = {
    "reproducibility": "Reproducibility",
    "energy_average": "Energy (avg A/B)",
    "energy_pooled": "Energy (pooled A/B)",
    "energy_a": "Energy (A only)",
    "random": "Random",
}


def _score(row: dict, method: str) -> float | None:
    return row["methods"][method]["energy"]["c"]


def _complete_mean(values: list[float | None]) -> float | None:
    return (
        mean(values) if values and all(value is not None for value in values) else None
    )


def _grouped(rows: list[dict]) -> dict:
    groups = defaultdict(lambda: defaultdict(list))
    for row in rows:
        for group, name in (
            ("overall", "all"),
            ("layer", str(row["layer"])),
            ("projection", row["projection"]),
            ("matrix", row["matrix"]),
        ):
            groups[row["rank"], group, name][row["triplet"]].append(row)
    return groups


def _describe(values: list[float | None]) -> dict:
    return distribution([value for value in values if value is not None])


def _signs(values: list[float | None]) -> dict:
    return {
        "positive": sum(value is not None and value > 0 for value in values),
        "negative": sum(value is not None and value < 0 for value in values),
        "zero": values.count(0),
    }


def _summarize_triplets(
    by_triplet: dict, methods: tuple[str, ...], difference_key: str
) -> dict:
    triplets = []
    raw_rows = [row for rows in by_triplet.values() for row in rows]
    for triplet_id, rows in by_triplet.items():
        differences = [row[difference_key] for row in rows]
        matched_count = len(rows) - differences.count(None)
        matched = matched_count == len(rows)
        triplets.append(
            {
                "triplet": triplet_id,
                "matrix_observations": len(rows),
                "matched_matrix_observations": matched_count,
                "paired_difference": _complete_mean(differences),
                **{
                    method: _complete_mean([_score(row, method) for row in rows])
                    if matched
                    else None
                    for method in methods
                },
            }
        )

    differences = [triplet["paired_difference"] for triplet in triplets]
    raw_differences = [row[difference_key] for row in raw_rows]
    stats = _describe(differences)
    return {
        "triplet_count": len(triplets),
        "valid_matched_triplets": stats["n"],
        "invalid_matched_triplets": len(triplets) - stats["n"],
        "matrix_observations": len(raw_rows),
        "valid_matched_matrix_observations": len(raw_rows)
        - raw_differences.count(None),
        "invalid_matched_matrix_observations": raw_differences.count(None),
        "matrix_difference_signs": _signs(raw_differences),
        "triplet_difference_signs": _signs(differences),
        "paired_difference": stats,
        "methods": {
            method: {
                **_describe([triplet[method] for triplet in triplets]),
                "valid_matrix_scores": sum(
                    _score(row, method) is not None for row in raw_rows
                ),
                "invalid_matrix_scores": sum(
                    _score(row, method) is None for row in raw_rows
                ),
            }
            for method in methods
        },
        "triplets": triplets,
    }


def _matched_stages(raw: dict) -> tuple[dict, dict]:
    first_step, second_step = [c["completed_step"] for c in raw["checkpoints"]]
    stages = {first_step: {}, second_step: {}}
    for row in raw["measurements"]:
        key = (row["triplet"], row["rank"], row["matrix"])
        stage = stages[row["step"]]
        if key in stage:
            raise ValueError(f"duplicate matrix observation {key}")
        stage[key] = row
    first, second = stages.values()
    if (
        not first
        or first.keys() != second.keys()
        or any(first[key]["indices"] != second[key]["indices"] for key in first)
    ):
        raise ValueError(
            "checkpoint comparison requires identical nonempty triplet plans and matrices"
        )
    return first, second


def _checkpoint_summary(
    left: dict, right: dict, methods: tuple[str, ...], difference_key: str
) -> dict:
    triplets = []
    for triplet_id, rows in left.items():
        later = {row["matrix"]: row for row in right[triplet_id]}
        pairs = [(row, later[row["matrix"]]) for row in rows]
        differences = [(a[difference_key], b[difference_key]) for a, b in pairs]
        matched = all(a is not None and b is not None for a, b in differences)
        results = {"triplet": triplet_id}
        for method in (*methods, "paired_difference"):
            if method == "paired_difference":
                values = differences
            else:
                values = [(_score(a, method), _score(b, method)) for a, b in pairs]
            valid = matched and all(a is not None and b is not None for a, b in values)
            results[method] = {
                "from": mean(a for a, _ in values) if valid else None,
                "to": mean(b for _, b in values) if valid else None,
                "change": mean(b - a for a, b in values) if valid else None,
            }
        triplets.append(results)

    return {
        "triplet_count": len(triplets),
        "valid_matched_triplets": sum(
            t["paired_difference"]["change"] is not None for t in triplets
        ),
        "metrics": {
            key: {
                metric: _describe([t[key][metric] for t in triplets])
                for metric in ("from", "to", "change")
            }
            for key in (*methods, "paired_difference")
        },
        "triplets": triplets,
    }


def _comparison_tables(
    stages: tuple[tuple[int, dict], tuple[int, dict]],
    methods: tuple[str, ...],
    difference_key: str,
) -> tuple[list[dict], list[dict]]:
    (early, groups_early), (late, groups_late) = stages
    return (
        [
            {
                "step": step,
                "rank": rank,
                "group": group,
                "name": name,
                **_summarize_triplets(triplets, methods, difference_key),
            }
            for step, groups in stages
            for (rank, group, name), triplets in groups.items()
        ],
        [
            {
                "from_step": early,
                "to_step": late,
                "rank": rank,
                "group": group,
                "name": name,
                **_checkpoint_summary(
                    triplets, groups_late[rank, group, name], methods, difference_key
                ),
            }
            for (rank, group, name), triplets in groups_early.items()
        ],
    )


def aggregate(raw: dict) -> dict:
    """Match within observations, then aggregate with one value per triplet."""
    first, second = _matched_stages(raw)
    early, late = [c["completed_step"] for c in raw["checkpoints"]]
    available_methods = next(iter(first.values()))["methods"]
    methods = tuple(method for method in available_methods if method != "energy_pooled")
    stages = (
        (early, _grouped(list(first.values()))),
        (late, _grouped(list(second.values()))),
    )
    by_checkpoint, checkpoint_comparisons = _comparison_tables(
        stages, methods, "paired_difference"
    )
    summary = {
        "schema_version": 1,
        "label": raw["label"],
        "dataset_split": raw["dataset_split"],
        "corpus_fingerprint": raw["corpus_fingerprint"],
        "profile": raw["profile"],
        "statistics": {
            "grouping": "Each triplet contributes one equal-weight mean over the group's fixed "
            "matrix set. Primary summaries require both selection methods for every matrix "
            "in the group for that triplet. Optional methods use that cohort and require "
            "their own complete matrix scores. Raw rows retain all failures and scores.",
            "checkpoint_change": "Later minus earlier, using the same triplet and full "
            "matrix group with both primary methods valid at both steps.",
            "uncertainty": "Sample SD and empirical 10th–90th percentiles across triplets "
            "describe sampled variation. Triplets can reuse articles and all matrices and "
            "checkpoints share a training run. The percentiles are not confidence intervals.",
        },
        "by_checkpoint": by_checkpoint,
        "checkpoint_comparisons": checkpoint_comparisons,
    }
    if "energy_pooled" in available_methods:
        pooled_by_checkpoint, pooled_checkpoint_comparisons = _comparison_tables(
            stages, POOLED, POOLED_DIFFERENCE
        )
        summary.update(
            pooled_by_checkpoint=pooled_by_checkpoint,
            pooled_checkpoint_comparisons=pooled_checkpoint_comparisons,
        )
        summary["statistics"]["pooled_comparison"] = (
            "Descriptive comparison added after reviewing the initial pilot results. "
            "The pooled tables use a separate pairwise cohort requiring reproducibility and "
            "pooled energy scores for the full matrix group. Paired differences are "
            "reproducibility minus pooled energy. Checkpoint changes require both methods "
            "at both steps. The original tables retain their original cohorts."
        )
    return summary


def _flatten(prefix: str, record: dict) -> dict:
    flat = {}
    for key, value in record.items():
        column = f"{prefix}{key}"
        if isinstance(value, dict):
            flat.update(_flatten(f"{column}_", value))
        elif isinstance(value, (list, tuple)):
            flat[column] = json.dumps(value, allow_nan=False)
        else:
            flat[column] = value
    return flat


def _measurement_row(record: dict) -> dict:
    fields = {
        key: value
        for key, value in record.items()
        if key not in ("selection", "methods")
    }
    flat = _flatten("", fields)
    alignment = record["selection"]["alignment"]
    flat.update(
        _flatten(
            "alignment_",
            dict.fromkeys(
                (
                    "cosines",
                    "angles_radians",
                    "squared_overlap",
                    "normalized_overlap",
                    "chordal_distance",
                )
            )
            if alignment is None
            else alignment,
        )
    )
    flat.update(
        _flatten(
            "selection_",
            {
                key: value
                for key, value in record["selection"].items()
                if key != "alignment"
            },
        )
    )
    for method, result in record["methods"].items():
        flat.update(_flatten(f"{method}_", result))
    return flat


def _write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("x", encoding="utf-8", newline="") as stream:
        columns = list(dict.fromkeys(key for row in rows for key in row))
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def write_tables(output_dir: Path, raw: dict, summary: dict) -> None:
    _write_csv(
        output_dir / "raw_measurements.csv",
        [_measurement_row(row) for row in raw["measurements"]],
    )
    for table in (
        "by_checkpoint",
        "checkpoint_comparisons",
        "pooled_by_checkpoint",
        "pooled_checkpoint_comparisons",
    ):
        if table not in summary:
            continue
        rows = [
            _flatten("", {k: v for k, v in row.items() if k != "triplets"})
            for row in summary[table]
        ]
        _write_csv(output_dir / f"{table}.csv", rows)
