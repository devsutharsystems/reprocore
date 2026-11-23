"""Descriptive summaries for matched observations nested within training seeds."""

from collections import Counter
from math import isfinite
from pathlib import Path
from statistics import mean

from .pilot_report import distribution
from .predictive_report import _flatten, _measurement_row, _write_csv

REPRO = "reproducibility"
BASELINES = ("energy_pooled", "energy_average", "energy_a", "random")
AMBIGUITY = {"candidate_cutoff_tie", "principal_cutoff_tie", "energy_cutoff_tie"}


def _describe(values) -> dict:
    valid = [value for value in values if value is not None]
    return {
        **distribution(valid),
        "min": min(valid, default=None),
        "max": max(valid, default=None),
        "positive": sum(value > 0 for value in valid),
        "negative": sum(value < 0 for value in valid),
        "zero": valid.count(0),
    }


def _status(row: dict, method: str) -> str:
    return row.get("methods", {}).get(method, {}).get("selection_status", "missing")


def _score(row: dict, method: str) -> float | None:
    score = row.get("methods", {}).get(method, {}).get("energy", {}).get("c")
    if (
        _status(row, method) == "ok"
        and type(score) in (int, float)
        and isfinite(score)
        and 0 <= score <= 1
    ):
        return score
    return None


def _matched_triplets(by_triplet: dict, matrices: list[str], baseline: str) -> dict:
    triplets = []
    statuses = {method: Counter() for method in (REPRO, baseline)}
    candidate_ties = valid_pairs = missing_rows = 0
    for triplet_id, measurements in by_triplet.items():
        scores = []
        for matrix in matrices:
            row = measurements.get(matrix)
            if row is None:
                missing_rows += 1
                continue
            for method, counts in statuses.items():
                counts[_status(row, method)] += 1
            candidate_ties += any(
                row.get("selection", {}).get(role, {}).get("near_tied_cutoff") is True
                for role in ("a", "b")
            )
            repro, control = _score(row, REPRO), _score(row, baseline)
            if repro is not None and control is not None:
                scores.append((repro, control))

        valid_pairs += len(scores)
        complete = len(scores) == len(matrices)
        triplets.append(
            {
                "triplet": triplet_id,
                "matched_matrices": len(scores),
                REPRO: mean(r for r, _ in scores) if complete else None,
                "baseline_capture": mean(c for _, c in scores) if complete else None,
                "difference": mean(r - c for r, c in scores) if complete else None,
            }
        )

    expected = len(matrices) * len(triplets)
    recorded = expected - missing_rows
    differences = _describe(t["difference"] for t in triplets)
    return {
        "matrix_observations": expected,
        "recorded_matrix_observations": recorded,
        "valid_matrix_pairs": valid_pairs,
        "invalid_matrix_pairs": expected - valid_pairs,
        "missing_matrix_observations": missing_rows,
        "valid_triplets": differences["n"],
        "invalid_triplets": len(triplets) - differences["n"],
        "ambiguity": {
            method: {
                "count": (count := sum(counts[status] for status in AMBIGUITY)),
                "rate": count / recorded if recorded else None,
                "selection_status_counts": dict(sorted(counts.items())),
            }
            for method, counts in statuses.items()
        },
        "candidate_ab_cutoff_ties": candidate_ties,
        "candidate_ab_cutoff_tie_rate": candidate_ties / recorded if recorded else None,
        "difference": differences,
        REPRO: _describe(t[REPRO] for t in triplets),
        "baseline_capture": _describe(t["baseline_capture"] for t in triplets),
        "triplets": triplets,
    }


def summarize(raw: dict, *, include_projection_groups: bool = False) -> dict:
    """Use a fixed design so missing rows cannot shrink eligible matrix sets."""
    design = raw["design"]
    steps, ranks = design["checkpoint_steps"], design["ranks"]
    plan = design["triplet_indices"]
    matrices = design["matrices"]
    seeds = {
        pair["initialization"]: pair["shuffle"] for pair in design["training_seeds"]
    }
    groups = {"all": list(matrices)}
    for matrix, labels in matrices.items():
        for group in (labels["family"], f"layer_{labels['layer']}"):
            groups.setdefault(group, []).append(matrix)
        if include_projection_groups:
            groups.setdefault(labels["projection"], []).append(matrix)

    conditions = {
        (seed, step, rank): {triplet["triplet"]: {} for triplet in plan}
        for seed in seeds
        for step in steps
        for rank in ranks
    }
    indices = {triplet["triplet"]: triplet["indices"] for triplet in plan}
    for row in raw["measurements"]:
        seed, step, rank, triplet, matrix = (
            row[key]
            for key in ("initialization_seed", "step", "rank", "triplet", "matrix")
        )
        if (
            (seed, step, rank) not in conditions
            or triplet not in indices
            or matrix not in matrices
            or row["shuffle_seed"] != seeds[seed]
            or row["indices"] != indices[triplet]
        ):
            raise ValueError(
                "measurement does not match the frozen experimental design"
            )
        matched = conditions[seed, step, rank][triplet]
        if matrix in matched:
            raise ValueError("duplicate matrix measurement in the frozen design")
        matched[matrix] = row

    summaries = {
        (seed, step, rank, group, baseline): {
            "initialization_seed": seed,
            "shuffle_seed": seeds[seed],
            "step": step,
            "rank": rank,
            "matrix_group": group,
            "baseline": baseline,
            **_matched_triplets(by_triplet, group_matrices, baseline),
        }
        for (seed, step, rank), by_triplet in conditions.items()
        for group, group_matrices in groups.items()
        for baseline in BASELINES
    }
    primary = design["primary"]
    primary_seeds = [
        summaries[seed, primary["step"], primary["rank"], "all", primary["methods"][1]]
        for seed in seeds
    ]
    changes = []
    early, late = steps
    for seed, shuffle in seeds.items():
        for rank in ranks:
            for group in groups:
                for baseline in BASELINES:
                    a = summaries[seed, early, rank, group, baseline]["triplets"]
                    b = summaries[seed, late, rank, group, baseline]["triplets"]
                    triplet_changes = [
                        {
                            "triplet": left["triplet"],
                            "difference_change": right["difference"]
                            - left["difference"]
                            if left["difference"] is not None
                            and right["difference"] is not None
                            else None,
                        }
                        for left, right in zip(a, b, strict=True)
                    ]
                    stats = _describe(t["difference_change"] for t in triplet_changes)
                    changes.append(
                        {
                            "initialization_seed": seed,
                            "shuffle_seed": shuffle,
                            "from_step": early,
                            "to_step": late,
                            "rank": rank,
                            "matrix_group": group,
                            "baseline": baseline,
                            "valid_matched_triplets": stats["n"],
                            "invalid_matched_triplets": len(triplet_changes)
                            - stats["n"],
                            "difference_change": stats,
                            "triplets": triplet_changes,
                        }
                    )

    return {
        "schema_version": 1,
        "study": raw["study"],
        "interpretation": raw["interpretation"],
        "phase": raw["phase"],
        "dataset_split": raw["dataset_split"],
        "corpus_fingerprint": raw["corpus_fingerprint"],
        "protocol_sha256": raw["protocol_sha256"],
        "sampling_plan_sha256": raw["sampling_plan_sha256"],
        "primary": primary,
        "independent_unit": "training_seed",
        "independent_training_seeds_planned": len(seeds),
        "primary_across_seeds": _describe(
            row["difference"]["mean"] for row in primary_seeds
        ),
        "primary_by_seed": primary_seeds,
        "seed_summaries": list(summaries.values()),
        "checkpoint_changes": changes,
    }


def write_tables(output_dir: Path, raw: dict, summary: dict) -> None:
    _write_csv(
        output_dir / "raw_measurements.csv",
        [_measurement_row(row) for row in raw["measurements"]],
    )
    for key in ("primary_by_seed", "seed_summaries", "checkpoint_changes"):
        rows = summary[key]
        _write_csv(
            output_dir / f"{key}.csv",
            [
                _flatten("", {k: v for k, v in row.items() if k != "triplets"})
                for row in rows
            ],
        )
    _write_csv(
        output_dir / "primary_across_seeds.csv", [summary["primary_across_seeds"]]
    )
    _write_csv(
        output_dir / "primary_triplets.csv",
        [
            {
                "initialization_seed": seed["initialization_seed"],
                "shuffle_seed": seed["shuffle_seed"],
                **triplet,
            }
            for seed in summary["primary_by_seed"]
            for triplet in seed["triplets"]
        ],
    )
