"""Aggregate signed, paired scores across the frozen crossed-plan hierarchy."""

import json
from collections import Counter, defaultdict
from itertools import combinations, product
from math import log2
from statistics import mean

from .multiplan import CONTROLS, POOLED, REPRO, paired_scores
from .multiseed_report import AMBIGUITY, _describe
from .predictive_report import _complete_mean, _flatten, _measurement_row, _write_csv
from .reproducibility import write_report

BALANCED = "balanced_complete_triplets"
PAIRWISE = "pairwise_valid_matrices"
CELL_COMPLETE = "cell_complete_triplets"
COHORTS = (BALANCED, PAIRWISE, CELL_COMPLETE)
METRICS = (REPRO, "baseline_capture", "advantage")
IDENTITY = (
    "initialization_seed",
    "step",
    "rank",
    "ab_plan",
    "c_plan",
    "triplet",
    "matrix",
)


def _mean_metrics(rows):
    return {metric: _complete_mean([row[metric] for row in rows]) for metric in METRICS}


def _wins(values):
    description = _describe(values)
    return {
        **description,
        "attempted": len(values),
        "invalid_or_excluded": len(values) - description["n"],
        "fraction_positive_among_valid": description["positive"] / description["n"]
        if description["n"]
        else None,
        "fraction_positive_among_attempted": description["positive"] / len(values),
    }


def _index_measurements(raw):
    design = raw["design"]
    pairs = design["training_seeds"]
    seeds = {pair["initialization"]: pair["shuffle"] for pair in pairs}
    settings = [tuple(pair) for pair in design["checkpoint_rank_pairs"]]
    grid = list(product(design["ab_plans"], design["c_plans"]))
    if len(grid) != 9 or len(set(grid)) != 9:
        raise ValueError("expected nine unique crossed plan cells")
    by_setting = defaultdict(lambda: defaultdict(dict))
    for row in raw["measurements"]:
        seed, step, rank, ab, c, triplet, matrix = (row[key] for key in IDENTITY)
        if row["shuffle_seed"] != seeds.get(seed):
            raise ValueError("unexpected training seed identity")
        group = by_setting[step, rank][seed, ab, c, triplet]
        if matrix in group:
            raise ValueError("duplicate crossed matrix observation")
        group[matrix] = row
    expected = set(
        product(seeds, design["ab_plans"], design["c_plans"], design["triplet_ids"])
    )
    matrices = design["matrices"]
    if set(by_setting) != set(settings) or any(
        set(index) != expected
        or any(group.keys() != matrices.keys() for group in index.values())
        for index in by_setting.values()
    ):
        raise ValueError("incomplete or unexpected crossed matrix observations")
    return by_setting, grid


def _triplet(record, rows, baseline, matrix_count):
    valid = []
    failures = Counter()
    for row in rows.values():
        captures, advantage, reasons = paired_scores(row, baseline)
        failures.update(reasons)
        if advantage is not None:
            valid.append(
                {
                    REPRO: captures[REPRO],
                    "baseline_capture": captures[baseline],
                    "advantage": advantage,
                }
            )
        if baseline == POOLED and (
            advantage != row["advantage"] or reasons != row["invalid_reasons"]
        ):
            raise ValueError("paired scores differ from the recorded pooled comparison")
    return {
        **record,
        "attempted_matrices": matrix_count,
        "valid_matrices": len(valid),
        "invalid_matrices": matrix_count - len(valid),
        "cell_complete": len(valid) == matrix_count,
        "failure_reasons": dict(sorted(failures.items())),
        **_mean_metrics(valid),
    }


def _extremes(cells):
    valid = [cell for cell in cells if cell["advantage"] is not None]
    return {
        label: pick(valid, key=lambda cell: cell["advantage"], default=None)
        for label, pick in (("worst_cell", min), ("best_cell", max))
    }


def _cohort(name, triplets, grid, pairs, triplet_ids, balanced, minimum):
    pairwise = name == PAIRWISE
    cell_rows, seed_rows, triplet_rows, index_rows = [], [], [], []
    for pair in pairs:
        seed = pair["initialization"]
        seed_id = {"initialization_seed": seed, "shuffle_seed": pair["shuffle"]}
        seed_rows_start = len(cell_rows)
        seed_triplets_start = len(triplet_rows)
        for ab, c in grid:
            candidates = [triplets[seed, ab, c, triplet] for triplet in triplet_ids]
            included = [
                item
                for item in candidates
                if (item["valid_matrices"] > 0 if pairwise else item["cell_complete"])
                and (name != BALANCED or item["triplet"] in balanced[seed])
            ]
            included_ids = [item["triplet"] for item in included]
            for item in candidates:
                use = item["triplet"] in included_ids
                triplet_rows.append(
                    {
                        **item,
                        "cohort": name,
                        "included": use,
                        **{metric: item[metric] if use else None for metric in METRICS},
                    }
                )
            cell_rows.append(
                {
                    **seed_id,
                    "cohort": name,
                    "ab_plan": ab,
                    "c_plan": c,
                    "attempted_triplets": len(candidates),
                    "cell_complete_triplets": sum(
                        item["cell_complete"] for item in candidates
                    ),
                    "cell_incomplete_triplets": sum(
                        not item["cell_complete"] for item in candidates
                    ),
                    "attempted_matrices": sum(
                        item["attempted_matrices"] for item in candidates
                    ),
                    "valid_matrices": sum(
                        item["valid_matrices"] for item in candidates
                    ),
                    "invalid_matrices": sum(
                        item["invalid_matrices"] for item in candidates
                    ),
                    "included_triplet_ids": included_ids,
                    "included_triplets": len(included),
                    "triplet_wins": _wins(
                        [
                            item["advantage"]
                            if item["triplet"] in included_ids
                            else None
                            for item in candidates
                        ]
                    ),
                    **_mean_metrics(included),
                }
            )
        cells = cell_rows[seed_rows_start:]
        seed_triplets = triplet_rows[seed_triplets_start:]
        by_index = defaultdict(list)
        for item in seed_triplets:
            by_index[item["triplet"]].append(item)
        matched_indices = [
            {**seed_id, "cohort": name, "triplet": index, **_mean_metrics(items)}
            for index, items in sorted(by_index.items())
        ]
        index_rows.extend(matched_indices)
        seed_rows.append(
            {
                **seed_id,
                "cohort": name,
                "balanced_triplet_ids": sorted(balanced[seed]),
                "complete_triplets": len(balanced[seed]),
                "incomplete_triplets": len(triplet_ids) - len(balanced[seed]),
                "limited_complete_cohort": len(balanced[seed]) < minimum,
                "cell_wins": _wins([cell["advantage"] for cell in cells]),
                "cell_triplet_wins": _wins(
                    [item["advantage"] for item in seed_triplets]
                ),
                "matched_index_wins": _wins(
                    [item["advantage"] for item in matched_indices]
                ),
                **_mean_metrics(cells),
            }
        )
    return (
        {
            "cohort": name,
            "cells": cell_rows,
            "seeds": seed_rows,
            "across_seeds": {
                "seed_advantage_distribution": _describe(
                    [row["advantage"] for row in seed_rows]
                ),
                "cell_wins": _wins([cell["advantage"] for cell in cell_rows]),
                "cell_triplet_wins": _wins(
                    [item["advantage"] for item in triplet_rows]
                ),
                "matched_index_wins": _wins([item["advantage"] for item in index_rows]),
                **_extremes(cell_rows),
                **_mean_metrics(seed_rows),
            },
        },
        triplet_rows,
        index_rows,
    )


def _sensitivity(cells, seeds, ab_plans, c_plans):
    records = []
    for seed in seeds:
        seed_id = seed["initialization_seed"]
        advantage = {
            (row["ab_plan"], row["c_plan"]): row["advantage"]
            for row in cells
            if row["initialization_seed"] == seed_id
        }
        axis_records = {}
        for axis, varying, fixed in (
            ("selection", ab_plans, c_plans),
            ("evaluation", c_plans, ab_plans),
        ):
            matched = {
                fixed_plan: {
                    plan: advantage[plan, fixed_plan]
                    if axis == "selection"
                    else advantage[fixed_plan, plan]
                    for plan in varying
                }
                for fixed_plan in fixed
            }
            contrasts = []
            for fixed_plan, values in matched.items():
                valid = [value for value in values.values() if value is not None]
                contrasts.append(
                    {
                        "fixed_plan": fixed_plan,
                        "advantages": values,
                        "range": max(valid) - min(valid)
                        if len(valid) == len(varying)
                        else None,
                        "sign_change": min(valid) < 0 < max(valid)
                        if len(valid) == len(varying)
                        else None,
                        "pairwise_contrasts": [
                            {
                                "from": left,
                                "to": right,
                                "difference": values[right] - values[left]
                                if values[left] is not None
                                and values[right] is not None
                                else None,
                            }
                            for left, right in combinations(varying, 2)
                        ],
                    }
                )
            margins = {
                plan: _complete_mean([values[plan] for values in matched.values()])
                for plan in varying
            }
            axis_records[axis] = {
                "fixed_plan_comparisons": contrasts,
                "marginal_contrasts": {
                    plan: value - seed["advantage"]
                    if value is not None and seed["advantage"] is not None
                    else None
                    for plan, value in margins.items()
                },
            }
        values = sorted(value for value in advantage.values() if value is not None)
        positive = [value for value in values if value > 0]
        records.append(
            {
                "initialization_seed": seed_id,
                **axis_records,
                "top_three_share_of_positive_advantage": sum(positive[-3:])
                / sum(positive)
                if positive
                else None,
                "mean_without_best_cell": mean(values[:-1])
                if len(values) == len(advantage)
                else None,
            }
        )
    return records


def _failure_rows(index, baseline):
    unit_rows = {
        "crossed_matrix_rows": defaultdict(Counter),
        "unique_ab_selections": defaultdict(Counter),
    }
    for (seed, ab, c, _), rows in index.items():
        crossed = unit_rows["crossed_matrix_rows"][seed, ab, c]
        unique = unit_rows["unique_ab_selections"][seed, ab, None]
        for status in ("valid", "invalid"):
            crossed.setdefault(status, 0)
        if c == "C1":
            for method in (REPRO, baseline):
                unique.setdefault(f"{method}:any_cutoff_tie", 0)
        for row in rows.values():
            crossed["attempted"] += 1
            _, advantage, reasons = paired_scores(row, baseline)
            crossed["valid" if advantage is not None else "invalid"] += 1
            for reason in reasons:
                crossed[reason] += 1
            # Each A/B selection is reused for every C. Count it once here.
            if c == "C1":
                unique["attempted"] += 1
                for method in (REPRO, baseline):
                    status = row["methods"][method]["selection_status"]
                    unique[f"{method}:{status}"] += 1
                    if status in AMBIGUITY:
                        unique[f"{method}:any_cutoff_tie"] += 1
    return [
        {
            "unit": unit,
            "initialization_seed": seed,
            "ab_plan": ab,
            "c_plan": c,
            "status": status,
            "count": count,
            "attempted": counts["attempted"],
            "fraction": count / counts["attempted"],
        }
        for unit, mapping in unit_rows.items()
        for (seed, ab, c), counts in mapping.items()
        for status, count in sorted(counts.items())
    ]


def summarize(raw, minimum):
    by_setting, grid = _index_measurements(raw)
    design = raw["design"]
    pair_specs = design["training_seeds"]
    triplet_ids = design["triplet_ids"]
    matrix_count = len(design["matrices"])
    comparisons, all_triplets, all_indices, failure_rows = [], [], [], []
    baselines = (POOLED, *CONTROLS) if raw["phase"] == "secondary" else (POOLED,)
    for (step, rank), index in by_setting.items():
        for baseline in baselines:
            setting = {"step": step, "rank": rank, "baseline": baseline}
            triplets = {
                (seed, ab, c, triplet): _triplet(
                    {
                        "initialization_seed": seed,
                        "ab_plan": ab,
                        "c_plan": c,
                        "triplet": triplet,
                    },
                    rows,
                    baseline,
                    matrix_count,
                )
                for (seed, ab, c, triplet), rows in index.items()
            }
            balanced = {
                pair["initialization"]: {
                    triplet
                    for triplet in triplet_ids
                    if all(
                        triplets[pair["initialization"], ab, c, triplet][
                            "cell_complete"
                        ]
                        for ab, c in grid
                    )
                }
                for pair in pair_specs
            }
            cohort_reports = {}
            for cohort in COHORTS:
                report, items, matched = _cohort(
                    cohort, triplets, grid, pair_specs, triplet_ids, balanced, minimum
                )
                cohort_reports[cohort] = report
                all_triplets.extend({**setting, **item} for item in items)
                all_indices.extend({**setting, **item} for item in matched)
            primary = cohort_reports[BALANCED]
            comparisons.append(
                {
                    **setting,
                    "cohorts": cohort_reports,
                    "plan_sensitivity": _sensitivity(
                        primary["cells"],
                        primary["seeds"],
                        design["ab_plans"],
                        design["c_plans"],
                    ),
                }
            )
            failure_rows.extend(
                {**setting, **row} for row in _failure_rows(index, baseline)
            )
    return (
        {
            "schema_version": 1,
            "study": raw["study"],
            "split": raw["split"],
            "phase": raw["phase"],
            "frozen_sha256": raw["frozen_sha256"],
            "primary": raw["primary"],
            "cohort_labels": {
                BALANCED: "All matrices valid in all nine cells at the same triplet index within each seed.",
                PAIRWISE: "All pairwise-valid matrices, including partial cell triplets, with nested weighting.",
                CELL_COMPLETE: "All matrices valid within a cell triplet, allowing index sets to differ across cells.",
            },
            "comparisons": comparisons,
            "failures": failure_rows,
        },
        all_triplets,
        all_indices,
    )


def _secondary_diagnostics(raw, summary):
    by_setting, grid = _index_measurements(raw)
    design = raw["design"]
    matrices = design["matrices"]
    groups = defaultdict(list)
    for name, record in matrices.items():
        groups["family", record["family"]].append(name)
        groups["layer", record["layer"]].append(name)

    breakdowns, ab_diagnostics = [], []
    for record in summary["comparisons"]:
        if record["baseline"] != POOLED:
            continue
        step, rank = record["step"], record["rank"]
        index = by_setting[step, rank]
        seed_rows = record["cohorts"][BALANCED]["seeds"]
        for (group, label), names in groups.items():
            by_seed = []
            for seed_row in seed_rows:
                seed = seed_row["initialization_seed"]
                cohort = seed_row["balanced_triplet_ids"]
                cells = [
                    {
                        "ab_plan": ab,
                        "c_plan": c,
                        "advantage": _complete_mean(
                            [
                                mean(
                                    index[seed, ab, c, triplet][name]["advantage"]
                                    for name in names
                                )
                                for triplet in cohort
                            ]
                        ),
                    }
                    for ab, c in grid
                ]
                by_seed.append(
                    {
                        "initialization_seed": seed,
                        "cells": cells,
                        "advantage": _complete_mean(
                            [cell["advantage"] for cell in cells]
                        ),
                    }
                )
            breakdowns.append(
                {
                    "step": step,
                    "rank": rank,
                    "group": group,
                    "label": label,
                    "matrices": names,
                    "seeds": by_seed,
                    "advantage": _complete_mean(
                        [seed["advantage"] for seed in by_seed]
                    ),
                }
            )
        if rank == design["checkpoint_rank_pairs"][0][1]:
            for seed_row in seed_rows:
                seed = seed_row["initialization_seed"]
                selected = [
                    row
                    for (s, _, c, _), group in index.items()
                    if s == seed and c == design["c_plans"][0]
                    for row in group.values()
                ]
                alignment = [row["selection"]["alignment"] for row in selected]
                norms = [
                    [row["gradients"][role]["frobenius_norm"] for role in ("a", "b")]
                    for row in selected
                ]
                ab_diagnostics.append(
                    {
                        "step": step,
                        "initialization_seed": seed,
                        "attempted_ab_matrix_pairs": len(selected),
                        "alignment": _describe(
                            [
                                item["normalized_overlap"] if item else None
                                for item in alignment
                            ]
                        ),
                        "norm_imbalance_log2": _describe(
                            [
                                log2(max(pair)) - log2(min(pair))
                                if all(
                                    value is not None and value > 0 for value in pair
                                )
                                else None
                                for pair in norms
                            ]
                        ),
                    }
                )
    return {"layer_and_family": breakdowns, "ab_diagnostics": ab_diagnostics}


def _primary_repeat(primary, secondary):
    step, rank = secondary["primary"]["step"], secondary["primary"]["rank"]

    def indexed(raw):
        return {
            tuple(row[key] for key in IDENTITY): row
            for row in raw["measurements"]
            if (row["step"], row["rank"]) == (step, rank)
        }

    original, repeat = indexed(primary), indexed(secondary)
    if (
        original.keys() != repeat.keys()
        or not original
        or primary["frozen_sha256"] != secondary["frozen_sha256"]
    ):
        raise ValueError(
            "secondary step/rank repeat differs from the frozen primary observations"
        )
    differences = []
    status_mismatches = 0
    for key, row in original.items():
        again = repeat[key]
        status_mismatches += row["invalid_reasons"] != again["invalid_reasons"]
        for method in (REPRO, POOLED):
            first = row["methods"][method]["energy"]["c"]
            second = again["methods"][method]["energy"]["c"]
            if first is not None and second is not None:
                differences.append(abs(first - second))
            elif first != second:
                status_mismatches += 1
    return {
        "rows": len(original),
        "pair_status_or_score_availability_mismatches": status_mismatches,
        "max_absolute_capture_difference": max(differences, default=None),
    }


def write_results(directory, raw, protocol):
    summary, triplets, matched = summarize(
        raw, protocol["invalid_cases"]["minimum_complete_triplets"]
    )
    if raw["phase"] == "secondary":
        primary_path = directory.parent / "primary/raw_measurements.json"
        summary["secondary_diagnostics"] = _secondary_diagnostics(raw, summary)
        summary["secondary_diagnostics"]["primary_repeat"] = _primary_repeat(
            json.loads(primary_path.read_bytes()), raw
        )
    write_report(directory / "raw_measurements.json", raw)
    write_report(directory / "summary.json", summary)
    write_report(
        directory / "triplets.json",
        {"schema_version": 1, "cell_triplets": triplets, "matched_indices": matched},
    )
    _write_csv(
        directory / "raw_measurements.csv",
        [_measurement_row(row) for row in raw["measurements"]],
    )
    for name, rows in (
        ("triplets", triplets),
        ("matched_indices", matched),
        ("failures", summary["failures"]),
    ):
        _write_csv(directory / f"{name}.csv", [_flatten("", row) for row in rows])
    for name in ("cells", "seeds"):
        _write_csv(
            directory / f"{name}.csv",
            [
                _flatten(
                    "",
                    {
                        "step": record["step"],
                        "rank": record["rank"],
                        "baseline": record["baseline"],
                        **row,
                    },
                )
                for record in summary["comparisons"]
                for cohort in record["cohorts"].values()
                for row in cohort[name]
            ],
        )
    _write_csv(
        directory / "contrasts.csv",
        [
            _flatten(
                "",
                {
                    **{key: record[key] for key in ("step", "rank", "baseline")},
                    "cohort": BALANCED,
                    "initialization_seed": axes["initialization_seed"],
                    "axis": axis,
                    "fixed_plan": comparison["fixed_plan"],
                    "fixed_plan_range": comparison["range"],
                    "fixed_plan_sign_change": comparison["sign_change"],
                    **contrast,
                },
            )
            for record in summary["comparisons"]
            for axes in record["plan_sensitivity"]
            for axis in ("selection", "evaluation")
            for comparison in axes[axis]["fixed_plan_comparisons"]
            for contrast in comparison["pairwise_contrasts"]
        ],
    )
    if raw["phase"] == "primary":
        from .multiplan_plots import write_plots

        write_plots(
            directory / "plots",
            summary["comparisons"][0],
            raw["design"],
            summary["failures"],
        )
