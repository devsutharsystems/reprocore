"""Aggregate paired comparisons with triplets nested within training seeds."""

from collections import Counter
from math import hypot, isfinite, log2, sqrt
from pathlib import Path
from statistics import mean

from .multiseed_report import AMBIGUITY, _describe, _score, _status
from .predictive_report import _write_csv
from .reproducibility import write_report
from .sensitivity import METHODS
from .sensitivity_sampling import SELECTIONS

MATCHED = "matched_s8_minus_s9"
ADVANTAGES = tuple(f"{label}_advantage" for label in SELECTIONS)
CAPTURES = tuple(f"{label}_{method}" for label in SELECTIONS for method in METHODS)
COMMON_METRICS = (*CAPTURES, *ADVANTAGES, MATCHED)
OWN_METRICS = tuple(f"{label}_own_cohort_advantage" for label in SELECTIONS)
METRICS = (*COMMON_METRICS, *OWN_METRICS)
DIAGNOSTICS = ("ab_norm_imbalance_log2", "c_to_ab_rms_log2", "ab_normalized_overlap")
SIGNS = ("positive", "negative", "zero")
INSUFFICIENT = {
    "insufficient_candidate_rank",
    "unresolved_principal_alignment",
    "insufficient_energy_rank",
}


def _metric_values(score_rows, keys, complete):
    return {
        key: mean(scores[key] for scores in score_rows) if complete else None
        for key in keys
    }


def _matrix_pair(row):
    scores = {}
    for label in SELECTIONS:
        observation = row.get("protocols", {}).get(label, {})
        for method in METHODS:
            scores[f"{label}_{method}"] = _score(observation, method)
            scores[f"{label}_{method}_status"] = _status(observation, method)
        repro, pooled = (scores[f"{label}_{method}"] for method in METHODS)
        scores[f"{label}_advantage"] = (
            repro - pooled if repro is not None and pooled is not None else None
        )
    s8, s9 = (scores[key] for key in ADVANTAGES)
    scores[MATCHED] = s8 - s9 if s8 is not None and s9 is not None else None
    return scores


def _gradient_diagnostics(row, label):
    observation = row["protocols"][label]
    a, b = (observation["gradients"][role]["frobenius_norm"] for role in ("a", "b"))
    c = row["gradient_c"]["frobenius_norm"]
    alignment = observation["selection"]["alignment"]
    positive_ab = all(
        value is not None and isfinite(value) and value > 0 for value in (a, b)
    )
    return {
        "ab_norm_imbalance_log2": abs(log2(a) - log2(b)) if positive_ab else None,
        "c_to_ab_rms_log2": log2(c) - log2(hypot(a, b)) + 0.5
        if positive_ab and c is not None and isfinite(c) and c > 0
        else None,
        "ab_normalized_overlap": alignment["normalized_overlap"] if alignment else None,
    }


def _triplet(identity, score_rows, raw_rows):
    common = [scores for scores in score_rows if scores[MATCHED] is not None]
    expected = len(score_rows)
    complete = len(common) == expected
    result = {
        **identity,
        "expected_matrices": expected,
        "matched_matrices": len(common),
        **_metric_values(common, COMMON_METRICS, complete),
    }
    for label, advantage, own in zip(SELECTIONS, ADVANTAGES, OWN_METRICS, strict=True):
        available = [scores for scores in score_rows if scores[advantage] is not None]
        result[f"{label}_valid_matrix_pairs"] = len(available)
        result[own] = _metric_values(
            available, (advantage,), len(available) == expected
        )[advantage]
        diagnostics = (
            [_gradient_diagnostics(row, label) for row in raw_rows] if complete else []
        )
        for metric in DIAGNOSTICS:
            observed = [
                values[metric] for values in diagnostics if values[metric] is not None
            ]
            result[f"{label}_{metric}"] = (
                mean(observed) if len(observed) == expected else None
            )
    return result


def _pearson(pairs):
    if len(pairs) < 2:
        return None
    x, y = zip(*pairs, strict=True)
    mean_x, mean_y = mean(x), mean(y)
    dx, dy = [value - mean_x for value in x], [value - mean_y for value in y]
    scale = sqrt(sum(value**2 for value in dx) * sum(value**2 for value in dy))
    return sum(a * b for a, b in zip(dx, dy, strict=True)) / scale if scale else None


def _triplet_diagnostics(triplets, label):
    diagnostic = {}
    advantage = f"{label}_advantage"
    for metric in DIAGNOSTICS:
        pairs = [
            (row[f"{label}_{metric}"], row[advantage])
            for row in triplets
            if row[f"{label}_{metric}"] is not None and row[advantage] is not None
        ]
        signs = {sign: [] for sign in SIGNS}
        for value, score in pairs:
            sign = "positive" if score > 0 else "negative" if score < 0 else "zero"
            signs[sign].append(value)
        diagnostic[metric] = {
            "triplet_distribution": _describe(value for value, _ in pairs),
            "pearson_with_advantage": _pearson(pairs),
            "by_advantage_sign": {
                sign: _describe(values) for sign, values in signs.items()
            },
        }
    return diagnostic


def _rate(count, total):
    return {
        "count": count,
        "denominator": total,
        "rate": count / total if total else None,
    }


def _failures(rows, label, rank, candidate_rank):
    observations = [row["protocols"][label] for row in rows]
    recorded = len(observations)
    methods = {}
    for method in METHODS:
        counts = Counter(_status(row, method) for row in observations)
        methods[method] = {
            "status_counts": dict(counts),
            "cutoff_ambiguity": _rate(
                sum(counts[status] for status in AMBIGUITY), recorded
            ),
            "insufficient_rank_or_alignment": _rate(
                sum(counts[status] for status in INSUFFICIENT), recorded
            ),
        }
    ranks = {}
    for role, samples, threshold in (
        ("a", [item["selection"]["a"] for item in observations], candidate_rank),
        ("b", [item["selection"]["b"] for item in observations], candidate_rank),
        ("c", [row["gradient_c"] for row in rows], rank),
    ):
        known = [
            sample["numerical_rank"]
            for sample in samples
            if sample["numerical_rank"] is not None
        ]
        ranks[role] = {
            "distribution": _describe(known),
            "unavailable": recorded - len(known),
            "below_threshold": {
                "threshold": threshold,
                **_rate(sum(value < threshold for value in known), len(known)),
            },
            "rank_status_counts": dict(
                Counter(
                    sample.get("numerical_rank_status", sample["status"])
                    for sample in samples
                )
            ),
        }
    candidate_ties = sum(
        any(row["selection"][role]["near_tied_cutoff"] is True for role in ("a", "b"))
        for row in observations
    )
    return {
        "recorded_matrices": recorded,
        "method_selection": methods,
        "numerical_ranks": ranks,
        "candidate_ab_cutoff_ambiguity": _rate(candidate_ties, recorded),
        "alignment_status_counts": dict(
            Counter(row["selection"]["alignment_status"] for row in observations)
        ),
        "c_gradient_status_counts": dict(
            Counter(row["gradient_c"]["status"] for row in rows)
        ),
    }


def summarize(raw: dict, history: dict) -> tuple[dict, list[dict], list[dict]]:
    design = raw["design"]
    seed_pairs = {
        pair["initialization"]: pair["shuffle"] for pair in design["training_seeds"]
    }
    steps, ranks, triplet_ids = (
        design[key] for key in ("steps", "ranks", "triplet_ids")
    )
    matrices = design["matrices"]
    groups = {"all": list(matrices)}
    for key in ("family", "layer"):
        for name, metadata in matrices.items():
            label = f"layer_{metadata[key]}" if key == "layer" else metadata[key]
            groups.setdefault(label, []).append(name)

    indexed, indexed_pairs = {}, {}
    for row in raw["measurements"]:
        seed, step, rank, triplet, name = (
            row[key]
            for key in ("initialization_seed", "step", "rank", "triplet", "matrix")
        )
        key = seed, step, rank, triplet, name
        if (
            key in indexed
            or seed not in seed_pairs
            or row["shuffle_seed"] != seed_pairs[seed]
            or step not in steps
            or rank not in ranks
            or triplet not in triplet_ids
            or name not in matrices
            or set(row["protocols"]) != set(SELECTIONS)
        ):
            raise ValueError(f"duplicate or unexpected measurement identity: {key}")
        indexed[key] = row

    matrix_rows = []
    for seed, shuffle in seed_pairs.items():
        for step in steps:
            for rank in ranks:
                for triplet in triplet_ids:
                    for name, metadata in matrices.items():
                        key = seed, step, rank, triplet, name
                        measurement = indexed.get(key, {})
                        pair = _matrix_pair(measurement)
                        indexed_pairs[key] = pair
                        matrix_rows.append(
                            {
                                "initialization_seed": seed,
                                "shuffle_seed": shuffle,
                                "step": step,
                                "rank": rank,
                                "triplet": triplet,
                                "matrix": name,
                                **metadata,
                                "recorded": bool(measurement),
                                "c_gradient_status": measurement.get(
                                    "gradient_c", {}
                                ).get("status", "missing"),
                                **pair,
                            }
                        )

    conditions, triplet_rows = [], []
    for step in steps:
        for rank in ranks:
            for group, matrix_names in groups.items():
                condition = {"step": step, "rank": rank, "group": group}
                by_seed = []
                for seed, shuffle in seed_pairs.items():
                    identity = {
                        "initialization_seed": seed,
                        "shuffle_seed": shuffle,
                        **condition,
                    }
                    triplets, observed = [], []
                    for triplet_id in triplet_ids:
                        keys = [
                            (seed, step, rank, triplet_id, name)
                            for name in matrix_names
                        ]
                        raw_rows = [indexed[key] for key in keys if key in indexed]
                        observed.extend(raw_rows)
                        triplets.append(
                            _triplet(
                                {**identity, "triplet": triplet_id},
                                [indexed_pairs[key] for key in keys],
                                raw_rows,
                            )
                        )
                    triplet_rows.extend(triplets)
                    expected = len(matrix_names) * len(triplet_ids)
                    metrics = {
                        key: _describe(row[key] for row in triplets) for key in METRICS
                    }
                    valid_pairs = {
                        label: sum(
                            row[f"{label}_valid_matrix_pairs"] for row in triplets
                        )
                        for label in SELECTIONS
                    }
                    valid_pairs["common"] = sum(
                        row["matched_matrices"] for row in triplets
                    )
                    by_seed.append(
                        {
                            **identity,
                            "expected_matrix_rows": expected,
                            "missing_matrix_rows": expected - len(observed),
                            "valid_matrix_pairs": valid_pairs,
                            "invalid_matrix_pairs": {
                                key: expected - count
                                for key, count in valid_pairs.items()
                            },
                            "valid_common_triplets": metrics[MATCHED]["n"],
                            "invalid_common_triplets": len(triplet_ids)
                            - metrics[MATCHED]["n"],
                            "metrics": metrics,
                            "diagnostics": {
                                label: _triplet_diagnostics(triplets, label)
                                for label in SELECTIONS
                            },
                            "failures": {
                                label: _failures(
                                    observed, label, rank, design["candidate_rank"]
                                )
                                for label in SELECTIONS
                            },
                        }
                    )
                across = {
                    key: _describe(row["metrics"][key]["mean"] for row in by_seed)
                    for key in METRICS
                }
                for metric in across.values():
                    metric["unavailable_seeds"] = len(by_seed) - metric["n"]
                conditions.append(
                    {**condition, "across_seeds": across, "by_seed": by_seed}
                )

    return (
        {
            "schema_version": 1,
            "study": raw["study"],
            "split": raw["split"],
            "frozen_sha256": raw["frozen_sha256"],
            "primary": raw["primary"],
            "training_seed_count": len(seed_pairs),
            "triplets_planned_per_seed": len(triplet_ids),
            "conditions": conditions,
            "historical": history,
        },
        matrix_rows,
        triplet_rows,
    )


def write_results(directory: Path, raw: dict, history: dict) -> None:
    from .sensitivity_plots import write_plots

    summary, matrices, triplets = summarize(raw, history)
    write_report(directory / "raw_measurements.json", raw)
    write_report(directory / "summary.json", summary)
    _write_csv(directory / "paired_matrices.csv", matrices)
    _write_csv(directory / "paired_triplets.csv", triplets)
    seed_rows, summary_rows = [], []
    for condition in summary["conditions"]:
        identity = {key: condition[key] for key in ("step", "rank", "group")}
        summary_rows.extend(
            {
                "evidence": "matched validation diagnostics",
                **identity,
                "metric": key,
                **value,
            }
            for key, value in condition["across_seeds"].items()
        )
        for seed in condition["by_seed"]:
            seed_rows.extend(
                {
                    **identity,
                    "initialization_seed": seed["initialization_seed"],
                    "shuffle_seed": seed["shuffle_seed"],
                    "metric": key,
                    **value,
                    "invalid_triplets": summary["triplets_planned_per_seed"]
                    - value["n"],
                    "missing_matrix_rows": seed["missing_matrix_rows"],
                }
                for key, value in seed["metrics"].items()
            )
    for label, historical in history.items():
        summary_rows.append(
            {
                "evidence": historical["label"],
                "step": raw["primary"]["step"],
                "rank": raw["primary"]["rank"],
                "group": "all",
                "metric": f"{label}_advantage",
                **historical["across_seeds"],
            }
        )
    _write_csv(directory / "seed_aggregates.csv", seed_rows)
    _write_csv(directory / "summary.csv", summary_rows)
    write_plots(directory / "plots", summary)
