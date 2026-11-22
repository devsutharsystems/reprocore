"""Descriptive distributions and matched comparisons from saved pilot measurements."""

import csv
from pathlib import Path
from statistics import mean, stdev

import numpy as np


def distribution(values: list[float]) -> dict:
    """Summarize pair-level values with sample SD and linear empirical quantiles."""
    count = len(values)
    q10, median, q90 = (
        np.quantile(values, [0.1, 0.5, 0.9]).tolist() if count else (None,) * 3
    )
    return {
        "n": count,
        "mean": mean(values) if count else None,
        "sd": stdev(values) if count >= 2 else None,
        "median": median,
        "q10": q10,
        "q90": q90,
    }


def _pair_values(pair: dict, name: str, rank: int, nulls: dict) -> dict:
    result = pair["parameters"][name]["by_rank"][str(rank)]
    comparison = result["comparison"]
    energy_a = result["batch_a"]["captured_energy"]
    energy_b = result["batch_b"]["captured_energy"]
    return {
        "normalized_overlap": comparison["normalized_overlap"] if comparison else None,
        "expected_null_overlap": nulls[comparison["null_key"]][
            "expected_normalized_overlap"
        ]
        if comparison
        else None,
        "captured_energy": mean((energy_a, energy_b))
        if energy_a is not None and energy_b is not None
        else None,
    }


def _combine(values: list[dict]) -> dict:
    return {
        metric: mean(valid)
        if (valid := [row[metric] for row in values if row[metric] is not None])
        else None
        for metric in values[0]
    }


def _describe(values: list[dict]) -> dict:
    return {
        metric: distribution([row[metric] for row in values if row[metric] is not None])
        for metric in values[0]
    }


def _difference(later: dict, earlier: dict) -> dict:
    return {
        key: later[key] - earlier[key]
        if earlier[key] is not None and later[key] is not None
        else None
        for key in later
    }


def _matrix_diagnostics(pairs: list[dict], name: str, rank: int) -> dict:
    parameters = [pair["parameters"][name] for pair in pairs]
    values = [parameter["by_rank"][str(rank)] for parameter in parameters]
    comparisons = [v["comparison"] for v in values if v["comparison"] is not None]
    return {
        "numerical_rank_a": distribution(
            [p["batch_a"]["numerical_rank"] for p in parameters]
        ),
        "numerical_rank_b": distribution(
            [p["batch_b"]["numerical_rank"] for p in parameters]
        ),
        "effective_rank_a": distribution(
            [v["batch_a"]["effective_rank"] for v in values]
        ),
        "effective_rank_b": distribution(
            [v["batch_b"]["effective_rank"] for v in values]
        ),
        "unadjusted_null_upper_tail_probability": distribution(
            [c["null_upper_tail_probability"] for c in comparisons]
        ),
        "principal_angle_cosines": [
            distribution(
                [c["cosines"][index] for c in comparisons if index < len(c["cosines"])]
            )
            for index in range(rank)
        ],
    }


def aggregate(raw: dict) -> dict:
    """Aggregate matrix and family distributions and matched per-pair differences."""
    early, late = raw["checkpoints"]
    pairs = (early["pairs"], late["pairs"])
    if not pairs[0] or [
        (p["pair"], p["indices_a"], p["indices_b"]) for p in pairs[0]
    ] != [(p["pair"], p["indices_a"], p["indices_b"]) for p in pairs[1]]:
        raise ValueError("checkpoint comparison requires identical nonempty pair plans")
    steps = (early["completed_step"], late["completed_step"])
    families = {
        "attention": [name for name in raw["matrix_shapes"] if ".attn." in name],
        "mlp": [name for name in raw["matrix_shapes"] if ".mlp." in name],
    }
    by_checkpoint, checkpoint_deltas, family_deltas, diagnostics = [], [], [], []
    for rank in raw["protocol"]["candidate_ranks"]:
        stage_values = []
        for step, stage_pairs in zip(steps, pairs, strict=True):
            values = {}
            for family, names in families.items():
                for name in names:
                    values[name] = [
                        _pair_values(pair, name, rank, raw["null_distributions"])
                        for pair in stage_pairs
                    ]
                    by_checkpoint.append(
                        {
                            "step": step,
                            "rank": rank,
                            "group": "matrix",
                            "projection": name,
                            "family": family,
                            "pair_count": len(stage_pairs),
                            **_describe(values[name]),
                        }
                    )
                    diagnostics.append(
                        {
                            "step": step,
                            "rank": rank,
                            "projection": name,
                            "pair_count": len(stage_pairs),
                            **_matrix_diagnostics(stage_pairs, name, rank),
                        }
                    )
                values[family] = [
                    _combine(list(rows))
                    for rows in zip(*(values[name] for name in names), strict=True)
                ]
                by_checkpoint.append(
                    {
                        "step": step,
                        "rank": rank,
                        "group": "family",
                        "projection": family,
                        "family": family,
                        "pair_count": len(stage_pairs),
                        **_describe(values[family]),
                    }
                )
            family_deltas.append(
                {
                    "step": step,
                    "rank": rank,
                    "pair_count": len(stage_pairs),
                    **_describe(
                        [
                            _difference(a, b)
                            for a, b in zip(
                                values["attention"], values["mlp"], strict=True
                            )
                        ]
                    ),
                }
            )
            stage_values.append(values)
        for name, later in stage_values[1].items():
            checkpoint_deltas.append(
                {
                    "from_step": steps[0],
                    "to_step": steps[1],
                    "rank": rank,
                    "projection": name,
                    "group": "family" if name in families else "matrix",
                    "pair_count": len(later),
                    **_describe(
                        [
                            _difference(a, b)
                            for a, b in zip(later, stage_values[0][name], strict=True)
                        ]
                    ),
                }
            )
    return {
        "schema_version": 1,
        "label": raw["label"],
        "corpus_fingerprint": raw["corpus_fingerprint"],
        "dataset_split": raw["dataset_split"],
        "protocol": {
            "distribution": "Sample SD and empirical 10th, 50th, and 90th percentiles across pairs. "
            "Quantiles are descriptive.",
            "energy": "Mean of the two batch energy fractions when both are available.",
            "family": "Equal-weight mean of available matrix values within each family and pair.",
            "checkpoint_difference": "Later minus earlier, matched by pair and computed before aggregation.",
            "family_difference": "Attention minus MLP, matched by pair and computed before aggregation.",
            "uncertainty": "Pair distributions summarize sampled text variation. Monte Carlo "
            "standard errors for simulated null means are recorded separately in raw_pairs.json.",
            "principal_angle_cosines": "Distributions by cosine position, in descending order. "
            "A position contributes only when present in the effective subspace.",
        },
        "by_checkpoint": by_checkpoint,
        "matrix_diagnostics": diagnostics,
        "checkpoint_differences": checkpoint_deltas,
        "family_differences": family_deltas,
    }


def write_tables(output_dir: Path, summary: dict) -> None:
    """Flatten the same JSON distributions into one CSV per comparison table."""
    for table in ("by_checkpoint", "checkpoint_differences", "family_differences"):
        rows = []
        for entry in summary[table]:
            row = {}
            for key, value in entry.items():
                if isinstance(value, dict):
                    row.update({f"{key}_{stat}": val for stat, val in value.items()})
                else:
                    row[key] = value
            rows.append(row)
        with (output_dir / f"{table}.csv").open(
            "x", encoding="utf-8", newline=""
        ) as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
