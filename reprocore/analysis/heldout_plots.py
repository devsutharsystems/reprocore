"""Render Task 009 figures from completed recorded summaries."""

from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

from .heldout_report import METHODS

METHOD_LABELS = (
    "Reproducibility",
    "Pooled energy",
    "Average energy",
    "A-only energy",
    "Random",
)
SEED_COLORS = ("#255b83", "#b85437", "#397f75")
TEST_COLOR = "#245f83"
VALIDATION_COLOR = "#a65f33"


def _save(fig, directory, name):
    fig.savefig(directory / name, dpi=150)
    plt.close(fig)


def _advantage_axis(ax):
    ax.axhline(0, color="#53616d", linewidth=0.9)
    ax.set_ylabel("Reproducibility − pooled energy (pp)")
    ax.grid(axis="y", color="#e9edef", linewidth=0.8)
    ax.set_axisbelow(True)


def _primary(directory, summary):
    rows = summary["primary_by_seed"]
    fig, ax = plt.subplots(figsize=(6.4, 4.1), layout="constrained")
    _advantage_axis(ax)
    for index, (row, color) in enumerate(zip(rows, SEED_COLORS, strict=True)):
        score = row["difference"]["mean"]
        if score is not None:
            ax.bar(index, score * 100, color=color, width=0.55)
    overall = summary["primary_across_seeds"]["mean"]
    if overall is not None:
        ax.axhline(
            overall * 100, color="#26323c", linestyle="--", label="Equal-seed mean"
        )
        ax.legend(frameon=False)
    ax.set_xticks(range(len(rows)), [row["initialization_seed"] for row in rows])
    ax.set_xlabel("Initialization seed")
    primary = summary["primary"]
    ax.set_title(
        f"Test predictive advantage · step {primary['step']}, rank {primary['rank']}"
    )
    _save(fig, directory, "primary_advantage_by_seed.png")


def _capture(directory, summary):
    primary = summary["primary"]
    condition = next(
        row
        for row in summary["method_capture_by_condition"]
        if (row["step"], row["rank"]) == (primary["step"], primary["rank"])
    )
    fig, ax = plt.subplots(figsize=(7.3, 4.4), layout="constrained")
    for index, method in enumerate(METHODS):
        value = condition["across_seeds"][method]["mean"]
        if value is not None:
            ax.bar(index, value, width=0.56, color=TEST_COLOR)
    for index, (row, color) in enumerate(
        zip(condition["by_seed"], SEED_COLORS, strict=True)
    ):
        for position, method in enumerate(METHODS):
            value = row["joint_cohort_capture"][method]["mean"]
            if value is not None:
                ax.scatter(
                    position + (index - 1) * 0.13,
                    value,
                    color=color,
                    edgecolor="white",
                    linewidth=0.6,
                    zorder=3,
                    label=f"Seed {row['initialization_seed']}"
                    if position == 0
                    else None,
                )
    ax.set_xticks(range(len(METHODS)), METHOD_LABELS, rotation=14, ha="right")
    ax.set_ylim(0, 1)
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))
    ax.set_ylabel("Official test gradient energy captured")
    ax.set_title(
        f"Gradient energy capture · step {primary['step']}, rank {primary['rank']}\n"
        "Complete triplets shared by all five methods"
    )
    ax.grid(axis="y", color="#e9edef")
    ax.set_axisbelow(True)
    if ax.get_legend_handles_labels()[0]:
        ax.legend(frameon=False, ncols=3)
    _save(fig, directory, "test_energy_capture_by_method.png")


def _conditions(directory, summary, comparison, name):
    conditions = [
        row
        for row in summary["matched_pooled_condition_changes"]
        if row["comparison"] == comparison
    ]
    fig, axes = plt.subplots(
        1, 2, figsize=(8.7, 4.2), sharey=True, layout="constrained"
    )
    for ax, condition in zip(axes, conditions, strict=True):
        _advantage_axis(ax)
        for row, color in zip(condition["by_seed"], SEED_COLORS, strict=True):
            first, second = row["first"]["mean"], row["second"]["mean"]
            if first is not None and second is not None:
                ax.plot(
                    (0, 1),
                    (first * 100, second * 100),
                    marker="o",
                    color=color,
                    label=f"Seed {row['initialization_seed']}",
                )
        fixed_label, varying_label, index = (
            ("Rank", "Step", 0) if comparison == "checkpoint" else ("Step", "Rank", 1)
        )
        ax.set_title(f"{fixed_label} {condition['fixed_value']}")
        ax.set_xticks(
            (0, 1),
            [f"{varying_label} {condition[key][index]}" for key in ("first", "second")],
        )
        ax.set_xlim(-0.25, 1.25)
    axes[1].set_ylabel("")
    if axes[0].get_legend_handles_labels()[0]:
        axes[0].legend(frameon=False)
    fig.suptitle("Test predictive advantage on matched complete triplets")
    _save(fig, directory, name)


def _history(directory, summary):
    historical = summary["task008_historical"]
    rows = summary["primary_by_seed"]
    fig, ax = plt.subplots(figsize=(8.0, 4.4), layout="constrained")
    _advantage_axis(ax)
    for offset, color, label, data in (
        (-0.17, VALIDATION_COLOR, "Task 008 · validation → validation", historical),
        (0.17, TEST_COLOR, "Task 009 · validation → official test", summary),
    ):
        values = [row["difference"]["mean"] for row in data["primary_by_seed"]] + [
            data["primary_across_seeds"]["mean"]
        ]
        available = [
            (i + offset, value * 100)
            for i, value in enumerate(values)
            if value is not None
        ]
        if available:
            x, y = zip(*available)
            ax.bar(x, y, width=0.30, color=color, label=label)
    ax.set_xticks(
        range(len(rows) + 1),
        [str(row["initialization_seed"]) for row in rows] + ["Equal-seed mean"],
    )
    ax.set_xlabel("Initialization seed")
    primary = summary["primary"]
    ax.set_title(
        f"Predictive advantage under different held-out protocols · step {primary['step']}, rank {primary['rank']}"
    )
    if ax.get_legend_handles_labels()[0]:
        ax.legend(frameon=False)
    _save(fig, directory, "historical_validation_vs_test.png")


def plot_results(directory: Path, summary: dict) -> None:
    directory.mkdir()
    with mpl.rc_context(
        {
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.titleweight": "bold",
            "figure.facecolor": "white",
        }
    ):
        _primary(directory, summary)
        _capture(directory, summary)
        _conditions(directory, summary, "checkpoint", "step_40_vs_80.png")
        _conditions(directory, summary, "rank", "rank_2_vs_4.png")
        _history(directory, summary)
