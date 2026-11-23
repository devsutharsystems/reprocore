"""Plot measured seed means for the frozen primary contrast and historical evidence."""

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from .sensitivity_report import CAPTURES, MATCHED

S8_COLOR = "#225487"
S9_COLOR = "#A74712"
HISTORY_COLOR = "#68577F"
MEAN_COLOR = "#222222"


def _plot(directory, filename, title, xlabel, groups, seeds, *, positive_only=False):
    figure = Figure(figsize=(8.2, 2.4 + 0.60 * len(groups)), layout="constrained")
    FigureCanvasAgg(figure)
    axis = figure.subplots()
    axis.set_title(title, loc="left", pad=12, fontsize=13)
    axis.set_xlabel(xlabel)
    axis.set_yticks(range(len(groups)), [label for label, *_ in groups])
    axis.set_ylim(len(groups) - 0.5, -0.5)
    axis.grid(axis="x", alpha=0.22)
    axis.axvline(0, color="#727272", linewidth=0.9)
    offsets = (-0.16, 0, 0.16)
    markers = ("o", "s", "^")
    for position, (_, values, average, color) in enumerate(groups):
        for value, offset, marker in zip(values, offsets, markers):
            if value is not None:
                axis.scatter(
                    value * 100,
                    position + offset,
                    marker=marker,
                    color=color,
                    s=36,
                    zorder=3,
                )
        if average is not None:
            axis.scatter(
                average * 100,
                position,
                marker="D",
                facecolor="white",
                edgecolor=MEAN_COLOR,
                s=68,
                zorder=4,
            )
    if positive_only:
        axis.set_xlim(left=0)
    handles = [
        Line2D(
            [],
            [],
            linestyle="none",
            marker=marker,
            color="#565656",
            label=f"Seed {seed}",
        )
        for marker, seed in zip(markers, seeds)
    ]
    handles.append(
        Line2D(
            [],
            [],
            linestyle="none",
            marker="D",
            markerfacecolor="white",
            color=MEAN_COLOR,
            label="Equal-seed mean",
        )
    )
    axis.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.24),
        ncol=4,
        frameon=False,
        fontsize=9,
    )
    for side in ("top", "right", "left"):
        axis.spines[side].set_visible(False)
    figure.savefig(directory / filename, dpi=150)


def _series(condition, metric, label, color):
    return (
        label,
        [seed["metrics"][metric]["mean"] for seed in condition["by_seed"]],
        condition["across_seeds"][metric]["mean"],
        color,
    )


def write_plots(directory, summary):
    directory.mkdir()
    primary = summary["primary"]
    groups = {
        condition["group"]: condition
        for condition in summary["conditions"]
        if (condition["step"], condition["rank"]) == (primary["step"], primary["rank"])
    }
    overall = groups["all"]
    seeds = [row["initialization_seed"] for row in overall["by_seed"]]
    advantage_axis = "Reproducibility minus pooled capture (percentage points)"
    advantages = [
        _series(overall, "S8_advantage", "S8 / shared validation C", S8_COLOR),
        _series(overall, "S9_advantage", "S9 / shared validation C", S9_COLOR),
    ]
    _plot(
        directory,
        "shared_validation_advantage.png",
        "New matched validation comparison · step 80, rank 2",
        advantage_axis,
        advantages,
        seeds,
    )
    _plot(
        directory,
        "matched_difference_by_seed.png",
        "Matched S8 minus S9 · step 80, rank 2",
        "Difference in advantage (percentage points)",
        [_series(overall, MATCHED, "Same C for both plans", S8_COLOR)],
        seeds,
    )
    capture_labels = (
        "S8 · Reproducibility",
        "S8 · Pooled energy",
        "S9 · Reproducibility",
        "S9 · Pooled energy",
    )
    _plot(
        directory,
        "gradient_capture.png",
        "Capture on the shared validation C · step 80, rank 2",
        "Captured squared gradient energy (%)",
        [
            _series(overall, metric, label, color)
            for metric, label, color in zip(
                CAPTURES,
                capture_labels,
                (S8_COLOR, S8_COLOR, S9_COLOR, S9_COLOR),
                strict=True,
            )
        ],
        seeds,
        positive_only=True,
    )
    if {"attention", "mlp"} <= groups.keys():
        _plot(
            directory,
            "attention_vs_mlp.png",
            "Matrix families on shared validation C · step 80, rank 2",
            advantage_axis,
            [
                _series(
                    groups[family],
                    f"{label}_advantage",
                    f"{family.title()} · {label}",
                    color,
                )
                for family in ("attention", "mlp")
                for label, color in (("S8", S8_COLOR), ("S9", S9_COLOR))
            ],
            seeds,
        )
    historical = [
        (
            item["label"],
            [row["difference"]["mean"] for row in item["by_seed"]],
            item["across_seeds"]["mean"],
            HISTORY_COLOR,
        )
        for item in summary["historical"].values()
    ]
    _plot(
        directory,
        "historical_comparison.png",
        "New and historical protocols · step 80, rank 2",
        advantage_axis,
        advantages + historical,
        seeds,
    )
