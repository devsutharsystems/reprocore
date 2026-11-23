"""Plot measured Task 011 primary advantages and validity."""

from collections import Counter

import numpy as np

from .multiplan_report import BALANCED
from .multiseed_plots import COLORS

PLOT_FILES = (
    "crossed_plan_heatmaps.png",
    "plan_advantage_distribution.png",
    "advantage_by_seed.png",
    "plan_marginal_contrasts.png",
    "validity_and_failures.png",
)
ADVANTAGE = "Reproducibility minus pooled capture (pp)"


def write_plots(directory, comparison, design, failures):
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    directory.mkdir(exist_ok=False)
    primary = comparison["cohorts"][BALANCED]
    seeds = primary["seeds"]
    labels = [str(row["initialization_seed"]) for row in seeds]
    title_detail = f"Validation · step {comparison['step']} · rank {comparison['rank']} · balanced cohort"

    def save(fig, filename, title):
        fig.suptitle(f"{title}\n{title_detail}", fontsize=13)
        fig.savefig(directory / filename, dpi=150, facecolor="white")
        plt.close(fig)

    cells = primary["cells"]
    ab_plans, c_plans = design["ab_plans"], design["c_plans"]
    counts = len(seeds)
    positions = np.arange(counts)
    by_seed = [
        [
            cell
            for cell in cells
            if cell["initialization_seed"] == row["initialization_seed"]
        ]
        for row in seeds
    ]
    matrices = [
        np.asarray(
            [
                np.nan if cell["advantage"] is None else 100 * cell["advantage"]
                for cell in group
            ]
        ).reshape(len(ab_plans), len(c_plans))
        for group in by_seed
    ]
    limit = (
        max(
            (
                abs(value)
                for matrix in matrices
                for value in matrix.flat
                if np.isfinite(value)
            ),
            default=0,
        )
        or 1
    )
    fig, axes = plt.subplots(
        1, counts, figsize=(4 * counts, 4.2), layout="constrained", squeeze=False
    )
    cmap = matplotlib.colormaps["RdBu"].with_extremes(bad="#eeeeee")
    for ax, matrix, label in zip(axes[0], matrices, labels, strict=True):
        image = ax.imshow(matrix, vmin=-limit, vmax=limit, cmap=cmap)
        ax.set(
            title=f"Seed {label}",
            xticks=range(len(c_plans)),
            xticklabels=c_plans,
            xlabel="Evaluation plan",
            yticks=range(len(ab_plans)),
            yticklabels=ab_plans,
            ylabel="Selection plan",
        )
        for (i, j), value in np.ndenumerate(matrix):
            ax.text(
                j,
                i,
                f"{value:+.2f}" if np.isfinite(value) else "NA",
                color="white" if abs(value) > 0.63 * limit else "#202329",
                ha="center",
                va="center",
                fontsize=10,
            )
    fig.colorbar(image, ax=list(axes[0]), label=ADVANTAGE, shrink=0.72)
    save(fig, PLOT_FILES[0], "Crossed validation plan advantages by training seed")

    fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
    for position, group, color in zip(positions, by_seed, COLORS, strict=False):
        values = sorted(
            100 * cell["advantage"] for cell in group if cell["advantage"] is not None
        )
        ax.scatter(
            values, position + np.linspace(-0.09, 0.09, len(values)), color=color, s=34
        )
        if values:
            ax.scatter(np.median(values), position, marker="|", s=290, color="#222222")
    ax.axvline(0, color="#555555", linewidth=1)
    ax.set(
        xlabel=ADVANTAGE,
        ylabel="Initialization seed",
        yticks=positions,
        yticklabels=labels,
    )
    ax.grid(axis="x", alpha=0.2)
    save(fig, PLOT_FILES[1], "Plan-combination distribution and seed medians")

    fig, ax = plt.subplots(figsize=(7.6, 4.2), layout="constrained")
    for position, row, color in zip(positions, seeds, COLORS, strict=False):
        if row["advantage"] is not None:
            value = 100 * row["advantage"]
            ax.scatter(position, value, color=color, s=64, zorder=3)
            ax.annotate(
                f"{value:+.2f}",
                (position, value),
                xytext=(8, 3),
                textcoords="offset points",
            )
    overall = primary["across_seeds"]["advantage"]
    if overall is not None:
        ax.axhline(
            100 * overall,
            color="#28607a",
            linestyle="--",
            label="Equal-weight seed mean",
        )
        ax.legend(frameon=False, loc="best")
    ax.axhline(0, color="#555555", linewidth=1)
    ax.set(
        xlabel="Initialization seed",
        ylabel=ADVANTAGE,
        xticks=positions,
        xticklabels=labels,
    )
    ax.set_xlim(-0.45, len(positions) - 0.35)
    ax.margins(y=0.2)
    ax.grid(axis="y", alpha=0.2)
    save(fig, PLOT_FILES[2], "Primary advantage by training seed")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4), sharey=True, layout="constrained")
    for ax, axis, plans in zip(
        axes, ("selection", "evaluation"), (ab_plans, c_plans), strict=True
    ):
        for record, label, color in zip(
            comparison["plan_sensitivity"], labels, COLORS, strict=False
        ):
            margins = record[axis]["marginal_contrasts"]
            values = [
                100 * margins[plan] if margins[plan] is not None else np.nan
                for plan in plans
            ]
            ax.plot(plans, values, marker="o", label=f"Seed {label}", color=color)
        ax.axhline(0, color="#555555", linewidth=1)
        ax.set_xlabel(f"{axis.capitalize()} plan")
        ax.grid(axis="y", alpha=0.2)
    axes[0].set_ylabel("Plan mean minus its seed mean (pp)")
    axes[1].legend(frameon=False)
    save(fig, PLOT_FILES[3], "Selection-plan and evaluation-plan marginal contrasts")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), layout="constrained")
    ax = axes[0]
    for offset, series_label, numerator, denom, color in (
        (
            -0.23,
            "Invalid matrix pairs",
            lambda row: row["invalid_matrices"],
            "attempted_matrices",
            "#a64042",
        ),
        (
            0,
            "Incomplete cell triplets",
            lambda row: row["cell_incomplete_triplets"],
            "attempted_triplets",
            "#ce8748",
        ),
        (
            0.23,
            "Excluded from balanced cohort",
            lambda row: row["attempted_triplets"] - row["included_triplets"],
            "attempted_triplets",
            "#386984",
        ),
    ):
        rates = [
            100 * sum(map(numerator, group)) / sum(row[denom] for row in group)
            for group in by_seed
        ]
        bars = ax.bar(
            positions + offset, rates, width=0.21, color=color, label=series_label
        )
        ax.bar_label(bars, fmt="%.1f%%", fontsize=8, padding=2)
    ax.set(
        xticks=positions,
        xticklabels=labels,
        xlabel="Initialization seed",
        ylabel="Frequency (%)",
    )
    ax.set_ylim(0, max(10, ax.get_ylim()[1] * 1.15))
    ax.legend(frameon=False, fontsize=8)

    reasons = Counter()
    for row in failures:
        if row["unit"] == "crossed_matrix_rows" and row["status"] not in (
            "attempted",
            "valid",
            "invalid",
        ):
            reasons[row["status"]] += row["count"]
    ax = axes[1]
    if reasons:
        labels_reason, values = zip(*reasons.most_common())
        bars = ax.barh(range(len(values)), values, color="#a64042")
        ax.set(
            yticks=range(len(values)),
            yticklabels=[label.replace("_", " ") for label in labels_reason],
            xlabel="Affected matrix rows",
        )
        ax.invert_yaxis()
        ax.bar_label(bars, padding=3, fontsize=8)
        ax.margins(x=0.14)
    else:
        ax.text(
            0.5,
            0.5,
            "No matrix-pair failures",
            ha="center",
            va="center",
            transform=ax.transAxes,
        )
        ax.set_axis_off()
    save(fig, PLOT_FILES[4], "Validity and recorded failure reasons")
