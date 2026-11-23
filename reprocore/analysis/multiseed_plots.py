"""Plot descriptive training-seed and triplet results on common energy scales."""

from pathlib import Path

from .multiseed_report import REPRO
from .predictive_report import METHOD_LABELS

PLOT_FILES = (
    "primary_advantage_by_seed.png",
    "primary_capture_by_seed.png",
    "differences_by_step_and_rank.png",
    "attention_vs_mlp.png",
    "primary_triplet_distribution.png",
)
COLORS = ("#206087", "#9b482d", "#367357")


def write_plots(directory: Path, summary: dict) -> None:
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.ticker import PercentFormatter

    directory.mkdir(exist_ok=False)
    primary = summary["primary"]
    baseline = primary["methods"][1]
    seed_rows = summary["primary_by_seed"]
    seeds = [row["initialization_seed"] for row in seed_rows]
    labels = [str(seed) for seed in seeds]
    results = {
        (
            row["initialization_seed"],
            row["step"],
            row["rank"],
            row["matrix_group"],
        ): row["difference"]["mean"]
        for row in summary["seed_summaries"]
        if row["baseline"] == baseline
    }
    subtitle = (
        f"Validation robustness study · step {primary['step']} · rank {primary['rank']}"
    )
    difference_label = "Reproducibility minus pooled capture (pp)"

    def figure(title, ylabel, *, difference=True, detail=subtitle):
        fig, ax = plt.subplots(figsize=(8, 4.8), layout="constrained")
        fig.suptitle(f"{title}\n{detail}", fontsize=13, fontweight="medium")
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", alpha=0.25)
        ax.set_axisbelow(True)
        if difference:
            ax.axhline(0, color="#343b42", linewidth=1)
            ax.yaxis.set_major_formatter(PercentFormatter(1, symbol=""))
        else:
            ax.yaxis.set_major_formatter(PercentFormatter(1))
        return fig, ax

    def save(fig, index):
        fig.savefig(directory / PLOT_FILES[index], dpi=150, facecolor="white")
        plt.close(fig)

    def scatter(ax, x, scores):
        for position, value, color in zip(x, scores, COLORS, strict=False):
            if value is not None:
                ax.scatter(position, value, color=color, s=55, zorder=3)

    positions = list(range(len(seeds)))
    fig, ax = figure("Primary matched advantage by training seed", difference_label)
    scatter(ax, positions, [row["difference"]["mean"] for row in seed_rows])
    ax.set(xticks=positions, xticklabels=labels, xlabel="Initialization seed")
    save(fig, 0)

    fig, ax = figure(
        "Held-out capture on matched primary triplets",
        "Held-out energy captured",
        difference=False,
    )
    for offset, key, method, color in (
        (-0.19, REPRO, REPRO, COLORS[0]),
        (0.19, "baseline_capture", baseline, COLORS[1]),
    ):
        valid = [
            (i + offset, row[key]["mean"])
            for i, row in enumerate(seed_rows)
            if row[key]["mean"] is not None
        ]
        ax.bar(
            [i for i, _ in valid],
            [value for _, value in valid],
            width=0.35,
            color=color,
            label=METHOD_LABELS[method],
        )
    ax.set(
        xticks=positions, xticklabels=labels, xlabel="Initialization seed", ylim=(0, 1)
    )
    ax.legend(frameon=False)
    save(fig, 1)

    conditions = sorted({(step, rank) for _, step, rank, _ in results})
    fig, ax = figure(
        "Matched advantage across checkpoints and ranks",
        difference_label,
        detail="Validation robustness study · each line is one training seed",
    )
    for seed, color in zip(seeds, COLORS, strict=False):
        values = [results[seed, step, rank, "all"] for step, rank in conditions]
        ax.plot(range(len(conditions)), values, "o-", color=color, label=str(seed))
    ax.set_xticks(
        range(len(conditions)),
        [f"Step {step}\nRank {rank}" for step, rank in conditions],
    )
    ax.legend(title="Initialization seed", frameon=False)
    save(fig, 2)

    fig, ax = figure("Attention and MLP matched advantage", difference_label)
    for seed, color in zip(seeds, COLORS, strict=False):
        values = [
            results.get((seed, primary["step"], primary["rank"], group))
            for group in ("attention", "mlp")
        ]
        ax.plot((0, 1), values, "o-", color=color, label=str(seed))
    ax.set(xlim=(-0.24, 1.24), xticks=[0, 1], xticklabels=["Attention", "MLP"])
    ax.legend(title="Initialization seed", frameon=False)
    save(fig, 3)

    fig, ax = figure("Primary triplet differences within each seed", difference_label)
    for i, (row, color) in enumerate(zip(seed_rows, COLORS, strict=False)):
        values = [
            t["difference"] for t in row["triplets"] if t["difference"] is not None
        ]
        x = [i + ((j % 5) - 2) * 0.035 for j in range(len(values))]
        ax.scatter(x, values, color=color, alpha=0.7, s=30, zorder=3)
        if values:
            ax.hlines(
                row["difference"]["median"],
                i - 0.19,
                i + 0.19,
                color=color,
                linewidth=2.5,
            )
    ax.set(
        xticks=positions,
        xticklabels=labels,
        xlabel="Initialization seed · points are triplets and lines are medians",
    )
    save(fig, 4)
