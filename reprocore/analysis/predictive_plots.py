"""Render descriptive figures from measured held-out predictions."""

from pathlib import Path

import numpy as np

from .pilot_plots import _finish, _intervals, _panels, _short_name, plt
from .predictive_report import METHOD_LABELS, POOLED_DIFFERENCE, PRIMARY

_COLORS = {
    "reproducibility": "#17677f",
    "energy_average": "#ad4d27",
    "energy_pooled": "#26734a",
    "energy_a": "#575185",
    "random": "#56616a",
}
_STEP_COLORS = ("#214d68", "#c65d2e")


def _legend(panel) -> None:
    if panel.get_legend_handles_labels()[0]:
        panel.legend(frameon=False, fontsize=8)


def plot_results(raw: dict, summary: dict, output_dir: Path) -> None:
    """Render four figures with full energy scales and matched checkpoint axes."""
    output_dir.mkdir(exist_ok=False)
    steps = [entry["completed_step"] for entry in raw["checkpoints"]]
    ranks = list(raw["settings"]["ranks"])
    rows = summary["by_checkpoint"]
    pooled_rows = summary.get("pooled_by_checkpoint", [])
    method_stats = {
        (r["step"], r["rank"], r["group"], r["name"]): r["methods"].copy() for r in rows
    }
    for r in pooled_rows:
        method_stats[r["step"], r["rank"], r["group"], r["name"]]["energy_pooled"] = r[
            "methods"
        ]["energy_pooled"]
    overall = {
        (row["step"], row["rank"]): row for row in rows if row["group"] == "overall"
    }
    methods = list(method_stats[steps[0], ranks[0], "overall", "all"])
    caption = f"Exploratory WikiText-2 ({summary['dataset_split']} split)"
    pooled_caption = "\nPooled energy uses its own paired cohort" if pooled_rows else ""
    x = np.arange(len(methods))

    fig, panels = _panels(
        ranks,
        "Held-out captured gradient energy by method",
        f"{caption}\nMean and empirical 10th–90th percentiles across triplets{pooled_caption}",
    )
    for rank, panel in zip(ranks, panels, strict=True):
        for step, offset, color in zip(steps, (-0.12, 0.12), _STEP_COLORS, strict=True):
            stage = method_stats[step, rank, "overall", "all"]
            _intervals(
                panel, x + offset, [stage[m] for m in methods], color, f"Step {step}"
            )
        panel.set_xticks(
            x, [METHOD_LABELS[m] for m in methods], rotation=29, ha="right"
        )
        panel.set_ylim(0, 1)
    panels[0].set_ylabel("Fraction of held-out gradient energy")
    _legend(panels[-1])
    _finish(fig, output_dir, "held_out_energy_by_method.png")

    fig, panels = _panels(
        ranks,
        "Paired held-out difference",
        f"{caption}\nFaint dots show individual matrix observations",
    )
    measurements = raw["measurements"]
    comparisons = [("Average", "paired_difference", overall)]
    if pooled_rows:
        comparisons.append(
            (
                "Pooled",
                POOLED_DIFFERENCE,
                {
                    (row["step"], row["rank"]): row
                    for row in pooled_rows
                    if row["group"] == "overall"
                },
            )
        )
    categories = [
        (step, baseline, key, table, color)
        for step, color in zip(steps, _STEP_COLORS, strict=True)
        for baseline, key, table in comparisons
    ]
    max_delta = max(
        (
            abs(r[key])
            for r in measurements
            for _, key, _ in comparisons
            if r[key] is not None
        ),
        default=0.0,
    )
    limit = max(0.01, min(1.0, max_delta * 1.08))
    for rank, panel in zip(ranks, panels, strict=True):
        for position, (step, _, key, _, color) in enumerate(categories):
            differences = [
                r[key]
                for r in measurements
                if r["rank"] == rank and r["step"] == step and r[key] is not None
            ]
            jitter = np.linspace(-0.15, 0.15, len(differences))
            panel.scatter(
                position + jitter,
                differences,
                s=11,
                alpha=0.34,
                color=color,
                label="Matrix observation" if position == 0 else None,
            )
        _intervals(
            panel,
            range(len(categories)),
            [
                table[step, rank]["paired_difference"]
                for step, _, _, table, _ in categories
            ],
            "#21272c",
            "Mean and 10th–90th percentiles across triplets",
        )
        panel.axhline(0, color="#6c7276", linewidth=1, linestyle="--")
        panel.set_xticks(
            range(len(categories)),
            [f"Step {step}\n{baseline}" for step, baseline, _, _, _ in categories],
        )
        panel.set_xlim(-0.5, len(categories) - 0.5)
        panel.set_ylim(-limit, limit)
    panels[0].set_ylabel("Reproducibility minus energy baseline")
    _legend(panels[-1])
    _finish(fig, output_dir, "paired_difference.png")

    matrices = list(
        dict.fromkeys(row["name"] for row in rows if row["group"] == "matrix")
    )
    fig, panels = plt.subplots(
        len(steps),
        len(ranks),
        squeeze=False,
        sharex=True,
        sharey=True,
        figsize=(max(6, 6 * len(ranks)), 6.5),
        layout="constrained",
    )
    fig.suptitle(
        f"Predictive performance by projection matrix\n{caption} • Mean across triplets{pooled_caption}"
    )
    for step, step_panels in zip(steps, panels, strict=True):
        for rank, panel in zip(ranks, step_panels, strict=True):
            panel.set_title(f"Step {step} · Rank {rank}", loc="left", fontsize=10)
            panel.grid(axis="y", color="#e1e7eb")
            panel.set_axisbelow(True)
            panel.spines[["top", "right"]].set_visible(False)
            for method, offset in zip(
                methods, np.linspace(-0.27, 0.27, len(methods)), strict=True
            ):
                points = [
                    (i + offset, stat["mean"])
                    for i, matrix in enumerate(matrices)
                    if (stat := method_stats[step, rank, "matrix", matrix][method])["n"]
                ]
                if points:
                    px, py = zip(*points, strict=True)
                    panel.scatter(
                        px, py, s=20, color=_COLORS[method], label=METHOD_LABELS[method]
                    )
            panel.set_ylim(0, 1)
            panel.set_xticks(
                range(len(matrices)),
                [_short_name(matrix) for matrix in matrices],
                rotation=44,
                ha="right",
            )
        step_panels[0].set_ylabel("Held-out energy fraction")
    _legend(panels[0, -1])
    _finish(fig, output_dir, "predictive_performance_by_matrix.png")

    fig, panels = _panels(
        ranks,
        "Matched checkpoint comparison",
        f"{caption}\nEach point is a triplet mean for one method{pooled_caption}",
    )
    checkpoints = {
        r["rank"]: r
        for r in summary["checkpoint_comparisons"]
        if r["group"] == "overall"
    }
    checkpoint_methods = {method: checkpoints for method in PRIMARY}
    if pooled_rows:
        checkpoint_methods["energy_pooled"] = {
            r["rank"]: r
            for r in summary["pooled_checkpoint_comparisons"]
            if r["group"] == "overall"
        }
    for rank, panel in zip(ranks, panels, strict=True):
        panel.plot([0, 1], [0, 1], color="#777f84", linewidth=1, linestyle="--")
        for method, table in checkpoint_methods.items():
            points = [
                (t[method]["from"], t[method]["to"])
                for t in table[rank]["triplets"]
                if t[method]["change"] is not None
            ]
            if points:
                earlier, later = zip(*points, strict=True)
                panel.scatter(
                    earlier,
                    later,
                    color=_COLORS[method],
                    s=27,
                    alpha=0.74,
                    label=METHOD_LABELS[method],
                )
        panel.set(xlim=(0, 1), ylim=(0, 1), box_aspect=1)
    fig.supxlabel(f"Held-out energy at step {steps[0]}", fontsize=10)
    fig.supylabel(f"Held-out energy at step {steps[1]}", fontsize=10)
    _legend(panels[-1])
    _finish(fig, output_dir, "matched_checkpoint_comparison.png")
