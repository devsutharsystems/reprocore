"""Scientific figures from Task 018's measured trajectories and paired contrasts."""

from itertools import accumulate
from statistics import fmean

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D

from .strong_baselines_report import DISPLAY, FIRST_ORDER, SELECTORS, _group_name

COLORS = (
    "#0072B2",
    "#D55E00",
    "#009E73",
    "#CC79A7",
    "#666666",
    "#8a460d",
    "#999b23",
    "#503b88",
)
METHOD_COLORS = dict(zip((*SELECTORS, *FIRST_ORDER, "adamw"), COLORS, strict=True))


def _arm_style(name):
    method = (
        name.rsplit("-", 1)[0] if name.endswith(("-adaptive", "-tail_only")) else name
    )
    return {
        "color": METHOD_COLORS[method],
        "linestyle": "--" if method in FIRST_ORDER else "-",
    }


def plots(output, config, runs, pairs, summaries):
    directory = output / "plots"
    directory.mkdir()
    groups = {}
    for result in runs.values():
        groups.setdefault(_group_name(result["spec"]), []).append(result)

    def save(fig, filename):
        fig.tight_layout()
        with (directory / filename).open("xb") as stream:
            fig.savefig(stream, format="png", dpi=170)
        plt.close(fig)

    def label(key):
        if key.endswith(("-adaptive", "-tail_only")):
            selector, mode = key.rsplit("-", 1)
            return f"{DISPLAY[selector]} {'adaptive' if mode == 'adaptive' else 'tail only'}"
        return DISPLAY[key]

    def equal_seed(group, rows, key):
        by_seed = {}
        for run in group:
            by_seed.setdefault(run["spec"]["seed"], []).append(
                [r[key] for r in run[rows]]
            )
        return [
            fmean(fmean(values) for values in zip(*seed_values, strict=True))
            for seed_values in zip(
                *[list(zip(*values, strict=True)) for values in by_seed.values()],
                strict=True,
            )
        ]

    fig, axes = plt.subplots(2, 1, figsize=(9, 8), sharex=True, sharey=True)
    for key, group in groups.items():
        ax = axes[int(key.endswith("tail_only"))]
        style = _arm_style(key)
        for run in group:
            trajectory = run["validation"]
            ax.plot(
                [row["step"] for row in trajectory],
                [row["loss"] for row in trajectory],
                **style,
                alpha=0.12,
                linewidth=1,
            )
        if all(run["status"] == "valid" for run in group):
            ax.plot(
                config["continuation"]["evaluation_steps"],
                equal_seed(group, "validation", "loss"),
                marker="o",
                markersize=3,
                label=label(key),
                **style,
            )
    for ax, title in zip(
        axes,
        ("Adaptive selectors and references", "Residual-tail-only variants"),
        strict=True,
    ):
        ax.set(title=title, ylabel="Validation loss (nats/token)")
        ax.grid(alpha=0.2)
        if ax.get_legend_handles_labels()[0]:
            ax.legend(ncol=2, fontsize=8)
    axes[-1].set_xlabel("Continuation update")
    save(fig, "validation_loss.png")

    def paired_plot(family, names, filename, title, xlabel):
        figure, ax = plt.subplots(figsize=(9, 4.4))
        seeds = [pair["initialization_seed"] for pair in config["checkpoints"]]
        seed_colors = dict(zip(seeds, COLORS, strict=False))
        for index, key in enumerate(names):
            relevant = [
                row
                for row in pairs
                if row["family"] == family
                and row["contrast"] == key
                and row["step"] == config["endpoints"]["primary"]
            ]
            valid = [row for row in relevant if row["delta"] is not None]
            for i, row in enumerate(valid):
                offset = (i - (len(valid) - 1) / 2) * 0.075
                ax.scatter(
                    row["delta"], index + offset, color=seed_colors[row["seed"]], s=25
                )
            summary = next(
                row
                for row in summaries
                if row["family"] == family
                and row["contrast"] == key
                and row["step"] == config["endpoints"]["primary"]
            )
            if summary["equal_seed_mean"] is not None:
                ax.scatter(
                    summary["equal_seed_mean"],
                    index,
                    color="black",
                    marker="D",
                    s=32,
                    zorder=4,
                )
            if summary["invalid"]:
                ax.text(
                    0.99,
                    index,
                    f"{summary['invalid']} invalid",
                    transform=ax.get_yaxis_transform(),
                    ha="right",
                )
        ax.axvline(0, color="black", linewidth=0.9)
        ax.axvline(-config["margin"], color="#777777", linewidth=0.9, linestyle="--")
        ax.set_yticks(range(len(names)), [DISPLAY[key] for key in names])
        ax.invert_yaxis()
        ax.set(title=title, xlabel=xlabel)
        ax.grid(axis="x", alpha=0.2)
        handles = [
            Line2D(
                [], [], color=color, marker="o", linestyle="none", label=f"Seed {seed}"
            )
            for seed, color in seed_colors.items()
        ]
        handles.extend(
            (
                Line2D(
                    [],
                    [],
                    color="black",
                    marker="D",
                    linestyle="none",
                    label="Equal-seed mean",
                ),
                Line2D(
                    [], [], color="#777777", linestyle="--", label="Practical margin"
                ),
            )
        )
        ax.legend(
            handles=handles,
            loc="upper center",
            bbox_to_anchor=(0.5, -0.20),
            ncol=len(handles),
            fontsize=8,
            frameon=False,
        )
        save(figure, filename)

    paired_plot(
        "selector",
        (*SELECTORS[1:], "random_average"),
        "selector_step80.png",
        "Step 80 matched adaptive selectors",
        "Repro minus reference (nats/token)",
    )
    paired_plot(
        "ablation",
        SELECTORS,
        "adaptive_tail.png",
        "Step 80 residual-tail ablation",
        "Adaptive plus tail minus tail only (nats/token)",
    )

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4))
    for ax, family, names, title in (
        (
            axes[0],
            "selector",
            (*SELECTORS[1:], "random_average"),
            "Repro minus reference",
        ),
        (axes[1], "ablation", SELECTORS, "Adaptive plus tail minus tail only"),
    ):
        for index, name in enumerate(names):
            rows = sorted(
                (
                    r
                    for r in summaries
                    if r["family"] == family and r["contrast"] == name
                ),
                key=lambda row: row["step"],
            )
            ax.plot(
                [r["step"] for r in rows],
                [
                    float("nan")
                    if r["equal_seed_mean"] is None
                    else r["equal_seed_mean"]
                    for r in rows
                ],
                color=COLORS[index],
                marker="o",
                label=DISPLAY[name],
            )
        ax.axhline(0, color="black", linewidth=0.9)
        ax.axhline(-config["margin"], color="#777777", linewidth=0.9, linestyle="--")
        ax.set(
            xticks=sorted(config["endpoints"].values()),
            xlabel="Continuation update",
            ylabel="Equal-seed Δ (nats/token)",
            title=title,
        )
        ax.legend(fontsize=8)
        ax.grid(alpha=0.2)
    save(fig, "endpoints.png")

    fig, ax = plt.subplots(figsize=(8, 4.3))
    modes = ("adaptive", "tail_only", "first_order", "adamw")
    for index, mode in enumerate(modes):
        memory = [
            r["memory"][str(config["endpoints"]["primary"])]
            for r in runs.values()
            if r["spec"]["mode"] == mode and r["status"] == "valid"
        ]
        if memory:
            components = {
                "Selected moments/counters": "selected_state_bytes",
                "Fixed bases": "basis_bytes",
                "Common AdamW tensors": "common_state_bytes",
            }
            left = 0.0
            for color, (title, key) in zip(COLORS, components.items(), strict=False):
                width = memory[0][key] / 1024
                ax.barh(
                    index,
                    width,
                    left=left,
                    color=color,
                    label=title if index == 0 else None,
                )
                left += width
            ax.text(
                left + 5,
                index,
                f"{memory[0]['total_state_bytes']:,} B",
                va="center",
                fontsize=9,
            )
    ax.set_yticks(
        range(len(modes)),
        [
            "Projected adaptive",
            "Residual tail only",
            "Hybrid first-order",
            "Full AdamW",
        ],
    )
    ax.invert_yaxis()
    ax.set(
        xlabel="Persistent optimizer storage (KiB)",
        title="Actual optimizer tensors after step 80",
        xlim=(0, ax.get_xlim()[1] * 1.11),
    )
    if ax.get_legend_handles_labels()[0]:
        ax.legend(loc="upper right", fontsize=8)
    save(fig, "memory.png")

    fig, axes = plt.subplots(2, 1, figsize=(9, 8), sharey=True)
    for key, group in groups.items():
        if any(run["status"] != "valid" for run in group):
            continue
        x = list(accumulate(equal_seed(group, "training", "update_compute_seconds")))
        y = equal_seed(group, "training", "train_loss")
        smoothed = [fmean(y[max(0, i - 7) : i + 1]) for i in range(len(y))]
        ax = axes[int(key.endswith("tail_only"))]
        ax.plot(x, smoothed, **_arm_style(key), label=label(key))
    for ax, title in zip(
        axes,
        ("Adaptive selectors and references", "Residual-tail-only variants"),
        strict=True,
    ):
        ax.set(
            title=title,
            xlabel="Cumulative update compute (s)",
            ylabel="Training loss, trailing 8 updates (nats/token)",
        )
        ax.grid(alpha=0.2)
        if ax.get_legend_handles_labels()[0]:
            ax.legend(ncol=2, fontsize=8)
    save(fig, "training_compute.png")
