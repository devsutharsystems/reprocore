"""Render four descriptive figures from the serialized WikiText-2 summary."""

import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
from matplotlib import pyplot as plt

_COLORS = ("#17677f", "#ad4d27")


def _short_name(name: str) -> str:
    _, layer, _, projection, _ = name.split(".")
    names = {"q": "Q", "k": "K", "v": "V", "out": "Out", "up": "Up", "down": "Down"}
    return f"L{layer} {names[projection.removesuffix('_proj')]}"


def _panels(ranks: list[int], title: str, subtitle: str):
    fig, panels = plt.subplots(
        1,
        len(ranks),
        figsize=(4.55 * len(ranks), 5),
        squeeze=False,
        sharey=True,
        layout="constrained",
    )
    fig.suptitle(f"{title}\n{subtitle}", fontsize=12, x=0.02, ha="left")
    for rank, panel in zip(ranks, panels[0], strict=True):
        panel.set_title(f"Rank {rank}", loc="left", fontsize=10, fontweight="bold")
        panel.grid(axis="y", color="#e1e7eb")
        panel.set_axisbelow(True)
        panel.spines[["top", "right"]].set_visible(False)
    return fig, panels[0]


def _intervals(
    panel, x, stats: list[dict], color: str, label: str | None = None
) -> None:
    valid = [
        (position, row) for position, row in zip(x, stats, strict=True) if row["n"]
    ]
    if valid:
        positions, rows = zip(*valid, strict=True)
        panel.vlines(
            positions,
            [r["q10"] for r in rows],
            [r["q90"] for r in rows],
            color=color,
            alpha=0.64,
            linewidth=1.25,
        )
        panel.scatter(
            positions, [r["mean"] for r in rows], s=20, color=color, label=label
        )


def _finish(fig, output_dir: Path, filename: str) -> None:
    fig.savefig(output_dir / filename, dpi=160, facecolor="white")
    plt.close(fig)


def plot_summary(summary_path: Path, output_dir: Path) -> None:
    """Read measured summary data and write overlap, null, change, and energy PNGs."""
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    rows = [r for r in summary["by_checkpoint"] if r["group"] == "matrix"]
    projections = list(dict.fromkeys(r["projection"] for r in rows))
    ranks = list(dict.fromkeys(r["rank"] for r in rows))
    steps = list(dict.fromkeys(r["step"] for r in rows))
    pair_count = rows[0]["pair_count"]
    split = summary["dataset_split"]
    x = np.arange(len(projections))
    labels = [_short_name(name) for name in projections]
    data = {(r["step"], r["rank"], r["projection"]): r for r in rows}
    interval_caption = f"WikiText-2 {split} • {pair_count} matched pairs • Mean and empirical 10th–90th percentiles"
    output_dir.mkdir(exist_ok=False)

    for metric, title, ylabel, filename in (
        (
            "normalized_overlap",
            "Subspace overlap by projection",
            "Normalized projection overlap",
            "subspace_overlap.png",
        ),
        (
            "captured_energy",
            "Captured gradient energy by projection",
            "Fraction of squared gradient energy",
            "captured_energy.png",
        ),
    ):
        fig, panels = _panels(ranks, title, interval_caption)
        for rank, panel in zip(ranks, panels, strict=True):
            for step, offset, color in zip(steps, (-0.15, 0.15), _COLORS, strict=True):
                stats = [data[step, rank, name][metric] for name in projections]
                _intervals(panel, x + offset, stats, color, f"Step {step}")
            panel.set_xticks(x, labels, rotation=55, ha="right", fontsize=8)
            panel.set_ylim(0, 1.03)
        panels[0].set_ylabel(ylabel)
        panels[-1].legend(loc="best", frameon=False)
        _finish(fig, output_dir, filename)

    fig, panels = _panels(
        ranks,
        "Observed overlap versus isotropic null expectation",
        f"WikiText-2 {split} • {pair_count} pairs per matrix/checkpoint • Each point is one matrix at one checkpoint",
    )
    max_null = max(r["expected_null_overlap"]["mean"] or 0 for r in rows)
    limit = max(0.15, max_null * 1.15)
    for rank, panel in zip(ranks, panels, strict=True):
        panel.plot([0, limit], [0, limit], linestyle="--", color="#626e75", linewidth=1)
        for step, color in zip(steps, _COLORS, strict=True):
            subset = [
                data[step, rank, name]
                for name in projections
                if data[step, rank, name]["normalized_overlap"]["n"]
            ]
            panel.scatter(
                [r["expected_null_overlap"]["mean"] for r in subset],
                [r["normalized_overlap"]["mean"] for r in subset],
                alpha=0.65,
                s=27,
                color=color,
                label=f"Step {step}",
            )
        panel.set_xlim(0, limit)
        panel.set_ylim(0, 1.03)
        panel.set_xlabel("Exact expected normalized overlap")
    panels[0].set_ylabel("Observed mean normalized overlap")
    panels[-1].legend(loc="best", frameon=False)
    _finish(fig, output_dir, "observed_vs_null.png")

    fig, panels = _panels(
        ranks,
        f"Overlap change from step {steps[0]} to step {steps[1]}",
        interval_caption,
    )
    deltas = {
        (r["rank"], r["projection"]): r["normalized_overlap"]
        for r in summary["checkpoint_differences"]
        if r["group"] == "matrix"
    }
    for rank, panel in zip(ranks, panels, strict=True):
        panel.axhline(0, linestyle="--", color="#626e75", linewidth=1)
        _intervals(panel, x, [deltas[rank, name] for name in projections], "#575185")
        panel.set_xticks(x, labels, rotation=55, ha="right", fontsize=8)
    panels[0].set_ylabel("Change in normalized overlap")
    _finish(fig, output_dir, "checkpoint_overlap_change.png")
