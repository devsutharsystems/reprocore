"""Render Task 019 figures from the hash-checked derived evidence CSVs."""

import argparse
import csv
import io
import json
from hashlib import sha256
from pathlib import Path

from audit_memory_accuracy_tradeoff import (
    PUBLIC,
    ROOT,
    digest,
    json_bytes,
    write_exports,
)
from matplotlib import pyplot as plt
from matplotlib.ticker import StrMethodFormatter

plt.switch_backend("Agg")

FIGURES = Path("docs/figures")
BLUE = "#1c6481"
ORANGE = "#a44d25"
DARK = "#222e39"
GRAY = "#9ca8b2"
MODES = {
    "adamw": "Full AdamW",
    "adaptive": "Projected adaptive",
    "tail_only": "Residual tail only",
    "first_order": "Hybrid first order",
}
METHODS = {
    "adamw": "Full AdamW",
    "reproducibility-adaptive": "Reproducibility",
    "energy_pooled-adaptive": "Pooled energy",
    "random_R1-adaptive": "Random R1",
    "random_R2-adaptive": "Random R2",
    "random_average-adaptive": "Random mean",
    "reproducibility-tail_only": "Repro tail only",
    "first_order-0.003": "First order 0.003",
    "first_order-0.010": "First order 0.010",
    "first_order-0.030": "First order 0.030",
}


def memory(rows):
    fig, ax = plt.subplots(figsize=(8.0, 3.25), layout="constrained")
    left = [0] * len(rows)
    labels = [MODES[row["mode"]] for row in rows]
    for fields, label, color in (
        (("common_adamw_bytes",), "Common AdamW", "#778796"),
        (
            (
                "selected_first_moment_bytes",
                "selected_second_moment_bytes",
                "selected_step_counter_bytes",
                "selected_other_bytes",
            ),
            "Selected moments and counters",
            BLUE,
        ),
        (("fixed_basis_bytes",), "Fixed bases", ORANGE),
    ):
        widths = [sum(int(row[f]) for f in fields) for row in rows]
        ax.barh(labels, widths, left=left, color=color, height=0.55, label=label)
        left = [a + b for a, b in zip(left, widths, strict=True)]
    for i, size in enumerate(left):
        ax.text(size + 10500, i, f"{size:,}", va="center")
    ax.set(
        xlim=(0, 815000),
        xlabel="Persistent optimizer-state bytes",
        title="Persistent optimizer tensors at update 80",
    )
    ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    ax.invert_yaxis()
    ax.legend(loc="lower right", frameon=False, fontsize=8)
    return fig


def matched_endpoints(rows):
    methods = (
        "adamw",
        "reproducibility-adaptive",
        "energy_pooled-adaptive",
        "random_average-adaptive",
        "reproducibility-tail_only",
        "first_order-0.030",
    )
    matched = [r for r in rows if r["scope"] == "matched_block"]
    seeds = sorted({r["seed"] for r in matched})
    fig, axes = plt.subplots(
        1,
        len(seeds),
        figsize=(10.8, 3.55),
        sharex=True,
        sharey=True,
        layout="constrained",
    )
    for ax, seed in zip(axes, seeds, strict=True):
        for plan, dy, color, marker in (
            ("A", -0.11, BLUE, "o"),
            ("B", 0.11, ORANGE, "D"),
        ):
            lookup = {
                r["method"]: float(r["loss_nats_per_token"])
                for r in matched
                if (r["seed"], r["plan"]) == (seed, plan)
            }
            ax.scatter(
                [lookup[m] for m in methods],
                [i + dy for i in range(len(methods))],
                s=30,
                c=color,
                marker=marker,
                label=f"Plan {plan}",
                zorder=3,
            )
        ax.set(
            title=f"Initialization {seed}",
            xlim=(2.64, 2.91),
            xticks=[2.65, 2.75, 2.85, 2.90],
        )
    axes[0].set_yticks(range(len(methods)), [METHODS[m] for m in methods])
    axes[0].invert_yaxis()
    axes[-1].legend(frameon=False, loc="lower left", fontsize=8)
    fig.suptitle("Step-80 validation loss within matched warm starts")
    fig.supxlabel("Validation loss (nats/token, zoomed axis)")
    return fig


def frontier(rows):
    aggregate = [r for r in rows if r["scope"] == "equal_seed_aggregate"]
    fig, ax = plt.subplots(figsize=(8.0, 3.75), layout="constrained")
    for flag, name, color, marker in (
        ("False", "Dominated in this aggregate", GRAY, "x"),
        ("True", "Nondominated in this aggregate", BLUE, "o"),
    ):
        group = [r for r in aggregate if r["frontier"] == flag]
        ax.scatter(
            [int(r["optimizer_state_bytes"]) for r in group],
            [float(r["loss_nats_per_token"]) for r in group],
            c=color,
            marker=marker,
            label=name,
            zorder=3,
        )
        if flag == "True":
            for row in group:
                dx, dy = {
                    "adamw": (-10, 8),
                    "first_order-0.030": (0, 11),
                    "reproducibility-adaptive": (14, -9),
                }[row["method"]]
                ax.annotate(
                    METHODS[row["method"]],
                    (
                        int(row["optimizer_state_bytes"]),
                        float(row["loss_nats_per_token"]),
                    ),
                    xytext=(dx, dy),
                    textcoords="offset points",
                    ha="right" if dx < 0 else "left",
                    color=DARK,
                    fontsize=9,
                )
    ax.set(
        xlabel="Persistent optimizer-state bytes",
        ylabel="Step-80 loss (nats/token, zoomed axis)",
        title="Memory and loss across three model seeds (descriptive)",
        xlim=(0, 780000),
        ylim=(2.726, 2.84),
    )
    ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    ax.legend(loc="upper right", frameon=False, fontsize=8)
    return fig


def deltas(rows, summary):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.0), layout="constrained")
    comparators = [r["comparator"] for r in summary if r["step"] == "80"]
    for ax, panel, title in zip(
        axes,
        (comparators[:4], comparators[4:]),
        ("State-matched selectors", "Lower- and higher-state controls"),
        strict=True,
    ):
        ax.axvline(0, color=DARK, lw=0.8)
        for step, dy, color, marker in (
            ("40", -0.12, BLUE, "o"),
            ("80", 0.12, ORANGE, "D"),
        ):
            for i, method in enumerate(panel):
                values = [
                    float(r["delta"])
                    for r in rows
                    if (r["step"], r["comparator"]) == (step, method)
                ]
                center = next(
                    float(r["equal_seed_mean"])
                    for r in summary
                    if (r["step"], r["comparator"]) == (step, method)
                )
                ax.scatter(
                    values, [i + dy] * len(values), s=19, color=color, alpha=0.36
                )
                ax.scatter(
                    center,
                    i + dy,
                    s=41,
                    color=color,
                    marker=marker,
                    edgecolor="white",
                    lw=0.5,
                    label=f"Step {step} mean" if i == 0 else None,
                    zorder=3,
                )
        ax.set(
            yticks=range(len(panel)),
            yticklabels=[METHODS[m] for m in panel],
            title=title,
            ylim=(len(panel) - 0.5, -0.5),
        )
    axes[0].set_xlim(-0.020, 0.004)
    axes[1].set_xlim(-0.038, 0.086)
    axes[1].legend(loc="upper right", frameon=False, fontsize=8)
    fig.suptitle("Matched loss differences at both prespecified endpoints")
    fig.supxlabel("Reproducibility − comparator (nats/token, separate panel scales)")
    return fig


def compute(rows):
    fig, (ax, cal) = plt.subplots(
        1,
        2,
        figsize=(11.3, 4.0),
        gridspec_kw={"width_ratios": [1.55, 1]},
        layout="constrained",
    )
    methods = (
        "adamw",
        "reproducibility-adaptive",
        "energy_pooled-adaptive",
        "random_R1-adaptive",
        "random_R2-adaptive",
        "reproducibility-tail_only",
        "first_order-0.030",
    )
    lookup = {
        (r["method"], r["metric"]): float(r["seconds"]) * 1000
        for r in rows
        if r["scope"] == "method_per_update"
    }
    left = [0.0] * len(methods)
    for metric, label, color in (
        ("forward_backward_seconds", "Forward + backward", "#778796"),
        ("clipping_seconds", "Clipping", ORANGE),
        ("optimizer_seconds", "Optimizer call", BLUE),
    ):
        values = [lookup[m, metric] for m in methods]
        ax.barh(
            [METHODS[m] for m in methods],
            values,
            left=left,
            color=color,
            label=label,
            height=0.55,
        )
        left = [a + b for a, b in zip(left, values, strict=True)]
    ax.set(
        xlabel="Measured milliseconds per update",
        title="CPU update timing",
        xlim=(0, 5.7),
        ylim=(len(methods) - 0.4, -0.6),
    )
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="outside lower center", frameon=False, fontsize=8, ncols=3
    )
    sums = {
        r["metric"]: float(r["seconds"]) * 1000
        for r in rows
        if r["scope"] == "calibration_total"
    }
    labels = [
        "Gradient extraction",
        "Joint SVD + basis",
        "Calibration audit",
        "Random bases",
    ]
    values = [
        sums["gradient_a_seconds"] + sums["gradient_b_seconds"],
        sums["joint_selection_seconds"],
        sums["selection_audit_seconds"],
        sums["random_basis_generation_seconds"],
    ]
    cal.barh(labels, values, color=["#778796", BLUE, "#778796", ORANGE], height=0.55)
    for i, value in enumerate(values):
        cal.text(value + 4, i, f"{value:.1f}", va="center", fontsize=8)
    cal.set(
        xlabel="Total milliseconds across six jobs each",
        title="Shared setup measurements",
        xlim=(0, 187),
    )
    cal.invert_yaxis()
    fig.suptitle("Recorded Task 018 CPU timing")
    return fig


def render(root):
    evidence = root / PUBLIC
    index = json.loads((evidence / "evidence_provenance.json").read_bytes())[
        "data_files_sha256"
    ]
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.alpha": 0.23,
            "grid.linewidth": 0.6,
            "axes.labelcolor": DARK,
            "text.color": DARK,
            "xtick.color": DARK,
            "ytick.color": DARK,
        }
    )
    files, provenance = {}, {}
    for name, plot, inputs in (
        ("task019_optimizer_state.png", memory, ("optimizer_memory_comparison.csv",)),
        (
            "task019_matched_step80.png",
            matched_endpoints,
            ("task018_pareto_step80.csv",),
        ),
        ("task019_memory_loss_frontier.png", frontier, ("task018_pareto_step80.csv",)),
        (
            "task019_paired_endpoints.png",
            deltas,
            ("task018_matched_deltas.csv", "task018_loss_summary.csv"),
        ),
        ("task019_compute.png", compute, ("task018_compute.csv",)),
    ):
        hashes, tables = {}, []
        for item in inputs:
            path = evidence / item
            hashes[item] = digest(path)
            if hashes[item] != index[item]:
                raise ValueError(f"Evidence hash differs for {item}")
            tables.append(list(csv.DictReader(path.read_text().splitlines())))
        figure = plot(*tables)
        with io.BytesIO() as stream:
            figure.savefig(
                stream,
                format="png",
                dpi=140,
                metadata={"Software": "ReproCore Task 019"},
            )
            files[name] = stream.getvalue()
        plt.close(figure)
        provenance[name] = {
            "data_sha256": hashes,
            "png_sha256": sha256(files[name]).hexdigest(),
        }
    files["task019_figure_sources.json"] = json_bytes(provenance)
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check", action="store_true", help="compare generated PNG bytes"
    )
    args = parser.parse_args()
    try:
        files = render(ROOT)
        if args.check:
            if any(
                (ROOT / FIGURES / name).read_bytes() != content
                for name, content in files.items()
            ):
                raise ValueError("Task 019 figure or manifest differs")
        else:
            write_exports(ROOT, FIGURES, files)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")
    print("Verified source CSV hashes for five Task 019 figures.")


if __name__ == "__main__":
    main()
