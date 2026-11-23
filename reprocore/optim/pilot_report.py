"""Serialize and plot measured fixed-subspace training results."""

import csv
import json
from pathlib import Path
from statistics import mean

from reprocore.analysis.reproducibility import write_report

from .pilot import METHODS

LABELS = {
    "reproducibility": "Reproducibility-selected",
    "energy_pooled": "Pooled-energy-selected",
    "restarted_adamw": "Restarted full AdamW",
}


def summarize(arms: dict) -> dict:
    reference = arms[METHODS[-1]]["memory_final"]["total_state_bytes"]
    summary = {}
    for method, result in arms.items():
        train, validation = result["training"], result["validation"]
        memory = result["memory_final"]
        summary[method] = {
            "initial_validation_loss": validation[0]["loss"],
            "final_validation_loss": validation[-1]["loss"],
            "validation_loss_change": validation[-1]["loss"] - validation[0]["loss"],
            "validation_target_tokens": validation[-1]["target_tokens"],
            "first_train_loss": train[0]["train_loss"],
            "last_train_loss": train[-1]["train_loss"],
            "mean_train_loss": mean(row["train_loss"] for row in train),
            "mean_optimizer_seconds": mean(row["optimizer_seconds"] for row in train),
            "mean_step_seconds": mean(
                row["step_excluding_diagnostics_and_validation_seconds"]
                for row in train
            ),
            "model_parameter_bytes": result["model_parameter_bytes"],
            **{key: value for key, value in memory.items() if key != "parameters"},
            "reduction_vs_full_adamw_percent": 100
            * (reference - memory["total_state_bytes"])
            / reference,
            "exact_resume_verified": result["exact_resume_verified"],
        }
    repro, pooled, full = (summary[method] for method in METHODS)
    return {
        "schema_version": 1,
        "interpretation": "Single warm-start seed and frozen training schedule. The two projected methods are state-matched. Full AdamW has a higher persistent state budget and starts with fresh moments.",
        "arms": summary,
        "reproducibility_minus_pooled_final_validation_loss": (
            repro["final_validation_loss"] - pooled["final_validation_loss"]
        ),
        "projected_minus_full_reference_final_validation_loss": {
            method: summary[method]["final_validation_loss"]
            - full["final_validation_loss"]
            for method in METHODS[:2]
        },
    }


def _csv(path: Path, rows: list[dict]) -> None:
    with path.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_results(output: Path, arms: dict) -> dict:
    summary = summarize(arms)
    write_report(output / "summary.json", summary)
    write_report(output / "raw_results.json", {"schema_version": 1, "arms": arms})
    _csv(
        output / "training.csv",
        [
            {
                "method": method,
                **row,
                "window_indices": json.dumps(row["window_indices"]),
            }
            for method, arm in arms.items()
            for row in arm["training"]
        ],
    )
    _csv(
        output / "validation.csv",
        [
            {"method": method, **row}
            for method, arm in arms.items()
            for row in arm["validation"]
        ],
    )
    _csv(
        output / "state_memory.csv",
        [{"method": method, **row} for method, row in summary["arms"].items()],
    )
    _plot(output / "plots", arms, summary)
    return summary


def _plot(output: Path, arms: dict, summary: dict) -> None:
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    output.mkdir()
    colors = ("#17677f", "#a85228", "#625083")
    fig = Figure(figsize=(10, 4), layout="constrained")
    FigureCanvasAgg(fig)
    train_ax, val_ax = fig.subplots(1, 2)
    for (method, arm), color in zip(arms.items(), colors, strict=True):
        train, validation = arm["training"], arm["validation"]
        train_ax.plot(
            [r["step"] for r in train],
            [r["train_loss"] for r in train],
            label=LABELS[method],
            color=color,
            linewidth=1.3,
        )
        val_ax.plot(
            [r["step"] for r in validation],
            [r["loss"] for r in validation],
            color=color,
            marker="o",
            markersize=4,
        )
    train_ax.set_title("Training minibatch loss")
    val_ax.set_title("Token-weighted validation loss")
    for ax in (train_ax, val_ax):
        ax.set_xlabel("Continuation step")
        ax.set_ylabel("Cross-entropy (nats/token)")
        ax.grid(alpha=0.2)
    train_ax.legend(fontsize=8)
    fig.savefig(output / "loss_trajectories.png", dpi=160)

    fig = Figure(figsize=(8, 4), layout="constrained")
    FigureCanvasAgg(fig)
    ax = fig.subplots()
    rows = list(summary["arms"].values())
    labels = [LABELS[method] for method in summary["arms"]]
    left = [0.0] * len(rows)
    for key, label, color in (
        ("common_state_bytes", "Common AdamW state", "#407889"),
        ("selected_state_bytes", "Selected moments and counters", "#ae6240"),
        ("basis_bytes", "Fixed bases", "#8e75a3"),
    ):
        widths = [row[key] / 1024 for row in rows]
        ax.barh(labels, widths, left=left, label=label, color=color)
        left = [a + b for a, b in zip(left, widths, strict=True)]
    ax.invert_yaxis()
    ax.set_xlabel("Persistent optimizer tensor storage (KiB)")
    ax.legend(loc="lower right", fontsize=8)
    ax.set_title("Measured optimizer state after the final update")
    fig.savefig(output / "optimizer_memory.png", dpi=160)
