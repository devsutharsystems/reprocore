"""Descriptive, seed-weighted analysis and measured Task 013 exports."""

import csv
import json
from itertools import product
from statistics import mean, median, stdev

from reprocore.analysis.reproducibility import write_report

from .optimizer_study import PROJECTED, REFERENCE, pilot

COLORS = {
    PROJECTED[0]: "#226b80",
    PROJECTED[1]: "#ba5b29",
    REFERENCE: "#68667c",
}
LABELS = {
    PROJECTED[0]: "Reproducibility",
    PROJECTED[1]: "Pooled energy",
    REFERENCE: "Restarted full AdamW",
}


def _endpoint(run, step):
    matches = [r["loss"] for r in run["validation"] if r["step"] == step]
    return matches[0] if run["status"] == "valid" and len(matches) == 1 else None


def _aligned(a, b):
    return (
        a["initial_model_tensor_sha256"] == b["initial_model_tensor_sha256"]
        and a["identity"]["schedule_sha256"] == b["identity"]["schedule_sha256"]
        and [(row["step"], row["window_indices"]) for row in a["training"]]
        == [(row["step"], row["window_indices"]) for row in b["training"]]
        and [(row["step"], row["target_tokens"]) for row in a["validation"]]
        == [(row["step"], row["target_tokens"]) for row in b["validation"]]
        and _endpoint(a, 0) == _endpoint(b, 0)
    )


def block_results(design, runs, endpoint):
    blocks = []
    for block in design:
        arms = {method: runs[key] for method, key in block["runs"].items()}
        failures = {
            method: run["failure"]
            for method, run in arms.items()
            if run["status"] != "valid"
        }
        final = {method: _endpoint(run, endpoint) for method, run in arms.items()}
        initial = {method: _endpoint(run, 0) for method, run in arms.items()}
        repro, pooled = (arms[m] for m in PROJECTED)
        pair_failures = []
        if all(final[method] is not None for method in PROJECTED):
            if not _aligned(repro, pooled) or (
                repro["identity"]["calibration_sha256"]
                != pooled["identity"]["calibration_sha256"]
            ):
                pair_failures.append(
                    {
                        "code": "pairing_mismatch",
                        "detail": "initialization, calibration, schedule or evaluation differs",
                    }
                )
            if any(
                repro[key] != pooled[key]
                for key in (
                    "memory_at_step_zero",
                    "memory_after_first_step",
                    "memory_final",
                )
            ):
                pair_failures.append(
                    {
                        "code": "state_memory_mismatch",
                        "detail": "projected persistent state schemas differ",
                    }
                )
        else:
            for method in PROJECTED:
                if final[method] is None:
                    pair_failures.append(
                        {
                            "method": method,
                            **failures.get(
                                method,
                                {
                                    "code": "incomplete_training_schedule",
                                    "detail": f"missing step-{endpoint} validation loss",
                                },
                            ),
                        }
                    )
        delta = None if pair_failures else final[PROJECTED[0]] - final[PROJECTED[1]]
        reference = arms[REFERENCE]
        gaps = {}
        for method in PROJECTED:
            if final[method] is not None and final[REFERENCE] is not None:
                if (
                    _aligned(arms[method], reference)
                    and arms[method]["memory_final"]["common_state_bytes"]
                    == reference["memory_final"]["common_state_bytes"]
                ):
                    gaps[method] = final[method] - final[REFERENCE]
                else:
                    failures[REFERENCE] = {
                        "code": "reference_pairing_mismatch",
                        "detail": "reference schedule, initialization, evaluation or common-state size differs",
                    }
        blocks.append(
            {
                **block,
                "status": "valid" if delta is not None else "invalid",
                "delta_repro_minus_pooled": delta,
                "winner": None
                if delta is None
                else (
                    PROJECTED[0] if delta < 0 else PROJECTED[1] if delta > 0 else "tie"
                ),
                "initial_validation_loss": initial,
                "final_validation_loss": final,
                "initial_minus_final": {
                    m: initial[m] - final[m]
                    if initial[m] is not None and final[m] is not None
                    else None
                    for m in arms
                },
                "projected_minus_reference": gaps,
                "arm_statuses": {method: arm["status"] for method, arm in arms.items()},
                "failures": failures,
                "pair_failures": pair_failures,
            }
        )
    return blocks


def _counts(values):
    return {
        "reproducibility_wins": sum(v < 0 for v in values),
        "pooled_energy_wins": sum(v > 0 for v in values),
        "ties": sum(v == 0 for v in values),
    }


def aggregate(protocol, blocks):
    delta_key = "delta_repro_minus_pooled"
    seeds = [c["initialization_seed"] for c in protocol["checkpoints"]]
    plans, schedules = (
        list(protocol[key][field])
        for key, field in (
            ("selection", "plans"),
            ("continuation", "schedules"),
        )
    )
    by_seed, sensitivity = [], []
    for seed in seeds:
        rows = [b for b in blocks if b["initialization_seed"] == seed]
        values = [b[delta_key] for b in rows if b["status"] == "valid"]
        by_seed.append(
            {
                "initialization_seed": seed,
                "block_count": len(rows),
                "valid_pairs": len(values),
                "mean_delta": mean(values) if values else None,
                **_counts(values),
                "blocks": [
                    {
                        key: b[key]
                        for key in (
                            "block_id",
                            "plan",
                            "schedule",
                            "status",
                            delta_key,
                            "pair_failures",
                        )
                    }
                    for b in rows
                ],
            }
        )
        cells = {(b["plan"], b["schedule"]): b[delta_key] for b in rows}
        for factor, fixed_values, (left, right) in (
            ("calibration", schedules, plans),
            ("schedule", plans, schedules),
        ):
            for fixed in fixed_values:
                a, b = (
                    (cells.get((left, fixed)), cells.get((right, fixed)))
                    if factor == "calibration"
                    else (cells.get((fixed, left)), cells.get((fixed, right)))
                )
                sensitivity.append(
                    {
                        "initialization_seed": seed,
                        "varying_factor": factor,
                        "fixed_level": fixed,
                        "first_level": left,
                        "second_level": right,
                        "first_delta": a,
                        "second_delta": b,
                        "second_minus_first": None if a is None or b is None else b - a,
                    }
                )
    valid = [e for e in blocks if e["status"] == "valid"]
    values = [b[delta_key] for b in valid]
    seed_means = [s["mean_delta"] for s in by_seed if s["mean_delta"] is not None]
    complete_seeds = [
        s["mean_delta"]
        for s in by_seed
        if s["valid_pairs"] == len(plans) * len(schedules)
    ]
    common_cells = [
        (plan, schedule)
        for plan, schedule in product(plans, schedules)
        if {
            b["initialization_seed"]
            for b in valid
            if b["plan"] == plan and b["schedule"] == schedule
        }
        == set(seeds)
    ]
    balanced = (
        [
            mean(
                b[delta_key]
                for b in valid
                if b["initialization_seed"] == seed
                and (b["plan"], b["schedule"]) in common_cells
            )
            for seed in seeds
        ]
        if common_cells
        else []
    )
    available = len(seed_means) == len(seeds)
    n_planned = len(seeds) * len(plans) * len(schedules)
    return {
        "primary": {
            "status": "complete"
            if len(valid) == n_planned
            else "incomplete"
            if available
            else "unavailable",
            "independent_models": len(seeds),
            "models_with_valid_pairs": len(seed_means),
            "frozen_blocks": n_planned,
            "reported_blocks": len(blocks),
            "attempted_blocks": sum(
                any(b["arm_statuses"][m] != "blocked" for m in PROJECTED)
                for b in blocks
            ),
            "calibration_blocked_blocks": sum(
                all(b["arm_statuses"][m] == "blocked" for m in PROJECTED)
                for b in blocks
            ),
            "valid_blocks": len(valid),
            "invalid_blocks": len(blocks) - len(valid),
            "equal_seed_mean_delta": mean(seed_means) if available else None,
            "sample_sd_across_seed_means": stdev(seed_means)
            if available and len(seed_means) > 1
            else None,
            "mean_block_delta": mean(values) if values else None,
            "median_block_delta": median(values) if values else None,
            "best_block": min(valid, key=lambda b: b[delta_key])["block_id"]
            if valid
            else None,
            "worst_block": max(valid, key=lambda b: b[delta_key])["block_id"]
            if valid
            else None,
            **_counts(values),
        },
        "by_seed": by_seed,
        "factor_sensitivity": sensitivity,
        "incomplete_sensitivity": {
            "pooled_available_pair_mean": mean(values) if values else None,
            "complete_seed_ids": [
                s["initialization_seed"]
                for s in by_seed
                if s["valid_pairs"] == len(plans) * len(schedules)
            ],
            "complete_seed_mean": mean(complete_seeds) if complete_seeds else None,
            "common_cells": [{"plan": p, "schedule": s} for p, s in common_cells],
            "common_cell_equal_seed_mean": mean(balanced) if balanced else None,
        },
    }


def _memory_flat(memory):
    return {
        "total_optimizer_state_bytes": memory["total_state_bytes"],
        "fixed_basis_bytes": memory["basis_bytes"],
        **{
            f"{path}_{key}_bytes": sum(
                row["tensors"][key]["storage_bytes"]
                for row in memory["parameters"].values()
                if row["path"] == path
            )
            for path in ("selected", "common")
            for key in ("exp_avg", "exp_avg_sq", "step")
        },
    }


def _csv(path, rows, fields=None):
    fields = fields or list(dict.fromkeys(key for row in rows for key in row))
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    key: json.dumps(value, allow_nan=False)
                    if isinstance(value, (dict, list))
                    else value
                    for key, value in row.items()
                }
            )


def _run_exports(raw, endpoint):
    summaries, memory, training, validation = [], [], [], []
    for identifier, run in raw["runs"].items():
        identity = run["identity"]
        keys = {
            k: identity[k]
            for k in ("run_id", "initialization_seed", "plan", "schedule", "method")
        }
        training.extend({**keys, **r} for r in run["training"])
        validation.extend({**keys, **r} for r in run["validation"])
        initial, final = _endpoint(run, 0), _endpoint(run, endpoint)
        ref_id = next(
            block["runs"][REFERENCE]
            for block in raw["blocks"]
            if identifier in block["runs"].values()
        )
        ref = raw["runs"][ref_id]
        measured = run.get("memory_final")
        reference_memory = ref.get("memory_final")
        summaries.append(
            {
                **keys,
                "status": run["status"],
                "failure": run.get("failure"),
                "initial_validation_loss": initial,
                "final_validation_loss": final,
                "validation_loss_improvement": initial - final
                if initial is not None and final is not None
                else None,
                "model_parameter_bytes": run.get("model_parameter_bytes"),
                "persistent_optimizer_state_bytes": measured["total_state_bytes"]
                if measured
                else None,
                "reduction_vs_reference_percent": (
                    100
                    * (
                        1
                        - measured["total_state_bytes"]
                        / reference_memory["total_state_bytes"]
                    )
                    if measured and reference_memory
                    else None
                ),
                "mean_optimizer_seconds": mean(
                    r["optimizer_seconds"] for r in run["training"]
                )
                if run["training"]
                else None,
                "mean_training_step_seconds": mean(
                    r["step_excluding_diagnostics_and_validation_seconds"]
                    for r in run["training"]
                )
                if run["training"]
                else None,
                "wall_seconds": run.get("wall_seconds"),
                "process_peak_rss_bytes": run.get("process_peak_rss_bytes"),
                "fresh_optimizer_state_verified": run.get(
                    "fresh_optimizer_state_verified"
                ),
                "replay_verified": run["replay"]["verified"]
                if run.get("replay")
                else None,
                "profile_prefix_verified": run.get("profile_prefix_verified"),
            }
        )
        for key in ("memory_at_step_zero", "memory_after_first_step", "memory_final"):
            if key in run:
                memory.append({**keys, "measurement": key, **_memory_flat(run[key])})
    return summaries, memory, training, validation


def export_study(output, protocol, raw):
    result = aggregate(protocol, raw["blocks"])
    summaries, memory, training, validation = _run_exports(
        raw, protocol["primary"]["endpoint"]
    )
    summary = {
        **result,
        "runs": summaries,
        "memory": memory,
        "calibrations": raw["calibrations"],
        "unique_run_counts": {
            status: sum(r["status"] == status for r in summaries)
            for status in ("valid", "invalid", "blocked")
        },
        "reference_runs": [r["run_id"] for r in summaries if r["method"] == REFERENCE],
    }
    write_report(output / "summary.json", summary)
    for name, rows in (
        ("blocks", raw["blocks"]),
        ("by_seed", result["by_seed"]),
        ("factor_sensitivity", result["factor_sensitivity"]),
        ("runs", summaries),
        ("state_memory", memory),
        ("training", training),
        ("validation", validation),
        ("primary", [result["primary"]]),
        (
            "calibration_runtime",
            [
                {
                    "calibration_id": name,
                    "status": value["status"],
                    "failure": value.get("failure"),
                    "wall_seconds": value["wall_seconds"],
                    "process_peak_rss_bytes": value["process_peak_rss_bytes"],
                    **value.get("selection_timings", {}),
                }
                for name, value in raw["calibrations"].items()
            ],
        ),
    ):
        _csv(output / f"{name}.csv", rows)
    plot_study(output / "plots", protocol, raw, summary)
    return summary


def plot_study(output, protocol, raw, summary):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output.mkdir()
    blocks = raw["blocks"]
    delta_key = "delta_repro_minus_pooled"
    seeds = [s["initialization_seed"] for s in summary["by_seed"]]
    valid = [b[delta_key] for b in blocks if b["status"] == "valid"]
    limit = max((abs(v) for v in valid), default=0.0) * 1.2 or 0.01
    end = protocol["primary"]["endpoint"]

    def save(figure, name):
        figure.savefig(output / f"{name}.png", dpi=150)
        plt.close(figure)

    cells = list(
        product(protocol["selection"]["plans"], protocol["continuation"]["schedules"])
    )
    lookup = {(b["initialization_seed"], b["plan"], b["schedule"]): b for b in blocks}
    fig, axes = plt.subplots(
        len(seeds),
        len(cells),
        figsize=(13, 2.5 * len(seeds) + 0.6),
        sharex=True,
        sharey=True,
        squeeze=False,
        layout="constrained",
    )
    for y, seed in enumerate(seeds):
        for x, (plan, schedule) in enumerate(cells):
            ax = axes[y][x]
            block = lookup[seed, plan, schedule]
            for method in PROJECTED:
                rows = raw["runs"][block["runs"][method]]["validation"]
                ax.plot(
                    [r["step"] for r in rows],
                    [r["loss"] for r in rows],
                    "o-",
                    ms=3,
                    color=COLORS[method],
                    label=LABELS[method],
                )
            ax.set_title(f"{seed} · {plan}/{schedule}", fontsize=10)
            ax.set_xticks(protocol["continuation"]["evaluation_steps"])
            ax.grid(alpha=0.2)
            if block["status"] != "valid":
                ax.text(
                    0.5,
                    0.94,
                    "Invalid pair",
                    va="top",
                    ha="center",
                    transform=ax.transAxes,
                )
    axes[0][0].legend(fontsize=7)
    fig.supxlabel("Continuation update")
    fig.supylabel("Validation loss (nats/token, shared axis)")
    save(fig, "validation_trajectories")

    fig, ax = plt.subplots(figsize=(8.5, 5.2), layout="constrained")
    y = list(range(len(blocks)))
    for pos, block in zip(y, blocks, strict=True):
        value = block[delta_key]
        if value is not None:
            ax.scatter(
                value, pos, color=COLORS[PROJECTED[0] if value <= 0 else PROJECTED[1]]
            )
        else:
            ax.text(
                0.03, pos, "invalid", transform=ax.get_yaxis_transform(), va="center"
            )
    ax.set(
        yticks=y,
        yticklabels=[
            f"{b['initialization_seed']} · {b['plan']}/{b['schedule']}" for b in blocks
        ],
        xlim=(-limit, limit),
        xlabel=f"Step {end} Δ (reproducibility − pooled energy, nats/token)",
    )
    ax.axvline(0, color="0.4", lw=1)
    ax.grid(axis="x", alpha=0.2)
    ax.invert_yaxis()
    save(fig, "block_final_deltas")

    fig, ax = plt.subplots(figsize=(7.6, 3.6), layout="constrained")
    for i, row in enumerate(summary["by_seed"]):
        value = row["mean_delta"]
        if value is not None:
            ax.barh(
                i, value, color=COLORS[PROJECTED[0] if value <= 0 else PROJECTED[1]]
            )
        ax.text(
            0.02,
            i,
            f"{row['valid_pairs']}/{row['block_count']} pairs",
            va="center",
            transform=ax.get_yaxis_transform(),
            fontsize=9,
        )
    ax.set(
        yticks=range(len(seeds)),
        yticklabels=seeds,
        xlim=(-limit, limit),
        xlabel="Mean paired Δ (nats/token)",
    )
    ax.axvline(0, color="0.4", lw=1)
    ax.invert_yaxis()
    save(fig, "seed_mean_deltas")

    fig, axes = plt.subplots(
        1,
        len(seeds),
        figsize=(3.7 * len(seeds), 3.7),
        squeeze=False,
        layout="constrained",
    )
    for seed, ax in zip(seeds, axes[0], strict=True):
        plans, schedules = (
            list(protocol["selection"]["plans"]),
            list(protocol["continuation"]["schedules"]),
        )
        for plan_idx, plan in enumerate(plans):
            values = [lookup[seed, plan, schedule][delta_key] for schedule in schedules]
            ax.plot(
                schedules,
                values,
                "o-",
                color=("#54458c", "#548343")[plan_idx],
                label=f"Plan {plan}",
            )
        ax.set(title=str(seed), xlabel="Schedule", ylim=(-limit, limit))
        ax.axhline(0, color="0.4", lw=1)
        ax.grid(axis="y", alpha=0.2)
    axes[0][0].legend(fontsize=8)
    fig.supylabel("Paired Δ (nats/token)")
    save(fig, "calibration_by_schedule")

    fig, ax = plt.subplots(figsize=(7.5, 3.8), layout="constrained")
    for i, method in enumerate(pilot.METHODS):
        values = [
            r["persistent_optimizer_state_bytes"]
            for r in summary["runs"]
            if r["method"] == method and r["status"] == "valid"
        ]
        if values:
            ax.scatter(
                [v / 1024 for v in values],
                [i] * len(values),
                color=COLORS[method],
                s=55,
            )
            ax.text(max(values) / 1024 + 10, i, f"{len(values)} runs", va="center")
        else:
            ax.text(5, i, "unavailable", va="center")
    max_kib = (
        max(
            (r["persistent_optimizer_state_bytes"] or 0 for r in summary["runs"]),
            default=0,
        )
        / 1024
    )
    ax.set(
        yticks=range(len(LABELS)),
        yticklabels=LABELS.values(),
        xlim=(0, max_kib * 1.19 + 10),
        xlabel="Persistent optimizer tensor storage including fixed bases (KiB)",
    )
    ax.invert_yaxis()
    ax.grid(axis="x", alpha=0.2)
    save(fig, "optimizer_state_memory")


def _number(value, places=6):
    return "—" if value is None else f"{value:.{places}f}"


def _table(headers, rows):
    def line(values):
        return (
            "| "
            + " | ".join(str(v).replace("|", "\\|").replace("\n", " ") for v in values)
            + " |"
        )

    return [
        line(headers),
        line(["---"] * len(headers)),
        *(line(row) for row in rows),
        "",
    ]


def write_markdown(output, protocol, raw, summary, runtime):
    p = summary["primary"]
    delta = p["equal_seed_mean_delta"]
    conclusion = (
        "The aggregate direction is inconclusive at the frozen endpoint."
        if delta is None or delta == 0
        else "The Task 012 direction repeated in the equal-seed mean."
        if delta < 0
        else "The equal-seed mean reversed the Task 012 direction."
    )
    if p["status"] == "incomplete":
        conclusion += " The estimate uses incomplete pairs."
    lines = [
        "# Task 013 · Controlled multi-seed fixed-subspace optimizer evaluation",
        "",
        (
            f"{conclusion} The step-{protocol['primary']['endpoint']} equal-seed mean Δ was **{_number(delta)}** nats/token, "
            f"with sample SD **{_number(p['sample_sd_across_seed_means'])}** across the seed means. "
            f"Valid projected pairs numbered **{p['valid_blocks']}/{p['frozen_blocks']}** "
            f"with {p['reproducibility_wins']} reproducibility wins, {p['pooled_energy_wins']} pooled-energy wins, and {p['ties']} ties."
        ),
        "",
        protocol["informed_by"],
        "",
        "## Frozen design and verification",
        "",
        f"Starting Git HEAD was `{protocol['git_head']}`. Frozen protocol SHA-256 was `{raw['protocol_sha256']}`.",
        "",
    ]
    lines.extend(
        _table(
            ("Frozen artifact", "SHA-256"),
            (
                (f"[{name}](../{name})", f"`{digest}`")
                for name, digest in protocol["frozen_artifact_sha256"].items()
            ),
        )
    )
    lines.extend(
        _table(
            ("Initialization", "Task 008 shuffle", "Step", "Checkpoint SHA-256"),
            (
                (
                    c["initialization_seed"],
                    c["shuffle_seed"],
                    protocol["source"]["step"],
                    f"`{c['checkpoint_sha256']}`",
                )
                for c in protocol["checkpoints"]
            ),
        )
    )
    data = protocol["dataset"]
    cont = protocol["continuation"]
    settings = cont["training"]
    selection = protocol["selection"]
    model = protocol["model"]
    lines.extend(
        [
            (
                f"The {protocol['model_parameter_count']:,}-parameter Transformer has {model['n_layers']} layers, width {model['d_model']}, "
                f"{model['n_heads']} heads, a {model['vocab_size']}-token byte vocabulary, and dropout {model['dropout']}. "
                "Step-80 architecture, tokenizer, tensors, seed identity, training manifests, and metrics histories were verified. "
                "All arms used warm-started weights and freshly initialized optimizer state."
            ),
            "",
            (
                f"WikiText-2 `{data['source']}` revision `{data['revision']}` had corpus fingerprint "
                f"`{data['corpus_fingerprint']}` and train/validation fingerprint `{data['train_validation_fingerprint']}`. "
                f"The frozen corpus retained up to {data['max_documents_per_split']} articles per partition and "
                f"{data['max_bytes_per_document']:,} bytes per article. The runner used {data['train_windows']:,} eligible train windows "
                f"and evaluated all {data['validation_target_tokens']:,} prepared validation tokens each time. The official test shard stayed unopened."
            ),
            "",
            (
                f"Each arm took {settings['max_steps']} FP32 CPU updates with batch size {cont['batch_size']}, context {cont['context_length']}, "
                f"learning rate {settings['learning_rate']}, weight decay {settings['weight_decay']}, "
                f"betas {tuple(settings['betas'])}, epsilon {settings['epsilon']}, and global clipping {settings['grad_clip_norm']}. "
                f"The projected arms used rank {selection['rank']} of candidate rank {selection['candidate_rank']}, "
                f"tail scale {cont['tail_scale']}, and the same {selection['projection_count']} eligible matrices. "
                f"Validation updates were {', '.join(map(str, cont['evaluation_steps']))}."
            ),
            "",
            selection["procedure"],
            "",
            cont["procedure"],
            "",
            "[Frozen protocol](../protocol.json) · [Run and basis provenance](raw_results.json) · [Frozen block design](../design.json)",
            "",
            "## Step-40 outcomes by block",
            "",
            "Losses and Δ are in nats/token. Improvement is initial minus final loss. Restarted full AdamW is a higher-memory reference. Each seed/schedule reference is shown in both matching plan rows and contributes one unique run.",
            "",
        ]
    )
    repro, pooled = PROJECTED
    rows = []
    for block in raw["blocks"]:
        final = block["final_validation_loss"]
        improvements = block["initial_minus_final"]
        rows.append(
            (
                block["initialization_seed"],
                f"{block['plan']} ({block['calibration_seed']})",
                f"{block['schedule']} ({block['continuation_seed']})",
                _number(block["initial_validation_loss"][repro]),
                _number(final[repro]),
                _number(final[pooled]),
                _number(final[REFERENCE]),
                _number(block["delta_repro_minus_pooled"]),
                " / ".join(_number(improvements[m]) for m in pilot.METHODS),
                " / ".join(
                    _number(block["projected_minus_reference"].get(m))
                    for m in PROJECTED
                ),
                block["status"],
            )
        )
    lines.extend(
        _table(
            (
                "Init.",
                "Plan (seed)",
                "Schedule (seed)",
                "Initial",
                "Repro.",
                "Pooled",
                "AdamW",
                "Δ",
                "Improvement R / P / AdamW",
                "Gap to AdamW R / P",
                "Pair",
            ),
            rows,
        )
    )
    lines.extend(
        _table(
            ("Init.", "Mean Δ", "Valid", "Repro. wins", "Pooled wins", "Ties"),
            (
                (
                    s["initialization_seed"],
                    _number(s["mean_delta"]),
                    f"{s['valid_pairs']}/{s['block_count']}",
                    s["reproducibility_wins"],
                    s["pooled_energy_wins"],
                    s["ties"],
                )
                for s in summary["by_seed"]
            ),
        )
    )
    lines.extend(
        [
            (
                f"Mean and median available block Δ were {_number(p['mean_block_delta'])} and {_number(p['median_block_delta'])}. "
                f"The most favorable Δ for reproducibility was in `{p['best_block']}` and the least favorable was in `{p['worst_block']}`."
            ),
            "",
        ]
    )
    lines.extend(
        _table(
            (
                "Init.",
                "Varying factor",
                "Fixed level",
                "First Δ",
                "Second Δ",
                "Second − first",
            ),
            (
                (
                    r["initialization_seed"],
                    r["varying_factor"],
                    r["fixed_level"],
                    _number(r["first_delta"]),
                    _number(r["second_delta"]),
                    _number(r["second_minus_first"]),
                )
                for r in summary["factor_sensitivity"]
            ),
        )
    )
    if p["status"] != "complete":
        sensitivity = summary["incomplete_sensitivity"]
        lines.extend(
            [
                (
                    f"With incomplete pairs, the pooled available-pair mean was {_number(sensitivity['pooled_available_pair_mean'])}. "
                    f"The complete-seed mean was {_number(sensitivity['complete_seed_mean'])}. "
                    f"The common-cell equal-seed mean was {_number(sensitivity['common_cell_equal_seed_mean'])}. "
                    "The machine-readable summary lists the contributing seeds and common cells."
                ),
                "",
            ]
        )
    lines.extend(
        [
            "[Raw training trajectories](training.csv) · [Raw full validation trajectories](validation.csv) · [Block CSV](blocks.csv) · [Seed summaries](by_seed.csv) · [Aggregate JSON](summary.json)",
            "",
            "![Matched validation trajectories](plots/validation_trajectories.png)",
            "",
            "![Final paired differences](plots/block_final_deltas.png)",
            "",
            "![Mean differences by initialization](plots/seed_mean_deltas.png)",
            "",
            "![Calibration by schedule](plots/calibration_by_schedule.png)",
            "",
            "## Memory, runtime, and reference",
            "",
        ]
    )
    memory_rows = []
    for method in pilot.METHODS:
        observed = {
            tuple(
                r[k]
                for k in (
                    "selected_exp_avg_bytes",
                    "selected_exp_avg_sq_bytes",
                    "selected_step_bytes",
                    "fixed_basis_bytes",
                    "common_exp_avg_bytes",
                    "common_exp_avg_sq_bytes",
                    "common_step_bytes",
                    "total_optimizer_state_bytes",
                )
            )
            for r in summary["memory"]
            if r["method"] == method and r["measurement"] == "memory_final"
        }
        memory_rows.extend(
            (LABELS[method], *(f"{v:,}" for v in record)) for record in sorted(observed)
        )
    lines.extend(
        _table(
            (
                "Arm",
                "Selected first",
                "Selected second",
                "Selected counters",
                "Bases",
                "Common first",
                "Common second",
                "Common counters",
                "Total bytes",
            ),
            memory_rows,
        )
    )
    run_rows = []
    for method in pilot.METHODS:
        measured = [
            r
            for r in summary["runs"]
            if r["method"] == method and r["status"] == "valid"
        ]
        if measured:
            timings = [
                _number(mean(r[key] for r in measured), 4)
                for key in (
                    "mean_optimizer_seconds",
                    "mean_training_step_seconds",
                    "wall_seconds",
                )
            ]
            reductions = [
                r["reduction_vs_reference_percent"]
                for r in measured
                if r["reduction_vs_reference_percent"] is not None
            ]
            run_rows.append(
                (
                    LABELS[method],
                    len(measured),
                    f"{measured[0]['model_parameter_bytes']:,}",
                    _number(mean(reductions) if reductions else None, 3),
                    *timings,
                )
            )
    lines.extend(
        _table(
            (
                "Arm",
                "Valid unique runs",
                "Model bytes",
                "Reduction (%)",
                "Mean optimizer s",
                "Mean training-step s",
                "Mean arm wall s",
            ),
            run_rows,
        )
    )
    lines.extend(
        _table(
            (
                "Unique full AdamW run",
                "Initial",
                "Final",
                "Improvement",
                "State bytes",
                "Mean optimizer s",
                "Mean training-step s",
                "Wall s",
            ),
            (
                (
                    r["run_id"],
                    _number(r["initial_validation_loss"]),
                    _number(r["final_validation_loss"]),
                    _number(r["validation_loss_improvement"]),
                    r["persistent_optimizer_state_bytes"],
                    _number(r["mean_optimizer_seconds"]),
                    _number(r["mean_training_step_seconds"]),
                    _number(r["wall_seconds"]),
                )
                for r in summary["runs"]
                if r["method"] == REFERENCE
            ),
        )
    )
    lines.extend(
        _table(
            (
                "Model / plan",
                "Gradient A s",
                "Gradient B s",
                "Joint selection s",
                "Calibration wall s",
            ),
            (
                (
                    key,
                    *(
                        _number(record.get("selection_timings", {}).get(k), 4)
                        for k in (
                            "gradient_a_seconds",
                            "gradient_b_seconds",
                            "joint_selection_seconds",
                        )
                    ),
                    _number(record["wall_seconds"], 4),
                )
                for key, record in summary["calibrations"].items()
            ),
        )
    )
    lines.extend(
        [
            (
                f"The full process took {runtime['wall_seconds']:.3f} s wall time and "
                f"{runtime['process_cpu_seconds']:.3f} s of process CPU time. "
                f"Peak process RSS was {runtime['process_peak_rss_bytes']:,} bytes "
                f"({runtime['process_peak_rss_bytes'] / 1024**2:.1f} MiB)."
            ),
            "",
            (
                "The optimizer timer covers the update call. Training-step time also includes batch construction, forward, backward, and clipping. "
                "Arm wall time includes validation, audit, and checkpoint work. Phase wall time also includes calibration, replay, and data and export costs. "
                "Both projected methods share one joint calibration per seed and plan. The selector call also computes the legacy average-gradient baseline. "
                "The RSS high-water mark includes transient tensors and process allocations. Optimizer storage and equal update counts measure different quantities from peak memory and computational work."
            ),
            "",
            "[Memory breakdown](state_memory.csv) · [Per-run timing and RSS](runs.csv) · [Calibration timing](calibration_runtime.csv) · [Phase runtime and RSS](runtime.json)",
            "",
            "![Measured optimizer state memory](plots/optimizer_state_memory.png)",
            "",
            "## Execution, failures, and replay",
            "",
            (
                f"Unique run counts were {summary['unique_run_counts']['valid']} valid, {summary['unique_run_counts']['invalid']} invalid, "
                f"and {summary['unique_run_counts']['blocked']} blocked. Of {p['frozen_blocks']} frozen blocks, "
                f"{p['attempted_blocks']} reached projected training, {p['calibration_blocked_blocks']} were blocked by calibration, "
                f"and {p['invalid_blocks']} were invalid for primary aggregation."
            ),
            "",
        ]
    )
    invalid_rows = [
        (r["run_id"], r["status"], r["failure"]["code"], r["failure"]["detail"])
        for r in summary["runs"]
        if r["failure"]
    ]
    invalid_rows.extend(
        (b["block_id"], b["status"], f["code"], f["detail"])
        for b in raw["blocks"]
        for f in b["pair_failures"]
        if "method" not in f
    )
    if invalid_rows:
        lines.extend(
            _table(("Configuration", "Status", "Reason", "Detail"), invalid_rows)
        )
    lines.extend(
        _table(
            ("Replay run", "Resume after", "Through", "Exact", "Replay wall s"),
            (
                (
                    key,
                    replay.get("resumed_after_step"),
                    replay.get("through_step"),
                    replay["verified"],
                    _number(replay.get("wall_seconds")),
                )
                for key, run in raw["runs"].items()
                if (replay := run.get("replay")) is not None
            ),
        )
    )
    lines.extend(
        [
            (
                "Replay restores the Task 012 snapshot schema and compares every saved model and optimizer tensor and each repeated numerical metric exactly. "
                "The Task 008 warm-start files use the historical training checkpoint format and supply model weights. The two loaders retain their existing format and integrity checks."
            ),
            "",
            "[Feasibility profile](../profile/runtime.json) · [Profile replay and basis records](../profile/raw_results.json) · [Full execution and replay records](raw_results.json)",
            "",
            "## Scope of the evidence",
            "",
            (
                "The three initializations are the independent training-seed units. Plans and schedules are crossed repeated conditions within each unit. "
                "The seed means receive equal weight, with descriptive uncertainty from their sample SD. "
                "The comparison measures language-model validation loss at matched projected persistent state storage. Prior gradient-capture scores measure a different endpoint. "
                "The bounded corpus, fixed basis coordinates, short warm-start horizon, shared calibration draws, and three initializations limit generalization. "
                "The AdamW reference uses full moments and a different update mechanism."
            ),
            "",
        ]
    )
    with (output / "report.md").open("x", encoding="utf-8") as stream:
        stream.write("\n".join(lines))
