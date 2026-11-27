"""Task 016 matched results, descriptive summaries and measurement plots."""

from itertools import product
from statistics import mean, stdev

from reprocore.analysis.reproducibility import write_report

from .optimizer_study_report import (
    COLORS,
    LABELS,
    PROJECTED,
    REFERENCE,
    _counts,
    _csv,
    _number,
    _run_exports,
    _table,
    aggregate,
)

DELTA = "delta_repro_minus_pooled"


def summarize(protocol, blocks):
    """Reserve the primary mean for the full grid, with a labeled available case."""
    result = aggregate(protocol, blocks)
    primary = result["primary"]
    by_seed = result["by_seed"]
    required = len(protocol["selection"]["plans"]) * len(
        protocol["continuation"]["schedules"]
    )
    available, complete = [], []
    for row in by_seed:
        value = row["mean_delta"]
        row["available_case_mean_delta"] = value
        row["mean_delta"] = value if row["valid_pairs"] == required else None
        row["planned_pairs"] = required
        if value is not None:
            available.append(value)
        if row["mean_delta"] is not None:
            complete.append(row["mean_delta"])
    full = primary["frozen_blocks"] == primary["valid_blocks"]
    primary.update(
        status="complete" if full else "incomplete",
        equal_seed_mean_delta=mean(complete) if full else None,
        sample_sd_across_seed_means=stdev(complete)
        if full and len(complete) > 1
        else None,
        seed_counts=_counts(complete),
        unavailable_seed_means=len(by_seed) - len(complete),
        unavailable_blocks=primary["frozen_blocks"] - primary["valid_blocks"],
    )
    result["incomplete_sensitivity"].update(
        available_case_equal_seed_mean=mean(available) if available else None,
        available_case_seed_sample_sd=stdev(available) if len(available) > 1 else None,
        available_case_seed_counts=_counts(available),
        represented_models=len(available),
    )
    return result


def export(directory, protocol, raw, lock, historical, runtime):
    result = summarize(protocol, raw["blocks"])
    summaries, memory, training, validation = _run_exports(
        raw, protocol["primary"]["endpoint"]
    )
    for row in summaries:
        run = raw["runs"][row["run_id"]]
        row["end_to_end_wall_seconds"] = run.get("end_to_end_wall_seconds")
    references = [row for row in summaries if row["method"] == REFERENCE]
    calibrations = [
        {
            "calibration_id": key,
            "status": record["status"],
            "failure": record.get("failure"),
            "wall_seconds": record["wall_seconds"],
            "process_peak_rss_bytes": record["process_peak_rss_bytes"],
            **record.get("selection_timings", {}),
        }
        for key, record in raw["calibrations"].items()
    ]
    replay = [
        {"run_id": run_id, **run["replay"]}
        for run_id, run in raw["runs"].items()
        if run.get("replay") is not None
    ]
    failures = (
        [
            {
                "scope": "run",
                "id": row["run_id"],
                "status": row["status"],
                **row["failure"],
            }
            for row in summaries
            if row["failure"]
        ]
        + [
            {
                "scope": "calibration",
                "id": row["calibration_id"],
                "status": row["status"],
                **row["failure"],
            }
            for row in calibrations
            if row["failure"]
        ]
        + [
            {
                "scope": "block",
                "id": row["block_id"],
                "status": row["status"],
                **failure,
            }
            for row in raw["blocks"]
            for failure in row["pair_failures"]
        ]
        + [
            {
                "scope": "reference_match",
                "id": row["block_id"],
                "status": "invalid",
                **ref_failure,
            }
            for row in raw["blocks"]
            if (ref_failure := row["failures"].get(REFERENCE, {})).get("code")
            == "reference_pairing_mismatch"
        ]
    )
    state_tensors = [
        {
            "run_id": run_id,
            "parameter": parameter,
            "allocation_path": entry["path"],
            "tensor": name,
            **tensor,
        }
        for run_id, run in raw["runs"].items()
        for parameter, entry in run.get("memory_final", {})
        .get("parameters", {})
        .items()
        for name, tensor in entry["tensors"].items()
    ]
    summary = {
        **result,
        "unique_run_counts": {
            status: sum(row["status"] == status for row in summaries)
            for status in ("valid", "invalid", "blocked")
        },
        "runs": summaries,
        "references": references,
        "historical_task015": historical,
        "runtime": runtime,
    }
    write_report(directory / "summary.json", summary)
    write_report(directory / "failure_audit.json", {"failures": failures})
    write_report(directory / "replay.json", {"replays": replay})
    for name, rows in (
        ("blocks", raw["blocks"]),
        ("by_seed", result["by_seed"]),
        ("primary", [result["primary"]]),
        ("factor_sensitivity", result["factor_sensitivity"]),
        ("runs", summaries),
        ("full_adamw_reference", references),
        ("training", training),
        ("validation", validation),
        ("state_memory", memory),
        ("state_tensors", state_tensors),
        ("calibration_runtime", calibrations),
        ("failure_audit", failures),
        ("replay", replay),
    ):
        _csv(directory / f"{name}.csv", rows)
    plots(directory / "plots", protocol, raw, summary)
    markdown(
        directory, protocol, raw, summary, memory, calibrations, failures, replay, lock
    )
    return summary


def plots(directory, protocol, raw, summary):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    directory.mkdir()
    seeds = [row["initialization_seed"] for row in summary["by_seed"]]
    plans = list(protocol["selection"]["plans"])
    schedules = list(protocol["continuation"]["schedules"])
    cells = list(product(plans, schedules))
    blocks = raw["blocks"]
    lookup = {(b["initialization_seed"], b["plan"], b["schedule"]): b for b in blocks}
    endpoint = protocol["primary"]["endpoint"]
    valid_deltas = [row[DELTA] for row in blocks if row[DELTA] is not None]
    limit = max(map(abs, valid_deltas), default=0) * 1.2 or 0.01

    def save(figure, name):
        figure.savefig(directory / f"{name}.png", dpi=160)
        plt.close(figure)

    fig, axes = plt.subplots(
        len(seeds),
        len(cells),
        figsize=(12, 2.35 * len(seeds) + 0.8),
        sharex=True,
        sharey=True,
        squeeze=False,
        layout="constrained",
    )
    handles = {}
    for y, seed in enumerate(seeds):
        for x, (plan, schedule) in enumerate(cells):
            ax = axes[y, x]
            block = lookup[seed, plan, schedule]
            for method, identifier in block["runs"].items():
                run = raw["runs"][identifier]
                rows = run["validation"]
                (line,) = ax.plot(
                    [row["step"] for row in rows],
                    [row["loss"] for row in rows],
                    "o--" if method == REFERENCE else "o-",
                    ms=3,
                    color=COLORS[method],
                    alpha=1 if run["status"] == "valid" else 0.35,
                )
                handles[method] = line
            ax.set_title(f"Seed {seed} · {plan}/{schedule}", fontsize=9)
            ax.set_xticks(protocol["continuation"]["evaluation_steps"])
            ax.grid(alpha=0.2)
            if block["status"] != "valid":
                ax.text(0.5, 0.9, "Invalid pair", transform=ax.transAxes, ha="center")
    fig.legend(
        [handles[m] for m in LABELS],
        [*list(LABELS.values())[:2], "Full AdamW (shared by plan)"],
        loc="outside upper center",
        ncols=3,
    )
    fig.supxlabel("Continuation update")
    fig.supylabel("Validation loss (nats/token)")
    save(fig, "validation_curves")

    fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
    for i, b in enumerate(blocks):
        value = b[DELTA]
        if value is None:
            ax.text(
                0.02, i, "Unavailable", transform=ax.get_yaxis_transform(), va="center"
            )
        else:
            ax.scatter(value, i, color=COLORS[PROJECTED[value > 0]])
    ax.set(
        yticks=range(len(blocks)),
        yticklabels=[
            f"{b['initialization_seed']} · {b['plan']}/{b['schedule']}" for b in blocks
        ],
        xlim=(-limit, limit),
        xlabel=f"Step {endpoint} Δ (reproducibility − pooled energy, nats/token)",
    )
    ax.axvline(0, color="0.4", lw=1)
    ax.invert_yaxis()
    ax.grid(axis="x", alpha=0.2)
    save(fig, "block_deltas")

    fig, ax = plt.subplots(figsize=(8, 3.6), layout="constrained")
    for i, row in enumerate(summary["by_seed"]):
        for j, block in enumerate(row["blocks"]):
            if block[DELTA] is not None:
                ax.scatter(
                    block[DELTA],
                    i + 0.1 * (j - 1.5),
                    color="#817db1",
                    s=23,
                    label="Block" if i == j == 0 else None,
                )
        if row["mean_delta"] is not None:
            ax.scatter(
                row["mean_delta"],
                i,
                marker="D",
                s=50,
                color="#232044",
                label="Seed mean" if i == 0 else None,
            )
    ax.set(
        yticks=range(len(seeds)),
        yticklabels=seeds,
        xlim=(-limit, limit),
        xlabel="Step-40 Δ (nats/token)",
        ylabel="Initialization seed",
    )
    ax.axvline(0, color="0.4", lw=1)
    ax.invert_yaxis()
    if ax.get_legend_handles_labels()[0]:
        ax.legend(loc="best")
    ax.grid(axis="x", alpha=0.2)
    save(fig, "seed_delta_distributions")

    fig, axes = plt.subplots(
        1,
        len(seeds),
        figsize=(3.6 * len(seeds), 3.5),
        sharey=True,
        squeeze=False,
        layout="constrained",
    )
    for seed, ax in zip(seeds, axes[0], strict=True):
        for plan in plans:
            ax.plot(
                schedules,
                [lookup[seed, plan, s][DELTA] for s in schedules],
                "o-",
                label=f"Plan {plan}",
            )
        ax.set(
            title=f"Seed {seed}", xlabel="Continuation schedule", ylim=(-limit, limit)
        )
        ax.axhline(0, color="0.4", lw=1)
        ax.grid(axis="y", alpha=0.2)
    axes[0, 0].set_ylabel("Step-40 Δ (nats/token)")
    axes[0, 0].legend()
    save(fig, "calibration_and_schedule_sensitivity")

    fig, ax = plt.subplots(figsize=(8, 3.6), layout="constrained")
    historical = summary["historical_task015"]
    for i, (rows, center, color) in enumerate(
        (
            (historical["by_seed"], historical["mean"], "#777482"),
            (
                summary["by_seed"],
                summary["primary"]["equal_seed_mean_delta"],
                "#226b80",
            ),
        )
    ):
        for j, row in enumerate(rows):
            if row["mean_delta"] is not None:
                y = i + 0.17 * (j - 1)
                ax.scatter(row["mean_delta"], y, color=color)
                ax.annotate(
                    str(row["initialization_seed"]),
                    (row["mean_delta"], y),
                    xytext=(5, 4),
                    textcoords="offset points",
                    fontsize=8,
                )
        if center is not None:
            ax.scatter(
                center,
                i,
                color="#25232c",
                marker="D",
                s=55,
                zorder=3,
                label="Equal-seed mean" if i == 0 else None,
            )
    ax.set(
        yticks=[0, 1],
        yticklabels=[
            "Task 015 canonical\n2 plans · 1 schedule",
            "Task 016 fresh\n2 plans · 2 schedules",
        ],
        xlabel="Seed mean step-40 Δ (nats/token)",
        ylim=(1.45, -0.45),
    )
    ax.margins(x=0.16)
    ax.axvline(0, color="0.4", lw=1)
    ax.grid(axis="x", alpha=0.2)
    ax.legend()
    save(fig, "historical_vs_fresh")

    fig, ax = plt.subplots(figsize=(8, 3.3), layout="constrained")
    for i, (method, label) in enumerate(LABELS.items()):
        values = {
            row["persistent_optimizer_state_bytes"]
            for row in summary["runs"]
            if row["method"] == method and row["status"] == "valid"
        }
        for value in sorted(values):
            ax.scatter(value, i, color=COLORS[method], s=55)
            ax.annotate(
                f"{value:,}",
                (value, i),
                xytext=(7, 0),
                textcoords="offset points",
                va="center",
            )
    ax.set(
        yticks=range(len(LABELS)),
        yticklabels=LABELS.values(),
        xlim=(0, 825000),
        xlabel="Persistent optimizer tensor storage (bytes)",
    )
    ax.invert_yaxis()
    ax.grid(axis="x", alpha=0.2)
    save(fig, "optimizer_state_memory")


def markdown(
    directory, protocol, raw, summary, memory, calibrations, failures, replay, lock
):
    primary = summary["primary"]
    cohort_mean = primary["equal_seed_mean_delta"]
    conclusion = (
        "The full-cohort endpoint is inconclusive because at least one required pair is unavailable."
        if cohort_mean is None
        else "The fresh cohort replicated the historical average direction descriptively."
        if cohort_mean < 0
        else "The historical direction did not replicate on average in the fresh cohort."
    )
    p, ref = PROJECTED, REFERENCE
    lines = [
        "# Task 016 · Independent-seed robustness",
        "",
        conclusion,
        (
            f"The equal-seed mean Δ was **{_number(cohort_mean, 9)} nats/token**. "
            f"The sample SD across seed means was **{_number(primary['sample_sd_across_seed_means'], 9)}**. "
            f"The comparison included {primary['valid_blocks']}/{primary['frozen_blocks']} matched blocks. "
            "Δ is reproducibility minus pooled energy, so negative values favor reproducibility."
        ),
        "",
        (
            f"Seed signs (reproducibility / pooled / tie / unavailable) were "
            f"{primary['seed_counts']['reproducibility_wins']} / {primary['seed_counts']['pooled_energy_wins']} / "
            f"{primary['seed_counts']['ties']} / {primary['unavailable_seed_means']}. "
            f"Block signs were {primary['reproducibility_wins']} / {primary['pooled_energy_wins']} / "
            f"{primary['ties']} / {primary['unavailable_blocks']}."
        ),
        "",
        (
            f"Unique study runs by status were `{summary['unique_run_counts']}`. "
            "Each restarted full AdamW result is reused across both plans for the same seed and schedule. "
            "Diagnostic profile and replay updates are outside the study run count."
        ),
        "",
        "## Frozen design and provenance",
        "",
        (
            f"The pre-training protocol was frozen at `{protocol['frozen_at_utc']}` with "
            f"SHA-256 `{raw['protocol_sha256']}`. "
            f"The post-checkpoint input lock was published at `{lock['locked_at_utc']}` with "
            f"SHA-256 `{raw['input_lock_sha256']}`. "
            f"The canonical calibration archive SHA-256 was `{raw['prepared_sha256']}`."
        ),
        (
            "[Protocol](../pre_training_protocol.json) · [Input lock](../input_lock.json) · "
            "[Recipe](../warm_start_recipe.json) · [Dataset](../dataset_manifest.json) · "
            "[Tokenizer](../tokenizer_provenance.json) · [Basis and training-gradient provenance](../profile/calibrations/manifest.json)"
        ),
        "",
        (
            "The three new models were trained from fresh random initializations with the verified Task 008 recipe. "
            "The tied-embedding byte model has vocabulary 257, context 64, two layers, width 64, four attention heads, "
            "MLP ratio 2, dropout 0 and 87,616 unique trainable parameters. "
            "Warm starts used CPU FP32 AdamW for 80 updates, batch size 8, learning rate 0.003, betas (0.9, 0.999), "
            "epsilon 1e-8, weight decay 0.01 and global clipping 1.0. "
            "The shuffled training DataLoader used its own CPU generator. Warm validation and checkpoints were scheduled "
            "at updates 40 and 80. Python, NumPy and PyTorch were seeded by initialization seed."
        ),
        "",
        (
            f"WikiText-2 raw revision `{protocol['dataset']['revision']}` matched the archived preprocessing, "
            f"including 64 articles per partition and up to 2,048 UTF-8 bytes per article. The verified train/validation "
            f"fingerprint was `{protocol['dataset']['train_validation_fingerprint']}`. The official test shard stayed unopened."
        ),
        "",
    ]
    lines += _table(
        (
            "Initialization",
            "Shuffle",
            "Step-80 checkpoint SHA-256",
            "Warm replay",
            "Training s",
        ),
        [
            (
                r["initialization_seed"],
                r["shuffle_seed"],
                f"`{r['step_80']['sha256']}`",
                r["warm_replay"]["verified"],
                _number(r["training_wall_seconds"], 3),
            )
            for r in lock["checkpoint_records"].values()
        ],
    )
    lines += [
        "",
        (
            "Plans A and B drew calibration examples once each from official training articles using seeds 222 and 223. "
            "Schedules 1 and 2 used seeds 232 and 233. Each run used exactly 40 frozen minibatches of eight windows. "
            "The two schedules excluded the union of both plans' exact window indices. Both projected methods shared "
            "the same initial calibration gradients in each model and plan. Their subsequent training gradients could differ "
            "as parameters diverged."
        ),
        "",
    ]
    lines += _table(
        ("Frozen plans and schedules", "SHA-256"),
        [
            (f"[{name}](../{name})", f"`{value}`")
            for name, value in protocol["artifact_sha256"].items()
            if name.startswith(("calibration_", "schedule_"))
        ],
    )
    lines += [
        "",
        (
            "The continuation used CPU FP32, rank 4 from candidate rank 8, fixed canonical bases, a unit "
            "residual-tail scale, and the listed warm-start Adam hyperparameters with fresh moments. "
            "Validation used every prepared official validation window in fixed order, covering 119,040 targets per "
            "evaluation at updates 0, 10, 20, 30 and 40. Update 40 was the frozen endpoint."
        ),
        "",
        "## All matched outcomes",
        "",
        (
            "Losses, changes, and Δ are in nats/token. Positive initial-to-final change means improvement. "
            "The JSON and CSV contain full precision, both gaps against full AdamW, and every training and validation row."
        ),
        "",
    ]
    lines += _table(
        (
            "Seed",
            "Plan/schedule",
            "Initial",
            "Repro final",
            "Pooled final",
            "Full AdamW final",
            "Δ",
            "Status",
        ),
        [
            (
                b["initialization_seed"],
                f"{b['plan']}/{b['schedule']}",
                _number(b["initial_validation_loss"][p[0]], 9),
                *(_number(b["final_validation_loss"][m], 9) for m in (*p, ref)),
                _number(b[DELTA], 9),
                b["status"],
            )
            for b in raw["blocks"]
        ],
    )
    lines += ["", "## Independent seeds and sensitivity", ""]
    lines += _table(
        ("Seed", "Valid/planned", "Mean Δ", "Available-case Δ", "Repro / pooled / tie"),
        [
            (
                r["initialization_seed"],
                f"{r['valid_pairs']}/{r['planned_pairs']}",
                _number(r["mean_delta"], 9),
                _number(r["available_case_mean_delta"], 9),
                f"{r['reproducibility_wins']} / {r['pooled_energy_wins']} / {r['ties']}",
            )
            for r in summary["by_seed"]
        ],
    )
    sensitivity = summary["factor_sensitivity"]
    lines += [
        "",
        (
            "Each sensitivity contrast holds the other factor and model fixed. "
            "The contrast is Δ for the second level minus Δ for the first."
        ),
        "",
    ]
    lines += _table(
        ("Seed", "Varying factor", "Fixed level", "Δ shift"),
        [
            (
                r["initialization_seed"],
                r["varying_factor"],
                r["fixed_level"],
                _number(r["second_minus_first"], 9),
            )
            for r in sensitivity
        ],
    )
    if primary["status"] != "complete":
        available = summary["incomplete_sensitivity"]
        lines += [
            "",
            (
                f"Available-case equal-seed mean was {_number(available['available_case_equal_seed_mean'], 9)} "
                f"across {available['represented_models']} represented models."
            ),
        ]
    lines += [
        "",
        "## Full AdamW, storage and runtime",
        "",
        (
            "Full AdamW is a higher-memory reference with six unique trajectories. "
            "The table reports initial and final loss for each reference. "
            "Per-run loss improvements, reference gaps, and timings are available in the CSV exports."
        ),
        "",
    ]
    lines += _table(
        ("Seed", "Schedule", "Initial loss", "Final loss", "Improvement"),
        [
            (
                r["initialization_seed"],
                r["schedule"],
                _number(r["initial_validation_loss"], 9),
                _number(r["final_validation_loss"], 9),
                _number(r["validation_loss_improvement"], 9),
            )
            for r in summary["references"]
        ],
    )
    lines += [""]
    lines += _table(
        (
            "Method",
            "Optimizer bytes",
            "Model bytes",
            "Mean optimizer call ms",
            "Mean arm wall s",
        ),
        [
            (
                LABELS[method],
                ", ".join(
                    f"{v:,}"
                    for v in sorted(
                        {r["persistent_optimizer_state_bytes"] for r in rows}
                    )
                )
                or "—",
                ", ".join(
                    f"{v:,}" for v in sorted({r["model_parameter_bytes"] for r in rows})
                )
                or "—",
                _number(1000 * mean(r["mean_optimizer_seconds"] for r in rows), 3)
                if rows
                else "—",
                _number(mean(r["end_to_end_wall_seconds"] for r in rows), 3)
                if rows
                else "—",
            )
            for method in LABELS
            for rows in [
                [
                    r
                    for r in summary["runs"]
                    if r["status"] == "valid" and r["method"] == method
                ]
            ]
        ],
    )
    projected_measurement = next(
        (
            r
            for r in memory
            if r["method"] == p[0] and r["measurement"] == "memory_final"
        ),
        None,
    )
    if projected_measurement:
        r = projected_measurement
        lines += [
            "",
            (
                f"An initialized projected arm used {r['selected_exp_avg_bytes']:,} bytes of selected first moments, "
                f"{r['selected_exp_avg_sq_bytes']:,} of columnwise second moments, {r['selected_step_bytes']:,} of selected counters, "
                f"{r['fixed_basis_bytes']:,} of fixed bases, {r['common_exp_avg_bytes']:,} each of common first and second moments, "
                f"and {r['common_step_bytes']:,} of common counters. The accounting uses live owned tensor storages."
            ),
        ]
    timing = summary["runtime"]
    lines += [
        "",
        (
            f"Joint calibration wall time totaled {sum(r['wall_seconds'] for r in calibrations):.3f} s "
            f"over {len(calibrations)} calibrations. Full-study measurement wall time was "
            f"{timing['measurement_phase_wall_seconds']:.3f} s before exports. "
            f"The process RSS high-water mark at the end of measurements was "
            f"{timing['process_peak_rss_bytes']:,} bytes. The phase runtime files include plotting and reporting overhead. "
            "Optimizer storage savings measure persistent tensors. Compute also includes calibration, projection products, "
            "training, and validation. RSS is a cumulative process high-water mark, including transient allocations."
        ),
        "",
        "## Replay and failures",
        "",
        (
            "Warm checkpoints were replayed from steps 40 to 80. The audit compares model and optimizer tensors, "
            "training and validation metrics, sampler state, and Python, NumPy, CPU and validation-loader RNG states "
            "exactly. Timing was excluded."
        ),
        "",
        (
            f"Task 016 recorded {sum(r['verified'] for r in replay)}/{len(replay)} successful optimizer replays. "
            "The prescribed seed 186/A/1 snapshot restores step 20 and replays through step 40. "
            "It verifies frozen bases, projected and common AdamW moments, counters, RNG restoration, final model and "
            "optimizer tensors and numerical metrics. Timing and RSS are outside exact comparison."
        ),
        "",
        (
            f"The failure audit recorded {len(failures)} entries. "
            "[Failure audit](failure_audit.json) · [Replay audit](replay.json)"
        ),
        "",
        "## Historical context and scope",
        "",
    ]
    h = summary["historical_task015"]
    lines += [
        (
            f"Task 015's three canonical seed means averaged {h['mean']:.9f} nats/token "
            f"(sample SD {h['sample_sd']:.9f}) using two plans and a single continuation schedule. "
            "Task 016 uses separate initializations and freshly generated plans and schedules. "
            "The cohorts are displayed separately and were not pooled. The changed calibration and schedules mean "
            "a cohort difference cannot be attributed to initialization alone."
        ),
        "",
        (
            "Task 015's rotated-arm validation-loss shifts passed the frozen bounds. All 24 rotated-arm comparisons "
            "failed both original strict parameter-distance thresholds. Task 016 used canonical bases and ran no rotation "
            "sweep. Loss stability in Task 015 is weaker evidence than parameter-level numerical invariance."
        ),
        "",
        (
            "Tasks 012–015 motivated this exploratory design. The independent units are the three model initializations. "
            "Plans and schedules are repeated conditions within each seed. Uncertainty is descriptive. "
            "This comparison addresses these selectors on the tiny WikiText-2 model, optimizer and horizon. "
            "Generality across other models, corpora or hyperparameters remains untested."
        ),
        "",
        (
            "[Raw results](raw_results.json) · [Summary](summary.json) · [All runs](runs.csv) · "
            "[Training trajectory](training.csv) · [Validation trajectory](validation.csv) · "
            "[State components](state_memory.csv) · [Allocated tensors](state_tensors.csv) · [Phase runtime](runtime.json) · "
            "[Validation curves](plots/validation_curves.png) · [Block deltas](plots/block_deltas.png) · "
            "[Seed distributions](plots/seed_delta_distributions.png) · [Sensitivity](plots/calibration_and_schedule_sensitivity.png) · "
            "[Cohort comparison](plots/historical_vs_fresh.png) · [Memory](plots/optimizer_state_memory.png)"
        ),
    ]
    with (directory / "report.md").open("x", encoding="utf-8") as stream:
        stream.write("\n".join(lines) + "\n")
