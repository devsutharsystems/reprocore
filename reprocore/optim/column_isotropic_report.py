"""Measured Task 015 tables, plots, and scientific interpretation."""

from collections import Counter
from statistics import mean

from reprocore.analysis.reproducibility import write_report

from . import orientation_study_report as matched
from .optimizer_study import PROJECTED
from .optimizer_study_report import COLORS, _csv, _memory_flat

REPRO, POOLED = PROJECTED
CANONICAL = "canonical"
SHIFT = "validation_loss_abs_shift"
MAX_ABS = "parameter_max_abs"
RELATIVE = "parameter_relative_l2"
DELTA = "matched_delta_abs_change"


def _available(rows, field):
    return [row[field] for row in rows if row.get(field) is not None]


def _measure(rows, field):
    values = _available(rows, field)
    return {
        "count": len(values),
        "mean": mean(values) if values else None,
        "max": max(values) if values else None,
    }


def export(output, protocol, raw, diagnostics, comparisons, profile, reference):
    summary = matched.export(output, protocol, raw, make_plots=False)
    memory = [
        {
            "run_id": key,
            "stage": stage,
            "model_parameter_bytes": run["model_parameter_bytes"],
            **_memory_flat(run[stage]),
            "process_peak_rss_bytes": run["process_peak_rss_bytes"],
        }
        for key, run in raw["runs"].items()
        for stage in matched.MEMORY
        if stage in run
    ]
    failures = [
        {"run_id": key, "stage": "training_or_replay", **run["failure"]}
        for key, run in raw["runs"].items()
        if run["status"] != "valid"
    ]
    failures.extend(
        {
            "run_id": row["run_id"],
            "stage": "endpoint_invariance",
            "code": "numerical_invariance_failure",
            "failed_checks": row["failed_checks"],
        }
        for row in diagnostics
        if row["status"] == "failed_tolerance"
    )
    failures.extend(
        {
            **{k: row[k] for k in ("initialization_seed", "plan", "orientation")},
            "stage": "delta_invariance",
            "code": "numerical_invariance_failure",
            "measured": row[DELTA],
        }
        for row in comparisons
        if row["delta_tolerance_passed"] is False
    )
    failures.extend(
        {"stage": "pairing", "block_id": block["block_id"], **failure}
        for block in raw["blocks"]
        for failure in block["pair_failures"]
    )
    rotations = [row for row in comparisons if row["orientation"] != CANONICAL]
    basis = [
        d
        for calibration in raw["calibrations"].values()
        for q, methods in calibration["prepared_bases"]["orientations"].items()
        if q != CANONICAL
        for detail in methods.values()
        for d in detail["diagnostics"].values()
    ]
    calibration_gradients = [g for d in basis for g in d["gradients"].values()]
    final_bytes = sorted(
        {
            m["total_optimizer_state_bytes"]
            for m in memory
            if m["stage"] == "memory_final"
        }
    )
    replay = [r["replay"] for r in raw["runs"].values() if r["replay"] is not None]
    engineering = {
        "endpoint_invariance_counts": dict(Counter(d["status"] for d in diagnostics)),
        "all_prespecified_numerical_checks_passed": (
            all(d["status"] == "passed" for d in diagnostics)
            and all(r["delta_tolerance_passed"] is True for r in rotations)
        ),
        "endpoint_error_statistics": {
            key: _measure(diagnostics, key)
            for key in (SHIFT, MAX_ABS, RELATIVE, "parameter_l2")
        },
        "matched_delta_error_statistics": _measure(rotations, DELTA),
        "historical_absolute_delta_change": _measure(
            [
                {"change": abs(r["coordinatewise_delta_change"])}
                for r in rotations
                if r["coordinatewise_delta_change"] is not None
            ],
            "change",
        ),
        "historical_absolute_loss_shift": _measure(
            [
                {"shift": r[f"coordinatewise_{method}_absolute_shift"]}
                for r in rotations
                for method in PROJECTED
            ],
            "shift",
        ),
        "basis_error_maxima": {
            "projector_max_abs": _measure(basis, "projector_max_abs")["max"],
            "oriented_gram_max_abs": _measure(basis, "oriented_gram_max_abs")["max"],
            "captured_energy_abs_diff": _measure(
                calibration_gradients, "captured_energy_abs_diff"
            )["max"],
        },
        "synthetic_error_maxima": {
            key: _measure(profile["rows"], key)["max"]
            for key in protocol["numerical_tolerances"]["synthetic"]
        },
        "actual_final_state_bytes": final_bytes,
        "historical_state_bytes": protocol["historical_state_bytes"],
        "replay_runs_verified": sum(r["verified"] for r in replay),
        "joint_calibration_seconds": sum(
            c["wall_seconds"] for c in raw["calibrations"].values()
        ),
        "arm_process_peak_rss_bytes": max(
            r["process_peak_rss_bytes"] for r in raw["runs"].values()
        ),
    }
    audit = {"failure_count": len(failures), "failures": failures}
    for name, data in (
        (
            "numerical_invariance",
            {"thresholds": protocol["numerical_tolerances"], "endpoints": diagnostics},
        ),
        ("historical_comparison", {"rows": comparisons}),
        ("engineering_summary", engineering),
        ("failure_audit", audit),
    ):
        write_report(output / f"{name}.json", data)
    for name, rows in (
        (
            "numerical_invariance",
            [{k: v for k, v in d.items() if k != "parameters"} for d in diagnostics],
        ),
        (
            "parameter_differences",
            [
                {"run_id": d["run_id"], **p}
                for d in diagnostics
                for p in d.get("parameters", [])
            ],
        ),
        ("synthetic_invariance", profile["rows"]),
        ("historical_comparison", comparisons),
        ("state_accounting", memory),
        (
            "full_adamw_reference",
            [{"initialization_seed": seed, **r} for seed, r in reference.items()],
        ),
        ("failure_audit", failures),
    ):
        _csv(output / f"{name}.csv", rows)
    _plots(output, protocol, comparisons, diagnostics, final_bytes)
    _write_markdown(
        output, protocol, summary, engineering, comparisons, reference, memory, audit
    )


def _plots(output, protocol, rows, diagnostics, final_bytes):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    directory = output / "plots"
    directory.mkdir()

    def save(fig, name):
        fig.tight_layout()
        fig.savefig(directory / f"{name}.png", dpi=150)
        plt.close(fig)

    rotated = [r for r in rows if r["orientation"] != CANONICAL]
    canonical = [r for r in rows if r["orientation"] == CANONICAL]

    fig, panels = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
    for ax, label, title in zip(
        panels,
        ("coordinatewise", "column_isotropic"),
        ("Task 014 coordinatewise", "Task 015 column-isotropic"),
        strict=True,
    ):
        for method in PROJECTED:
            ax.plot(
                range(len(rotated)),
                [r[f"{label}_{method}_shift"] for r in rotated],
                "o",
                color=COLORS[method],
                label=matched.LABELS[method],
            )
        ax.axhline(0, color="0.6", linewidth=0.8)
        ax.set_title(title, loc="left")
        ax.set_ylabel("Loss shift (nats/token)")
        ax.ticklabel_format(axis="y", style="sci", scilimits=(-2, 2))
    panels[0].legend(frameon=False, ncols=2)
    panels[-1].set_xticks(
        range(len(rotated)),
        [
            f"{r['initialization_seed']}/{r['plan']}\n{matched.NAMES[r['orientation']]}"
            for r in rotated
        ],
    )
    save(fig, "orientation_shifts")

    fig, ax = plt.subplots(figsize=(6, 5))
    loss_values = []
    for q, marker, size, color in (
        (CANONICAL, "o", 120, "#226b80"),
        ("haar_a", "s", 53, "#ba5b29"),
        ("haar_b", "^", 22, "#68667c"),
    ):
        points = [
            (r[f"column_isotropic_{POOLED}_loss"], r[f"column_isotropic_{REPRO}_loss"])
            for r in rows
            if r["orientation"] == q
        ]
        points = [(x, y) for x, y in points if x is not None and y is not None]
        if points:
            x, y = zip(*points, strict=True)
            loss_values.extend((*x, *y))
            ax.scatter(
                x,
                y,
                label=matched.NAMES[q],
                facecolors="none",
                edgecolors=color,
                s=size,
                marker=marker,
            )
    ax.set(
        xlabel="Pooled-energy loss (nats/token)",
        ylabel="Reproducibility loss (nats/token)",
    )
    if loss_values:
        low, high = min(loss_values), max(loss_values)
        pad = max((high - low) * 0.08, 0.001)
        ax.set(xlim=(low - pad, high + pad), ylim=(low - pad, high + pad))
        ax.set_aspect("equal")
        ax.axline((low, low), slope=1, color="0.7", linewidth=0.8, zorder=0)
        ax.legend(frameon=False)
    save(fig, "final_validation_loss")

    fig, ax = plt.subplots(figsize=(8, 4))
    x = list(range(len(canonical)))
    for offset, label, title in (
        (-0.13, "coordinatewise", "Task 014 coordinatewise"),
        (0.13, "column_isotropic", "Task 015 column-isotropic"),
    ):
        ax.plot(
            [i + offset for i in x],
            [r[f"{label}_delta"] for r in canonical],
            "o",
            label=title,
        )
    ax.axhline(0, color="0.6", linewidth=0.8)
    ax.set_ylabel("Reproducibility − pooled loss (nats/token)")
    ax.set_xticks(x, [f"{r['initialization_seed']}/{r['plan']}" for r in canonical])
    ax.legend(frameon=False)
    save(fig, "canonical_selection_deltas")

    fig, ax = plt.subplots(figsize=(10, 4))
    thresholds = protocol["numerical_tolerances"]["full_model"]
    for key, label in (
        (SHIFT, "Final validation shift"),
        (MAX_ABS, "Parameter max abs"),
        (RELATIVE, "Parameter relative L2"),
    ):
        ax.plot(
            range(len(diagnostics)),
            [d[key] / thresholds[key] if key in d else None for d in diagnostics],
            "o",
            label=label,
        )
    delta_indices, delta_ratios = [], []
    for i, row in enumerate(rotated):
        if row[DELTA] is not None:
            delta_indices.append(2 * i + 0.5)
            delta_ratios.append(row[DELTA] / thresholds[DELTA])
    ax.plot(delta_indices, delta_ratios, "x", label="Matched Δ shift")
    ax.axhline(1, color="0.5", linestyle="--", label="Frozen limit")
    ax.set_yscale("symlog", linthresh=1e-4)
    ax.set_ylim(bottom=0)
    ax.set_ylabel("Measured error / frozen limit")
    ax.set_xticks(
        [2 * i + 0.5 for i in range(len(rotated))],
        [
            f"{r['initialization_seed']}/{r['plan']}\n{matched.NAMES[r['orientation']]}"
            for r in rotated
        ],
    )
    ax.legend(frameon=False, ncols=3)
    save(fig, "numerical_invariance_errors")

    fig, ax = plt.subplots(figsize=(8, 3))
    historical = protocol["historical_state_bytes"]
    names = [
        "Task 015 column-isotropic",
        "Task 014 coordinatewise",
        "Task 013 restarted full AdamW",
    ]
    values = [
        final_bytes[-1] if final_bytes else 0,
        historical["coordinatewise"],
        historical["restarted_adamw"],
    ]
    bars = ax.barh(
        names, [v / 1024 for v in values], color=["#226b80", "#ba5b29", "#68667c"]
    )
    ax.bar_label(
        bars, labels=[f"{v:,} B" if v else "Unavailable" for v in values], padding=4
    )
    ax.margins(x=0.23)
    ax.set_xlabel("Persistent optimizer tensor storage (KiB)")
    ax.invert_yaxis()
    save(fig, "persistent_state_memory")


def _number(value, *, sign=False):
    if value is None:
        return "unavailable"
    return f"{value:+.11g}" if sign else f"{value:.11g}"


def _write_markdown(output, protocol, summary, eng, rows, reference, memory, audit):
    canonical = summary["selection_by_orientation"][CANONICAL][matched.DELTA]
    error = eng["endpoint_error_statistics"][SHIFT]
    delta = eng["matched_delta_error_statistics"]
    counts = summary["selection_by_orientation"][CANONICAL]["counts"]
    report = [
        "# Task 015 · Column-isotropic projected AdamW",
        "",
        (
            f"Run status {summary['run_counts']}. The prespecified endpoint invariance checks "
            f"{'passed' if eng['all_prespecified_numerical_checks_passed'] else 'had failures or unavailable comparisons'}. "
            f"The canonical equal-seed Δ was {_number(canonical['mean'], sign=True)} nats/token "
            f"(seed sample SD {_number(canonical['sample_sd'])}). "
            f"The canonical win/loss record for reproducibility was "
            f"{counts['negative']}/{counts['positive']} with {counts['tied']} ties. "
            "These measurements are exploratory and use three independent warm starts."
        ),
        "",
        "## Orientation invariance",
        "",
        (
            f"Across {error['count']} rotated arm comparisons, the absolute final validation shift "
            f"averaged {_number(error['mean'])} nats/token and reached {_number(error['max'])}. "
            f"The global parameter maximum absolute difference reached "
            f"{_number(eng['endpoint_error_statistics'][MAX_ABS]['max'])}, and the maximum global "
            f"relative L2 difference was {_number(eng['endpoint_error_statistics'][RELATIVE]['max'])}. "
            f"Task 014's corresponding mean absolute loss shift was "
            f"{_number(eng['historical_absolute_loss_shift']['mean'])} nats/token."
        ),
        "",
        (
            f"The mean absolute rotation-induced Δ change was {_number(delta['mean'])} nats/token "
            f"(max {_number(delta['max'])}). Task 014 measured "
            f"{_number(eng['historical_absolute_delta_change']['mean'])}. "
            f"The maximum projector and captured-energy discrepancies were "
            f"{_number(eng['basis_error_maxima']['projector_max_abs'])} and "
            f"{_number(eng['basis_error_maxima']['captured_energy_abs_diff'])}. "
            "FP32 matrix products, reductions and storage of the rotated bases can yield different rounding."
        ),
        "",
        (
            "See [frozen limits and exact endpoint errors](numerical_invariance.json), "
            "[individual parameter errors](parameter_differences.csv), "
            "[synthetic per-step errors](synthetic_invariance.csv), and "
            "[basis diagnostics](../prepare/manifest.json)."
        ),
        "",
        "## Matched final losses and historical shifts",
        "",
        (
            "Loss and Δ are in nats/token. Each shift is rotated loss minus the matching canonical loss. "
            "Δ is reproducibility minus pooled energy. A negative Δ favors reproducibility."
        ),
        "",
        "| Seed | Plan | Orientation | New repro loss | New pooled loss | New repro shift | New pooled shift | Old repro shift | Old pooled shift | New Δ | Old Δ |",
        "|---:|:---:|:---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        key = f"| {row['initialization_seed']} | {row['plan']} | {matched.NAMES[row['orientation']]} | "
        values = [
            _number(row[f"{label}_{method}_{field}"], sign=field == "shift")
            for label, field in (
                ("column_isotropic", "loss"),
                ("column_isotropic", "shift"),
                ("coordinatewise", "shift"),
            )
            for method in PROJECTED
        ]
        values.extend(
            _number(row[f"{label}_delta"], sign=True)
            for label in ("column_isotropic", "coordinatewise")
        )
        report.append(key + " | ".join(values) + " |")
    report.extend(
        [
            "",
            "| Initialization seed | Canonical Δ (two-plan mean) | Haar A Δ | Haar B Δ |",
            "|---:|---:|---:|---:|",
        ]
    )
    for seed in summary["by_seed"]:
        values = [
            _number(seed["selection"][q][matched.DELTA], sign=True)
            for q in protocol["orientations"]["seeds"]
        ]
        report.append(f"| {seed['initialization_seed']} | " + " | ".join(values) + " |")
    for method in PROJECTED:
        new = _available(
            [r for r in rows if r["orientation"] == CANONICAL],
            f"column_isotropic_{method}_loss",
        )
        old = _available(
            [r for r in rows if r["orientation"] == CANONICAL],
            f"coordinatewise_{method}_loss",
        )
        ref = [v["validation"][-1]["loss"] for v in reference.values()]
        if len(new) == len(old):
            report.extend(
                [
                    "",
                    (
                        f"Canonical {matched.LABELS[method].lower()} mean loss was {_number(mean(new))}, "
                        f"versus {_number(mean(old))} for Task 014 and {_number(mean(ref))} for matched restarted full AdamW. "
                        "Each full AdamW run is shared across the two plans for its seed."
                    ),
                ]
            )
    report.extend(
        [
            "",
            "## Allocated state and resource use",
            "",
            (
                "Bytes below describe owned tensor storage after initialization by the first update. "
                "Model parameters, transient gradients and updates, activations, Python overhead and calibration buffers "
                "are outside the optimizer tensor total. Process peak RSS is a cumulative high-water mark."
            ),
            "",
            "| Storage | Bytes |",
            "|:---|---:|",
        ]
    )
    example = next((m for m in memory if m["stage"] == "memory_final"), None)
    if example:
        for name, key in (
            ("Unique model parameters", "model_parameter_bytes"),
            ("Selected first moments", "selected_exp_avg_bytes"),
            ("Selected columnwise second moments", "selected_exp_avg_sq_bytes"),
            ("Selected step counters", "selected_step_bytes"),
            ("Frozen bases", "fixed_basis_bytes"),
            ("Common AdamW first moments", "common_exp_avg_bytes"),
            ("Common AdamW second moments", "common_exp_avg_sq_bytes"),
            ("Common AdamW counters", "common_step_bytes"),
            (
                "Total persistent optimizer tensor storage",
                "total_optimizer_state_bytes",
            ),
        ):
            report.append(f"| {name} | {example[key]:,} |")
    old, full = (
        protocol["historical_state_bytes"][m]
        for m in ("coordinatewise", "restarted_adamw")
    )
    report.extend(
        [
            f"| Historical coordinatewise | {old:,} |",
            f"| Historical restarted full AdamW | {full:,} |",
            "",
        ]
    )
    if example:
        size = example["total_optimizer_state_bytes"]
        report.extend(
            [
                (
                    f"Column-isotropic storage was {100 * (1 - size / old):.3f}% lower than coordinatewise "
                    f"and {100 * (1 - size / full):.3f}% lower than full AdamW. "
                    "The two selectors share the same optimizer and storage budget. Both historical references "
                    "have larger budgets. The projected arms require calibration and projected matrix products. "
                    "Full AdamW has no basis calibration. Storage savings alone do not measure training compute."
                ),
                "",
            ]
        )
    report.extend(
        [
            (
                f"Joint calibration took {eng['joint_calibration_seconds']:.3f} s across six seed/plan cells. "
                f"Peak process RSS through the arm loop was {eng['arm_process_peak_rss_bytes'] / 1024**2:.1f} MiB. "
                f"Exact replay verified {eng['replay_runs_verified']} arms. The failure audit contains {audit['failure_count']} records."
            ),
            "",
            (
                "See [run time and peak RSS](runtime.json), [allocated state](state_accounting.csv), "
                "[replay](replay.json), [failure audit](failure_audit.json), and [full AdamW provenance](../full_adamw_reference.json)."
            ),
            "",
            "## Interpretation",
            "",
            (
                "Equal-span rotations isolate coordinate orientation within each selection method. "
                "The columnwise denominator also changes adaptive dynamics and persistent storage. "
                "Differences in final loss across optimizers therefore combine those changes, while the paired "
                "canonical Δ describes selector performance under the column-isotropic rule. With three seeds, two repeated calibration "
                "plans, one continuation schedule and one bounded corpus, the observed selector ranking has limited generality. "
                "An exploratory next study could add independent warm starts and continuation schedules with the same invariant rule and state budget."
            ),
            "",
            (
                "The [implementation notes](../../../docs/task015_column_isotropic_optimizer.md) give the equations and exact-arithmetic proof. "
                "See the [frozen protocol](../protocol.json), [SHA-256](../protocol.sha256), "
                "[raw data](raw_results.json), and [plot files](plots/)."
            ),
        ]
    )
    with (output / "report.md").open("x", encoding="utf-8") as stream:
        stream.write("\n".join(report) + "\n")
