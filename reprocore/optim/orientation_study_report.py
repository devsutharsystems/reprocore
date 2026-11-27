"""Matched, seed-weighted Task 014 measurements and scientific exports."""

from collections import Counter
from itertools import product
from statistics import mean, stdev

from reprocore.analysis.reproducibility import write_report

from .optimizer_study import PROJECTED
from .optimizer_study_report import (
    COLORS,
    LABELS,
    _aligned,
    _csv,
    _endpoint,
    _memory_flat,
    _number,
    _table,
)
from .orientation_study import CANONICAL

REPRO, POOLED = PROJECTED
DELTA = "delta_repro_minus_pooled"
EFFECT = "change_in_delta"
MEMORY = ("memory_at_step_zero", "memory_after_first_step", "memory_final")
NAMES = {CANONICAL: "Canonical", "haar_a": "Haar A", "haar_b": "Haar B"}


def _paired(a, b, *, shared_rotation):
    if (
        not _aligned(a, b)
        or a["identity"]["calibration_sha256"] != b["identity"]["calibration_sha256"]
        or a["identity"]["basis_sha256"].keys() != b["identity"]["basis_sha256"].keys()
        or (
            shared_rotation
            and a["identity"]["rotation_sha256"] != b["identity"]["rotation_sha256"]
        )
    ):
        return {
            "code": "pairing_mismatch",
            "detail": "warm start, examples, selected names or rotation pairing differs",
        }
    if any(a[key] != b[key] for key in MEMORY):
        return {
            "code": "state_memory_mismatch",
            "detail": "allocated persistent optimizer schemas differ",
        }
    return None


def compare(design, runs, endpoint):
    blocks, shifts = [], []
    canonical = {
        (b["initialization_seed"], b["plan"]): b
        for b in design
        if b["orientation"] == CANONICAL
    }
    for block in design:
        arms = {m: runs[k] for m, k in block["runs"].items()}
        losses = {m: _endpoint(r, endpoint) for m, r in arms.items()}
        failures = [
            {
                "method": m,
                **arms[m].get(
                    "failure",
                    {
                        "code": "incomplete_training_schedule",
                        "detail": f"missing step-{endpoint} loss",
                    },
                ),
            }
            for m in PROJECTED
            if losses[m] is None
        ]
        if not failures:
            reason = _paired(arms[REPRO], arms[POOLED], shared_rotation=True)
            if reason:
                failures.append(reason)
        delta = None if failures else losses[REPRO] - losses[POOLED]
        blocks.append(
            {
                **block,
                "status": "invalid" if failures else "valid",
                "final_validation_loss": losses,
                DELTA: delta,
                "winner": None
                if delta is None
                else REPRO
                if delta < 0
                else POOLED
                if delta > 0
                else "tie",
                "pair_failures": failures,
            }
        )

        baseline = canonical.get((block["initialization_seed"], block["plan"]))
        for method in PROJECTED:
            base_arm = runs[baseline["runs"][method]] if baseline else None
            base_loss = _endpoint(base_arm, endpoint) if base_arm else None
            loss = losses[method]
            reason = None
            if base_loss is None or loss is None:
                reason = {
                    "code": "unavailable_arm",
                    "detail": "canonical or oriented endpoint unavailable",
                }
            else:
                reason = _paired(base_arm, arms[method], shared_rotation=False)
            shift = loss - base_loss if reason is None else None
            keys = (
                "initialization_seed",
                "plan",
                "orientation",
                "orientation_seed",
                "schedule",
            )
            shifts.append(
                {
                    **{k: block[k] for k in keys},
                    "method": method,
                    "run_id": block["runs"][method],
                    "canonical_loss": base_loss,
                    "final_loss": loss,
                    "shift": shift,
                    "absolute_shift": abs(shift) if shift is not None else None,
                    "failure": reason,
                }
            )
    canonical_delta = {
        (b["initialization_seed"], b["plan"]): b[DELTA]
        for b in blocks
        if b["orientation"] == CANONICAL
    }
    for block in blocks:
        before = canonical_delta.get((block["initialization_seed"], block["plan"]))
        after = block[DELTA]
        measured = before is not None and after is not None
        effect = after - before if measured else None
        block.update(
            {
                "canonical_delta": before,
                EFFECT: effect,
                "absolute_change_in_delta": abs(effect) if measured else None,
                "winner_reversal": (before < 0 < after or after < 0 < before)
                if measured
                else None,
                "tie_transition": ((before == 0) != (after == 0)) if measured else None,
            }
        )
    return blocks, shifts


def _complete_mean(values):
    return mean(values) if values and None not in values else None


def _distribution(values):
    return {
        "available_model_seeds": sum(value is not None for value in values),
        "mean": _complete_mean(values),
        "sample_sd": stdev(values) if len(values) >= 2 and None not in values else None,
    }


def _extrema(values):
    available = [value for value in values if value is not None]
    return {
        "best_shift": min(available, default=None),
        "worst_shift": max(available, default=None),
        "valid_rotated_cells": len(available),
        "planned_rotated_cells": len(values),
    }


def _counts(rows, historical_magnitude):
    values = [row[DELTA] for row in rows if row[DELTA] is not None]
    effects = [
        r for r in rows if r["orientation"] != CANONICAL and r[EFFECT] is not None
    ]
    return {
        "negative": sum(v < 0 for v in values),
        "positive": sum(v > 0 for v in values),
        "tied": sum(v == 0 for v in values),
        "unavailable": len(rows) - len(values),
        "measured_rotated_comparisons": len(effects),
        "winner_reversals": sum(r["winner_reversal"] for r in effects),
        "tie_transitions": sum(r["tie_transition"] for r in effects),
        "absolute_effect_above_historical_mean": sum(
            r["absolute_change_in_delta"] > historical_magnitude for r in effects
        ),
        "max_absolute_change_in_delta": max(
            (r["absolute_change_in_delta"] for r in effects), default=None
        ),
    }


def _difference(b, a):
    return b - a if b is not None and a is not None else None


def aggregate(protocol, raw):
    blocks, shifts = raw["blocks"], raw["orientation_shifts"]
    orientations = tuple(protocol["orientations"]["seeds"])
    rotations = tuple(o for o in orientations if o != CANONICAL)
    plans = tuple(protocol["selection"]["plans"])
    seeds = [c["initialization_seed"] for c in protocol["checkpoints"]]
    historical = abs(protocol["historical_task013"]["reported_mean_delta"])
    pairs = {(b["initialization_seed"], b["plan"], b["orientation"]): b for b in blocks}
    within = {
        (r["initialization_seed"], r["plan"], r["orientation"], r["method"]): r
        for r in shifts
    }
    by_seed, calibration_contrasts = [], []
    for seed in seeds:
        seed_blocks = {q: [pairs[seed, c, q] for c in plans] for q in orientations}
        selection = {
            q: {
                key: _complete_mean([row[key] for row in seed_blocks[q]])
                for key in (DELTA, EFFECT, "absolute_change_in_delta")
            }
            for q in orientations
        }
        sensitivity = {}
        for method in PROJECTED:
            selected = {
                q: [within[seed, c, q, method] for c in plans] for q in rotations
            }
            sensitivity[method] = {
                "by_orientation": {
                    q: {
                        key: _complete_mean([row[key] for row in selected[q]])
                        for key in ("shift", "absolute_shift")
                    }
                    for q in rotations
                },
                "mean_absolute_shift": _complete_mean(
                    [row["absolute_shift"] for q in rotations for row in selected[q]]
                ),
                **_extrema([row["shift"] for q in rotations for row in selected[q]]),
            }
        for q in orientations:
            left, right = seed_blocks[q]
            contrast = {"initialization_seed": seed, "orientation": q}
            contrast.update(
                {key: _difference(right[key], left[key]) for key in (DELTA, EFFECT)}
            )
            for method in PROJECTED:
                a, b = (within[seed, c, q, method] for c in plans)
                contrast[method] = {
                    key: _difference(b[key], a[key])
                    for key in ("shift", "absolute_shift")
                }
            calibration_contrasts.append(contrast)
        by_seed.append(
            {
                "initialization_seed": seed,
                "selection": selection,
                "sensitivity": sensitivity,
                "mean_absolute_change_in_delta": _complete_mean(
                    [
                        r["absolute_change_in_delta"]
                        for q in rotations
                        for r in seed_blocks[q]
                    ]
                ),
                "counts": _counts(
                    [r for rows in seed_blocks.values() for r in rows], historical
                ),
            }
        )
    return {
        "endpoint": protocol["primary"]["endpoint"],
        "historical_task013_mean_delta": protocol["historical_task013"][
            "reported_mean_delta"
        ],
        "run_counts": dict(Counter(r["status"] for r in raw["runs"].values())),
        "failure_counts": dict(
            Counter(
                r["failure"]["code"]
                for r in raw["runs"].values()
                if r["status"] != "valid"
            )
        ),
        "counts": _counts(blocks, historical),
        "by_seed": by_seed,
        "plan_b_minus_a": calibration_contrasts,
        "selection_by_orientation": {
            q: {
                **{
                    key: _distribution([s["selection"][q][key] for s in by_seed])
                    for key in (DELTA, EFFECT, "absolute_change_in_delta")
                },
                "counts": _counts(
                    [b for b in blocks if b["orientation"] == q], historical
                ),
            }
            for q in orientations
        },
        "mean_absolute_change_in_delta": _distribution(
            [s["mean_absolute_change_in_delta"] for s in by_seed]
        ),
        "sensitivity_by_method": {
            m: {
                "mean_absolute_shift": _distribution(
                    [s["sensitivity"][m]["mean_absolute_shift"] for s in by_seed]
                ),
                "by_orientation": {
                    q: {
                        key: _distribution(
                            [
                                s["sensitivity"][m]["by_orientation"][q][key]
                                for s in by_seed
                            ]
                        )
                        for key in ("shift", "absolute_shift")
                    }
                    for q in rotations
                },
                **_extrema(
                    [
                        r["shift"]
                        for r in shifts
                        if r["method"] == m and r["orientation"] != CANONICAL
                    ]
                ),
            }
            for m in PROJECTED
        },
    }


def export(output, protocol, raw, *, make_plots=True):
    summary = aggregate(protocol, raw)
    write_report(output / "summary.json", summary)
    arms, training, validation, memory, replay = [], [], [], [], []
    for run in raw["runs"].values():
        identity = run["identity"]
        keys = {
            key: identity[key]
            for key in (
                "run_id",
                "initialization_seed",
                "plan",
                "orientation",
                "orientation_seed",
                "schedule",
                "method",
            )
        }
        training.extend({**keys, **row} for row in run["training"])
        validation.extend({**keys, **row} for row in run["validation"])
        initial, final = _endpoint(run, 0), _endpoint(run, summary["endpoint"])
        arms.append(
            {
                **keys,
                "status": run["status"],
                "failure": run.get("failure"),
                "initial_validation_loss": initial,
                "final_validation_loss": final,
                "initial_minus_final": _difference(initial, final),
                "persistent_optimizer_state_bytes": run.get("memory_final", {}).get(
                    "total_state_bytes"
                ),
                "mean_optimizer_seconds": mean(
                    r["optimizer_seconds"] for r in run["training"]
                )
                if run["training"]
                else None,
                "wall_seconds": run.get("wall_seconds"),
                "process_peak_rss_bytes": run.get("process_peak_rss_bytes"),
            }
        )
        memory.extend(
            {**keys, "stage": key, **_memory_flat(run[key])}
            for key in MEMORY
            if key in run
        )
        if run.get("replay") is not None:
            replay.append({**keys, **run["replay"]})
    for file, rows in (
        ("arms", arms),
        ("training", training),
        ("validation", validation),
        ("memory", memory),
        ("matched_differences", raw["blocks"]),
        ("orientation_shifts", raw["orientation_shifts"]),
        ("seed_aggregates", summary["by_seed"]),
        ("plan_b_minus_a", summary["plan_b_minus_a"]),
        ("replay", replay),
    ):
        _csv(output / f"{file}.csv", rows)
    write_report(
        output / "replay.json",
        {
            "runs": replay,
            "verified": len(replay) == len(PROJECTED)
            and all(r["verified"] for r in replay),
        },
    )
    if make_plots:
        plot(output, protocol, raw, summary, arms)
    return summary


def plot(output, protocol, raw, summary, arms):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    directory = output / "plots"
    directory.mkdir()
    orientations = tuple(protocol["orientations"]["seeds"])
    labels = [NAMES[q] for q in orientations]
    plans = tuple(protocol["selection"]["plans"])
    seeds = tuple(c["initialization_seed"] for c in protocol["checkpoints"])
    colors = dict(zip(seeds, ("#226b80", "#b1542d", "#6653a3"), strict=True))
    linestyles = dict(zip(plans, ("-", "--"), strict=True))

    def setup(ax, ylabel):
        ax.set_xticks(range(len(labels)), labels)
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", alpha=0.25)
        ax.spines[["right", "top"]].set_visible(False)

    def save(fig, title, filename):
        fig.suptitle(f"{title}\nTask 014 · exploratory diagnostic", fontsize=13)
        fig.savefig(directory / f"{filename}.png", dpi=160)
        plt.close(fig)

    def connect(ax, lookup, unit, zero=False, legend=True):
        for seed, plan in product(seeds, plans):
            values = [lookup.get((seed, plan, q)) for q in orientations]
            ax.plot(
                range(len(values)),
                [float("nan") if v is None else v for v in values],
                "o",
                color=colors[seed],
                linestyle=linestyles[plan],
                alpha=0.82,
                label=f"{seed} / {plan}",
            )
        setup(ax, unit)
        if zero:
            ax.axhline(0, color="#555555", linewidth=0.8)
        if legend:
            ax.legend(title="Init seed / plan", fontsize=8, ncols=2)

    for key, rows, title, filename, label in (
        (
            "final_validation_loss",
            arms,
            "Step-40 validation loss by method and orientation",
            "final_validation_loss",
            "Validation loss (nats/token)",
        ),
        (
            "shift",
            raw["orientation_shifts"],
            "Within-method shifts relative to canonical",
            "within_method_loss_shifts",
            "Loss shift (nats/token)",
        ),
    ):
        fig, axes = plt.subplots(
            1, 2, figsize=(10, 4.4), sharey=True, layout="constrained"
        )
        for index, (ax, method) in enumerate(zip(axes, PROJECTED, strict=True)):
            lookup = {
                (r["initialization_seed"], r["plan"], r["orientation"]): r[key]
                for r in rows
                if r["method"] == method
            }
            connect(
                ax,
                lookup,
                label if not index else "",
                zero=key == "shift",
                legend=not index,
            )
            ax.set_title(LABELS[method], color=COLORS[method])
        save(fig, title.replace("40", str(summary["endpoint"])), filename)

    fig, ax = plt.subplots(figsize=(7.5, 4.8), layout="constrained")
    lookup = {
        (r["initialization_seed"], r["plan"], r["orientation"]): r[DELTA]
        for r in raw["blocks"]
    }
    connect(ax, lookup, "Reproducibility − pooled energy (nats/token)", zero=True)
    save(fig, "Matched step-endpoint loss differences", "matched_method_differences")

    fig, ax = plt.subplots(figsize=(8, 4.0), layout="constrained")
    rotated = [q for q in orientations if q != CANONICAL]
    keys = list(product(seeds, plans))
    blocks = {
        (b["initialization_seed"], b["plan"], b["orientation"]): b
        for b in raw["blocks"]
    }
    for x, q in enumerate(rotated):
        for y, (seed, plan) in enumerate(keys):
            row = blocks[seed, plan, q]
            if row["winner_reversal"] is None:
                marker, color, word = "x", "#888888", "Unavailable"
            elif row["winner_reversal"]:
                marker, color, word = "D", "#9c3025", "Reversed"
            elif row["tie_transition"]:
                marker, color, word = "s", "#6c5495", "Tie transition"
            else:
                marker, color, word = "o", "#247168", "Same winner"
            ax.scatter(x - 0.19, y, marker=marker, color=color, s=42)
            ax.text(x - 0.12, y, word, va="center", fontsize=9)
    ax.set_xticks(range(len(rotated)), [NAMES[q] for q in rotated])
    ax.set_yticks(range(len(keys)), [f"{s} / {c}" for s, c in keys])
    ax.set_ylabel("Initialization seed / plan")
    ax.set_xlim(-0.38, len(rotated) - 0.35)
    ax.set_ylim(-0.6, len(keys) - 0.4)
    ax.invert_yaxis()
    ax.spines[["right", "top"]].set_visible(False)
    save(fig, "Winner changes from the canonical comparison", "winner_reversals")

    fig, ax = plt.subplots(figsize=(8, 4.7), layout="constrained")
    for i, method in enumerate(PROJECTED):
        for x, q in enumerate(orientations):
            ys = [
                r["persistent_optimizer_state_bytes"]
                for r in arms
                if r["method"] == method
                and r["orientation"] == q
                and r["persistent_optimizer_state_bytes"] is not None
            ]
            offsets = [(j - (len(ys) - 1) / 2) * 0.026 for j in range(len(ys))]
            ax.scatter(
                [x + (-0.16 if i == 0 else 0.16) + offset for offset in offsets],
                ys,
                marker="o" if i == 0 else "s",
                color=COLORS[method],
                label=LABELS[method] if x == 0 else None,
            )
    expected = protocol["expected_state_bytes"][REPRO]
    setup(ax, "Persistent optimizer storage (bytes)")
    ax.axhline(
        expected,
        color="#555555",
        linestyle="--",
        linewidth=0.8,
        label=f"Frozen budget {expected:,}",
    )
    ax.set_ylim(0, expected * 1.18)
    ax.ticklabel_format(style="plain", axis="y")
    ax.legend()
    save(fig, "Measured final optimizer-state storage", "persistent_optimizer_memory")


def _max_diagnostics(raw):
    maxima = {}
    for cal in raw["calibrations"].values():
        for methods in cal.get("prepared_bases", {}).get("orientations", {}).values():
            for method in methods.values():
                for basis in method["diagnostics"].values():
                    gradients = basis["gradients"].values()
                    for key in (
                        "canonical_gram_max_abs",
                        "oriented_gram_max_abs",
                        "projector_max_abs",
                    ):
                        value = basis[key]
                        if value is not None:
                            maxima[key] = max(maxima.get(key, 0), value)
                    for row in gradients:
                        for key in (
                            "captured_energy_abs_diff",
                            "coordinate_relative_error",
                            "projection_relative_error",
                            "residual_relative_error",
                        ):
                            value = row[key]
                            if value is not None:
                                maxima[key] = max(maxima.get(key, 0), value)
    return maxima


def write_markdown(output, protocol, raw, summary, runtime, profile):
    number = _number

    def table(headers, rows):
        return "\n".join(_table(headers, rows))

    orientations = tuple(protocol["orientations"]["seeds"])
    selection = summary["selection_by_orientation"]
    within = summary["sensitivity_by_method"]
    historical = summary["historical_task013_mean_delta"]
    counts = summary["counts"]
    shift_map = {
        (r["initialization_seed"], r["plan"], r["orientation"], r["method"]): r
        for r in raw["orientation_shifts"]
    }
    arms = raw["runs"]
    valid = summary["run_counts"].get("valid", 0)
    planned = len(arms)
    lines = [
        "# Task 014 · Fixed-subspace basis-orientation robustness",
        "",
        f"Completed **{valid} of {planned}** valid projected arms. The {counts['measured_rotated_comparisons']} comparable rotations produced **{counts['winner_reversals']} winner reversals** and {counts['tie_transitions']} tie transitions relative to the canonical basis. The mean absolute change in matched Δ was **{number(summary['mean_absolute_change_in_delta']['mean'])} nats/token**. Task 013's exploratory mean was {historical:+.6f} nats/token across two schedules.",
        "",
        "## Protocol and provenance",
        "",
        "Task 013 motivated this diagnostic. Task 014 reuses the three Task 008 warm starts and the exact training-only examples and continuation order frozen in Task 013. The prepared official validation partition was used for outcomes. No official test shard or test gradients were used.",
        "",
        f"Protocol SHA-256 `{raw['protocol_sha256']}`. Prepared basis manifest SHA-256 `{raw['prepared_sha256']}`.",
        "",
        "[Frozen protocol](../protocol.json) · [Protocol hash](../protocol.sha256) · [Rotation metadata and matrices](../rotations.json) · [Checkpoint verification](../checkpoint_verification.json) · [Dataset manifest](../dataset_manifest.json) · [Calibration A](../calibration_A.json) · [Calibration B](../calibration_B.json) · [Schedule 1](../schedule_1.json) · [Prepared bases and diagnostics](../prepare/manifest.json)",
        "",
        "By design, the continuation used fixed rank 4 (candidate rank 8), batch size 8, context length 64, CPU FP32, LR 0.003, weight decay 0.01, β=(0.9, 0.999), ε=1e-8, global gradient clipping 1.0, and tail scale 1.0. All optimizer states were reset. The primary endpoint was step 40. Full token-weighted validation used 119,040 targets at updates 0, 10, 20, 30, and 40.",
        "",
        "For each parameter and rotation seed (240 and 241), a local CPU RNG keyed by SHA-256 generated a square FP64 Gaussian matrix. Reduced QR and column signs chosen to make the R diagonal positive give a Haar draw on O(r), by orthogonal invariance of the Gaussian. Both methods used the same Q for the corresponding parameter, applied after selection. The stored basis is FP32. Because Q is orthogonal, (UQ)(UQ)ᵀ = UUᵀ and (UQ)ᵀG = QᵀUᵀG. The full-space residual is unchanged up to rounding. Elementwise Adam second moments depend on the resulting coordinates. Signed permutations only reorder squared coordinates or reverse the sign of first moments, which the basis transformation undoes when mapping the update back.",
        "",
        "## All final losses and paired effects",
        "",
        "Losses and differences are in nats/token. Δ is reproducibility minus pooled energy. Shifts and Δ changes are relative to the canonical basis for the same seed and plan.",
        "",
        table(
            [
                "Init / shuffle",
                "Plan",
                "Orientation",
                "Repro loss",
                "Pooled loss",
                "Repro shift",
                "Pooled shift",
                "Δ",
                "Change in Δ",
                "Reversal",
            ],
            [
                [
                    f"{b['initialization_seed']} / {b['shuffle_seed']}",
                    b["plan"],
                    NAMES[b["orientation"]],
                    number(b["final_validation_loss"][REPRO]),
                    number(b["final_validation_loss"][POOLED]),
                    *(
                        number(
                            shift_map[
                                b["initialization_seed"], b["plan"], b["orientation"], m
                            ]["shift"]
                        )
                        for m in PROJECTED
                    ),
                    number(b[DELTA]),
                    number(b[EFFECT]),
                    "—"
                    if b["orientation"] == CANONICAL or b["winner_reversal"] is None
                    else "Yes"
                    if b["winner_reversal"]
                    else "No",
                ]
                for b in raw["blocks"]
            ],
        ),
        "",
        "## Seed-level summaries",
        "",
        "Each value first averages the two calibration plans within a seed. The across-seed means weight the three warm starts equally. SD is the descriptive sample SD over those three seed means.",
        "",
        table(
            [
                "Init seed",
                *[f"{NAMES[q]} Δ" for q in orientations],
                "Haar A Δ change",
                "Haar B Δ change",
                "Mean absolute Δ change",
                "Reversals",
            ],
            [
                [
                    s["initialization_seed"],
                    *(number(s["selection"][q][DELTA]) for q in orientations),
                    *(
                        number(s["selection"][q][EFFECT])
                        for q in orientations
                        if q != CANONICAL
                    ),
                    number(s["mean_absolute_change_in_delta"]),
                    s["counts"]["winner_reversals"],
                ]
                for s in summary["by_seed"]
            ],
        ),
        "",
        table(
            [
                "Orientation",
                "Mean Δ",
                "Seed SD",
                "Mean Δ change",
                "Seed SD of change",
                "Mean absolute Δ change",
                "Negative / positive / tied",
                "Missing",
                "Reversals",
            ],
            [
                [
                    NAMES[q],
                    number(s[DELTA]["mean"]),
                    number(s[DELTA]["sample_sd"]),
                    number(s[EFFECT]["mean"]),
                    number(s[EFFECT]["sample_sd"]),
                    number(s["absolute_change_in_delta"]["mean"]),
                    " / ".join(
                        str(s["counts"][key])
                        for key in ("negative", "positive", "tied")
                    ),
                    s["counts"]["unavailable"],
                    s["counts"]["winner_reversals"],
                ]
                for q, s in selection.items()
            ],
        ),
        "",
        f"Across rotated comparisons, {counts['absolute_effect_above_historical_mean']} of {counts['measured_rotated_comparisons']} absolute Δ changes exceeded the historical magnitude of {abs(historical):.6f}. The largest change was {number(counts['max_absolute_change_in_delta'])}. The sample SD of the combined seed-level absolute change was {number(summary['mean_absolute_change_in_delta']['sample_sd'])}. All comparisons combined yielded {counts['negative']} negative, {counts['positive']} positive, {counts['tied']} tied, and {counts['unavailable']} unavailable Deltas.",
        "",
        "## Within-method orientation sensitivity",
        "",
        table(
            [
                "Method",
                "Mean absolute shift",
                "Seed SD",
                "Best shift",
                "Worst shift",
                "Valid / planned",
            ],
            [
                [
                    LABELS[m],
                    number(within[m]["mean_absolute_shift"]["mean"]),
                    number(within[m]["mean_absolute_shift"]["sample_sd"]),
                    number(within[m]["best_shift"]),
                    number(within[m]["worst_shift"]),
                    f"{within[m]['valid_rotated_cells']} / {within[m]['planned_rotated_cells']}",
                ]
                for m in PROJECTED
            ],
        ),
        "",
        table(
            ["Init seed", "Method", "Mean absolute shift", "Best shift", "Worst shift"],
            [
                [
                    s["initialization_seed"],
                    LABELS[m],
                    number(r["mean_absolute_shift"]),
                    number(r["best_shift"]),
                    number(r["worst_shift"]),
                ]
                for s in summary["by_seed"]
                for m, r in s["sensitivity"].items()
            ],
        ),
        "",
        table(
            [
                "Orientation",
                "Method",
                "Mean signed shift",
                "Seed SD",
                "Mean absolute shift",
                "Seed SD (absolute)",
            ],
            [
                [
                    NAMES[q],
                    LABELS[m],
                    number(r["shift"]["mean"]),
                    number(r["shift"]["sample_sd"]),
                    number(r["absolute_shift"]["mean"]),
                    number(r["absolute_shift"]["sample_sd"]),
                ]
                for m in PROJECTED
                for q, r in within[m]["by_orientation"].items()
            ],
        ),
        "",
        "The contrasts below are plan B minus A at fixed seed and orientation. Absolute-shift contrasts are included in the JSON and CSV exports.",
        "",
        table(
            [
                "Init seed",
                "Orientation",
                "Repro shift contrast",
                "Pooled shift contrast",
                "Δ contrast",
                "Δ change contrast",
            ],
            [
                [
                    r["initialization_seed"],
                    NAMES[r["orientation"]],
                    number(r[REPRO]["shift"]),
                    number(r[POOLED]["shift"]),
                    number(r[DELTA]),
                    number(r[EFFECT]),
                ]
                for r in summary["plan_b_minus_a"]
            ],
        ),
        "",
        "## Numerical controls, memory, and replay",
        "",
        table(
            ["Diagnostic", "Maximum error"],
            [
                [k.replace("_", " "), f"{v:.3e}"]
                for k, v in _max_diagnostics(raw).items()
            ],
        ),
        "",
    ]
    memory = [r["memory_final"] for r in arms.values() if "memory_final" in r]
    final_bytes = sorted({r["total_state_bytes"] for r in memory})
    if memory:
        roles = _memory_flat(memory[0])
        lines.extend(
            [
                f"Measured final persistent state across arms (bytes): {', '.join(f'{n:,}' for n in final_bytes)}. The table gives the tensor-role breakdown for the first measured final allocation. Matched runs compare the actual tensor roles, shapes, dtypes and storage at initialization, after step 1, and at the endpoint.",
                "",
                table(
                    ["Tensor role", "Bytes"],
                    [
                        [k.removesuffix("_bytes").replace("_", " "), f"{v:,}"]
                        for k, v in roles.items()
                    ],
                ),
                "",
            ]
        )
    replays = [r for r in arms.values() if r.get("replay")]
    lines.extend(
        [
            table(
                ["Replayed arm", "Restored step", "Through step", "Exact replay"],
                [
                    [
                        r["identity"]["run_id"],
                        r["replay"].get("resumed_after_step", "—"),
                        r["replay"].get("through_step", "—"),
                        str(r["replay"]["verified"]),
                    ]
                    for r in replays
                ],
            ),
            "",
            "Replay compares model tensors and the entire optimizer state, including frozen bases, projected moments, common AdamW moments and counters. It also compares all resumed training and validation rows, including the final loss, with timing fields excluded.",
            "",
            "## Runtime, failures, and interpretation",
            "",
            f"The two-update matched profile took {profile['wall_seconds']:.2f} s wall time and peaked at {profile['process_peak_rss_bytes'] / 2**20:.1f} MiB RSS. The full sequential phase took {runtime['wall_seconds']:.2f} s wall time and {runtime['process_cpu_seconds']:.2f} s process CPU time, with peak RSS {runtime['process_peak_rss_bytes'] / 2**20:.1f} MiB. The full phase wrote {runtime['artifact_bytes_before_runtime_record'] / 2**20:.1f} MiB before its runtime record and report. RSS is the process-wide high-water mark. Persistent optimizer storage excludes model tensors, gradients, activations, and snapshots.",
            "",
        ]
    )
    failures = [r for r in arms.values() if r["status"] != "valid"]
    if failures:
        lines.extend(
            [
                f"Recorded {len(failures)} failed or blocked arms. The raw results preserve their identities, reasons, and available metrics.",
                "",
            ]
        )
        lines.extend(
            [
                f"- `{r['identity']['run_id']}` · {r['failure']['code']} · {r['failure']['detail']}"
                for r in failures
            ]
        )
        lines.append("")
    else:
        lines.extend(
            [
                "All calibrations, basis checks, optimizer arms, and prespecified replays completed successfully.",
                "",
            ]
        )
    means = [selection[q][DELTA]["mean"] for q in orientations]
    if None not in means:
        if all(v < 0 for v in means):
            direction = (
                "The equal-seed mean favored reproducibility at all three orientations."
            )
        elif all(v > 0 for v in means):
            direction = (
                "The equal-seed mean favored pooled energy at all three orientations."
            )
        else:
            direction = "The equal-seed comparison did not retain the same strict winner across all orientations."
        lines.extend(
            [
                f"{direction} At the individual seed and plan level, {counts['winner_reversals']} of {counts['measured_rotated_comparisons']} comparable rotations reversed the winner. Only three warm starts are independent. Orientation and calibration results are repeated measurements on those models.",
                "",
            ]
        )
    lines.extend(
        [
            "These controls show how the coordinatewise adaptive update contributes to the observed comparison at fixed subspaces. The historical result combines two schedules, and this diagnostic cannot attribute its entire difference to coordinates. Future fixed-subspace evaluations can report orientation controls alongside subspace selection and evaluate coordinate-dependent versus rotation-equivariant adaptivity under matched state budgets.",
            "",
            "## Measured plots and exports",
            "",
            "- [Final validation loss by method and orientation](plots/final_validation_loss.png)",
            "- [Canonical versus rotated within-method shifts](plots/within_method_loss_shifts.png)",
            "- [Matched Δ by orientation](plots/matched_method_differences.png)",
            "- [Winner reversals](plots/winner_reversals.png)",
            "- [Persistent optimizer memory](plots/persistent_optimizer_memory.png)",
            "",
            "[Run records](raw_results.json) · [Summary](summary.json) · [Arms](arms.csv) · [Matched differences](matched_differences.csv) · [Orientation shifts](orientation_shifts.csv) · [Seed summaries](seed_aggregates.csv) · [Training](training.csv) · [Validation](validation.csv) · [Memory](memory.csv) · [Replay](replay.json) · [Runtime](runtime.json)",
            "",
        ]
    )
    with (output / "report.md").open("x", encoding="utf-8") as stream:
        stream.write("\n".join(lines))
