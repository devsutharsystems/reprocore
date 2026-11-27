"""Matched contrasts, descriptive decision gates and exports for Task 018."""

import csv
import math
from statistics import fmean, stdev

from reprocore.analysis.reproducibility import write_report

SELECTORS = ("reproducibility", "energy_pooled", "random_R1", "random_R2")
FIRST_ORDER = ("first_order-0.003", "first_order-0.010", "first_order-0.030")
DISPLAY = {
    "reproducibility": "Repro",
    "energy_pooled": "Pooled",
    "random_R1": "Random R1",
    "random_R2": "Random R2",
    "random_average": "Random mean",
    "adamw": "Full AdamW",
    **{key: key.replace("first_order-", "First-order ") for key in FIRST_ORDER},
}
MODES = ("adaptive", "tail_only", "first_order", "adamw")


def outcome(run, step):
    if run["status"] != "valid":
        return None
    return next((row["loss"] for row in run["validation"] if row["step"] == step), None)


def _delta(left, right):
    return left - right if left is not None and right is not None else None


def _mean_complete(values):
    values = tuple(values)
    return (
        fmean(values) if values and all(value is not None for value in values) else None
    )


def comparisons(config, design, runs):
    rows = []
    for step in config["endpoints"].values():
        for block in design["blocks"]:
            plan = block["plan"]
            seed = block["seed"]
            arms = block["runs"]
            effects = {}
            all_adaptive = {
                selector: arms[f"{selector}-adaptive"] for selector in SELECTORS
            }

            def add(
                family,
                name,
                left_ids,
                right_ids,
                left=None,
                right=None,
                *,
                step=step,
                seed=seed,
                plan=plan,
            ):
                if left is None:
                    left = _mean_complete(outcome(runs[key], step) for key in left_ids)
                if right is None:
                    right = _mean_complete(
                        outcome(runs[key], step) for key in right_ids
                    )
                rows.append(
                    {
                        "family": family,
                        "contrast": name,
                        "step": step,
                        "seed": seed,
                        "plan": plan,
                        "left_runs": left_ids,
                        "right_runs": right_ids,
                        "left": left,
                        "right": right,
                        "delta": _delta(left, right),
                    }
                )
                return rows[-1]["delta"]

            repro = all_adaptive["reproducibility"]
            for selector in SELECTORS[1:]:
                add("selector", selector, [repro], [all_adaptive[selector]])
            add(
                "selector",
                "random_average",
                [repro],
                [all_adaptive["random_R1"], all_adaptive["random_R2"]],
            )

            shared_plan = plan == next(iter(config["selection"]["plans"]))
            for selector, adaptive in all_adaptive.items():
                tail = arms[f"{selector}-tail_only"]
                if selector.startswith("random_") and not shared_plan:
                    effects[selector] = _delta(
                        outcome(runs[adaptive], step), outcome(runs[tail], step)
                    )
                    continue
                effects[selector] = add("ablation", selector, [adaptive], [tail])
                if selector.startswith("random_"):
                    rows[-1]["plan"] = None
                for rate in FIRST_ORDER:
                    add(
                        "first_order", f"{selector} vs {rate}", [adaptive], [arms[rate]]
                    )
                    if selector.startswith("random_"):
                        rows[-1]["plan"] = None
                add("adamw", selector, [adaptive], [arms["adamw"]])
                if selector.startswith("random_"):
                    rows[-1]["plan"] = None

            for selector in SELECTORS[1:]:
                tail = arms[f"{selector}-tail_only"]
                rows.append(
                    {
                        "family": "ablation_difference",
                        "contrast": selector,
                        "step": step,
                        "seed": seed,
                        "plan": plan,
                        "left_runs": [repro, arms["reproducibility-tail_only"]],
                        "right_runs": [all_adaptive[selector], tail],
                        "left": effects["reproducibility"],
                        "right": effects[selector],
                        "delta": _delta(effects["reproducibility"], effects[selector]),
                    }
                )
    return rows


def aggregate(rows, seeds):
    cells = {}
    for row in rows:
        key = (row["family"], row["contrast"], row["step"])
        cells.setdefault(key, []).append(row)
    summaries = []
    for (family, contrast, step), group in cells.items():
        by_seed = {
            str(seed): _mean_complete(
                row["delta"] for row in group if row["seed"] == seed
            )
            for seed in seeds
        }
        deltas = [row["delta"] for row in group if row["delta"] is not None]
        complete = all(mean is not None for mean in by_seed.values())
        summaries.append(
            {
                "family": family,
                "contrast": contrast,
                "step": step,
                "by_seed": by_seed,
                "equal_seed_mean": fmean(by_seed.values()) if complete else None,
                "sample_sd_across_model_seeds": stdev(by_seed.values())
                if complete
                else None,
                "favorable": sum(d < 0 for d in deltas),
                "unfavorable": sum(d > 0 for d in deltas),
                "ties": sum(d == 0 for d in deltas),
                "invalid": len(group) - len(deltas),
                "best": min(deltas, default=None),
                "worst": max(deltas, default=None),
            }
        )
    return summaries


def _break_even(overhead, saving, horizon):
    return {
        "incremental_precompute_seconds": overhead,
        "seconds_saved_per_update": saving,
        "break_even_updates": (math.ceil(overhead / saving) if saving > 0 else None)
        if overhead > 0
        else (0 if saving >= 0 else None),
        "net_seconds_saved_at_horizon": horizon * saving - overhead,
    }


def compute_summary(config, design, runs, basis_manifest):
    calibration = [row for row in basis_manifest.values() if "selection_timings" in row]
    random_cost = [
        row["random_basis_generation_seconds"]
        for row in basis_manifest.values()
        if "random_basis_generation_seconds" in row
    ]
    breakdown = {
        "calibration_gradient_extraction_seconds": sum(
            row["selection_timings"]["gradient_a_seconds"]
            + row["selection_timings"]["gradient_b_seconds"]
            for row in calibration
        ),
        "joint_svd_and_basis_seconds": sum(
            row["selection_timings"]["joint_selection_seconds"] for row in calibration
        ),
        "joint_calibration_audit_seconds": sum(
            row["selection_timings"]["selection_audit_seconds"] for row in calibration
        ),
        "random_basis_generation_seconds": sum(random_cost),
        "calibration_cells_measured": len(calibration),
        "random_bundles_measured": len(random_cost),
    }
    per_mode = {}
    for mode in MODES:
        group = [
            run
            for run in runs.values()
            if run["spec"]["mode"] == mode and run["status"] == "valid"
        ]
        if group:
            per_mode[mode] = {
                "runs": len(group),
                **{
                    key: sum(run["timing"][key] for run in group)
                    for key in (
                        "wall_seconds_excluding_replay",
                        "optimizer_seconds",
                        "forward_backward_seconds",
                        "evaluation_seconds",
                        "clipping_seconds",
                        "diagnostic_seconds",
                    )
                },
            }
    output = {
        "precompute": breakdown,
        "training_by_mode": per_mode,
        "break_even_vs": {},
    }
    if (
        not all(run["status"] == "valid" for run in runs.values())
        or len(calibration) != 6
        or len(random_cost) != 6
    ):
        return output
    measured = {}
    for block in design["blocks"]:
        for method in (*SELECTORS, "adamw"):
            key = f"{method}-adaptive" if method != "adamw" else method
            run = runs[block["runs"][key]]
            measured.setdefault(method, []).append(
                run["timing"]["update_compute_seconds"] / len(run["training"])
            )
    timings = {method: fmean(values) for method, values in measured.items()}
    total_calibration = sum(
        value
        for key, value in breakdown.items()
        if key.startswith(("calibration_gradient", "joint_"))
    )
    setup = total_calibration / len(calibration)
    random_setup = fmean(random_cost)
    horizon = config["endpoints"]["primary"]
    for reference, seconds, overhead in (
        (
            "random_average",
            fmean(timings[method] for method in SELECTORS[2:]),
            setup - random_setup,
        ),
        ("energy_pooled", timings["energy_pooled"], 0.0),
        ("adamw", timings["adamw"], setup),
    ):
        output["break_even_vs"][reference] = _break_even(
            overhead, seconds - timings["reproducibility"], horizon
        )
    output["mean_update_compute_seconds_by_method"] = timings
    output["standalone_repro_calibration_seconds_conservative"] = setup
    return output


def decisions(config, summaries, runs, compute):
    margin = config["margin"]
    endpoint = config["endpoints"]["primary"]
    entries = {
        (r["family"], r["contrast"]): r for r in summaries if r["step"] == endpoint
    }
    pooled = entries["selector", "energy_pooled"]
    random_ref = entries["selector", "random_average"]
    adaptive = entries["ablation", "reproducibility"]
    rate_means = {
        rate: entries["first_order", f"reproducibility vs {rate}"]["equal_seed_mean"]
        for rate in FIRST_ORDER
    }

    def gate(value, predicate):
        return None if value is None else predicate(value)

    known_means = [value for value in rate_means.values() if value is not None]
    consistency = [
        sum(value < 0 for value in row["by_seed"].values() if value is not None)
        for row in (pooled, random_ref)
    ]
    states = all(run["status"] == "valid" for run in runs.values())
    replay = [run["replay"] for run in runs.values() if run["spec"]["replay"]]
    replay_ok = len(replay) == 6 and all(
        row and row["status"] == "exact" for row in replay
    )
    cost = compute["break_even_vs"].get("random_average")
    results = (
        (
            gate(pooled["equal_seed_mean"], lambda d: d <= -margin),
            pooled["equal_seed_mean"],
        ),
        (
            gate(random_ref["equal_seed_mean"], lambda d: d <= -margin),
            random_ref["equal_seed_mean"],
        ),
        (
            None
            if any(row["equal_seed_mean"] is None for row in (pooled, random_ref))
            else min(consistency) >= 2,
            consistency,
        ),
        (
            gate(adaptive["equal_seed_mean"], lambda d: d <= -margin),
            adaptive["equal_seed_mean"],
        ),
        (
            False
            if any(value > margin for value in known_means)
            else (True if len(known_means) == len(FIRST_ORDER) else None),
            rate_means,
        ),
        (
            None
            if not states or not replay_ok or cost is None
            else cost["net_seconds_saved_at_horizon"] >= 0,
            {
                "complete_state_audits": states,
                "exact_replay": replay_ok,
                "cost_vs_random_average": cost,
            },
        ),
    )
    return [
        {
            "criterion": i,
            "rule": rule,
            "status": {True: "passed", False: "failed", None: "inconclusive"}[verdict],
            "evidence": evidence,
        }
        for i, (rule, (verdict, evidence)) in enumerate(
            zip(config["criteria"], results, strict=True), 1
        )
    ]


def _csv(path, rows):
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("x", newline="", encoding="utf-8") as stream:
        if columns:
            writer = csv.DictWriter(stream, fieldnames=columns)
            writer.writeheader()
            writer.writerows(rows)


def _group_name(spec):
    return (
        spec["variant"].removeprefix(f"{spec['plan']}-")
        if spec["plan"]
        else spec["variant"]
    )


def _state_rows(runs):
    return [
        {
            "run": run["spec"]["id"],
            "mode": run["spec"]["mode"],
            "step": int(step),
            "parameter": name,
            "path": record["path"],
            "tensor": key,
            **tensor,
        }
        for run in runs.values()
        for step, memory in run["memory"].items()
        for name, record in memory["parameters"].items()
        for key, tensor in record["tensors"].items()
    ]


def export(output, config, design, runs, basis_manifest, runtime, profile, issues):
    seeds = [pair["initialization_seed"] for pair in config["checkpoints"]]
    pairs = comparisons(config, design, runs)
    summaries = aggregate(pairs, seeds)
    compute = compute_summary(config, design, runs, basis_manifest)
    gates = decisions(config, summaries, runs, compute)
    failures = {key: run["failure"] for key, run in runs.items() if "failure" in run}
    replay = {key: run["replay"] for key, run in runs.items() if run["spec"]["replay"]}
    audit = {
        "phase_issues": issues,
        "runs": failures,
        "calibration_and_random_bases": {
            key: row for key, row in basis_manifest.items() if row["status"] != "valid"
        },
        "primary_blocks": [
            {
                **block,
                "invalid_selector_runs": [
                    key
                    for key in SELECTORS
                    if runs[block["runs"][f"{key}-adaptive"]]["status"] != "valid"
                ],
            }
            for block in design["blocks"]
        ],
    }
    state_rows = _state_rows(runs)
    measures = {
        "endpoints": config["endpoints"],
        "planned_runs": len(runs),
        "valid_runs": sum(run["status"] == "valid" for run in runs.values()),
        "comparisons": pairs,
        "seed_summaries": summaries,
        "decisions": gates,
        "compute": compute,
        "runtime": runtime,
    }
    for name, data in (
        (
            "raw_results",
            {"design": design, "runs": runs, "basis_manifest": basis_manifest},
        ),
        ("summary", measures),
        ("failure_audit", audit),
        ("replay", replay),
        ("compute", compute),
        ("profile_export", profile),
        ("runtime", runtime),
    ):
        write_report(output / f"{name}.json", data)
    endpoints = [
        {
            **run["spec"],
            "status": run["status"],
            "loss_step_0": outcome(run, 0),
            "loss_step_40": outcome(run, 40),
            "loss_step_80": outcome(run, 80),
            "failure": run.get("failure", {}).get("code"),
            **run.get("timing", {}),
        }
        for run in runs.values()
    ]
    _csv(output / "endpoints.csv", endpoints)
    _csv(
        output / "training.csv",
        [
            {"run": run["spec"]["id"], **row}
            for run in runs.values()
            for row in run["training"]
        ],
    )
    _csv(
        output / "validation.csv",
        [
            {"run": run["spec"]["id"], **row}
            for run in runs.values()
            for row in run["validation"]
        ],
    )
    _csv(output / "comparisons.csv", pairs)
    _csv(
        output / "seed_summaries.csv",
        [
            {
                **{key: value for key, value in row.items() if key != "by_seed"},
                **{f"seed_{key}": value for key, value in row["by_seed"].items()},
            }
            for row in summaries
        ],
    )
    _csv(output / "state_tensors.csv", state_rows)
    _csv(output / "decisions.csv", gates)
    if measures["valid_runs"]:
        from .strong_baselines_plots import plots

        plots(output, config, runs, pairs, summaries)
    report = markdown(
        config,
        design,
        runs,
        endpoints,
        pairs,
        summaries,
        compute,
        gates,
        replay,
        audit,
        runtime,
        profile,
    )
    with (output / "report.md").open("x", encoding="utf-8") as stream:
        stream.write(report)
    return measures


def _fmt(value, *, signed=False):
    if value is None:
        return "unavailable"
    return f"{value:+.9f}" if signed else f"{value:.9f}"


def _table(lines, header, rows):
    lines.extend(
        (
            "",
            "| " + " | ".join(header) + " |",
            "| " + " | ".join("---" for _ in header) + " |",
        )
    )
    lines.extend("| " + " | ".join(str(x) for x in row) + " |" for row in rows)
    lines.append("")


def _contrast_label(label):
    return " vs ".join(DISPLAY.get(item, item) for item in label.split(" vs "))


def markdown(
    config,
    design,
    runs,
    endpoints,
    pairs,
    summaries,
    compute,
    gates,
    replay,
    audit,
    runtime,
    profile,
):
    n_valid = sum(row["status"] == "valid" for row in endpoints)
    by_key = {(row["family"], row["contrast"], row["step"]): row for row in summaries}
    primary = config["endpoints"]["primary"]
    secondary = config["endpoints"]["secondary"]
    selector = {
        key: by_key["selector", key, primary]["equal_seed_mean"]
        for key in SELECTORS[1:] + ("random_average",)
    }
    repro_tail = by_key["ablation", "reproducibility", primary]["equal_seed_mean"]
    passed = all(gate["status"] == "passed" for gate in gates)
    lines = [
        "# Task 018 · Strong baselines and residual-tail ablation",
        "",
        (
            f"**{n_valid}/{len(design['runs'])} unique optimizer runs valid.** "
            f"Repro minus pooled at step 80 was **{_fmt(selector['energy_pooled'], signed=True)}** nats/token. "
            f"Repro minus the repeated random average was **{_fmt(selector['random_average'], signed=True)}**. "
            f"Repro adaptive minus its residual-only control was **{_fmt(repro_tail, signed=True)}**."
        ),
        "",
        (
            "The cohort meets the provisional advancement gates. Dynamic allocation still needs direct evidence about useful time variation."
            if passed
            else "The study does not meet the provisional advancement gates. Postpone dynamic optimizer-state allocation."
        ),
        "",
        "## Frozen design and provenance",
        "",
        (
            f"Protocol SHA-256 `{runtime.get('protocol_sha256', 'unavailable')}`. Starting Git HEAD "
            f"`{config.get('source_revision', {}).get('git_head', config['git_head'])}`. "
            "The Task 016 cohort was reused, so this is exploratory. The three model initializations are the independent units. "
            "The comparison uses validation and keeps the previously evaluated official test shard unopened."
        ),
        "",
        (
            "[Protocol](../protocol.json) · [Seal](../protocol.sha256) · [Design](../design.json) · "
            "[Checkpoint and model tensor hashes](../model_provenance.json) · [Warm-start recipe](../warm_start_recipe.json) · "
            "[Corpus fingerprint and shard hashes](../dataset_manifest.json) · [Tokenizer hash](../tokenizer_provenance.json)"
        ),
        "",
        (
            "The warm starts used the original Task 008 recipe for 80 updates. Every continuation starts from the "
            "identical archived weights within a seed and fresh optimizer moments. Task 013’s training-only sampler "
            "produced 640 distinct windows at seed 234 after excluding all 32 historical calibration windows. "
            "The historical plans have eight windows per gradient, with 32 distinct source articles across the two plans. "
            "The random controls use Gaussian QR keyed by basis seed, initialization and matrix identity, with a positive "
            "diagonal sign convention and FP32 Gram checks. R1 and R2 use seeds 250 and 251. Their adaptive and tail-only "
            "runs are shared across plans, as are the first-order grid and full AdamW. Six planned blocks reference 48 unique runs."
        ),
        "",
        (
            "[Calibration A](../calibration_A.json) · [Calibration B](../calibration_B.json) · "
            "[Schedule and window fingerprints](../schedule_234.json) · [Frozen basis hashes, orthogonality and calibration audit](../basis_manifest.json)"
        ),
        "",
        (
            "All arms use CPU FP32, 80 updates, batch size 8, context 64, global clipping 1.0, decay 0.01, and "
            "ordinary AdamW at 0.003, betas (0.9, 0.999), epsilon 1e-8 wherever the arm uses ordinary AdamW. "
            "The 12 eligible matrices use rank-4 bases from rank-8 candidates where applicable. "
            "Validation schedules are steps 0, 20, 40, 60 and 80 with full token weighting. "
            "The selected first-order rates are 0.003, 0.010 and 0.030, with decay still scaled by 0.003."
        ),
        "",
        "## Research questions",
        "",
    ]
    _table(
        lines,
        ["Question", "Measured outcome"],
        [
            (
                "Q1 · Repro vs pooled",
                f"Step 80 {_fmt(selector['energy_pooled'], signed=True)}. Margin gate {gates[0]['status']}.",
            ),
            (
                "Q2 · Repro vs random",
                f"R1 {_fmt(selector['random_R1'], signed=True)}, R2 {_fmt(selector['random_R2'], signed=True)}, repeated average {_fmt(selector['random_average'], signed=True)}. Margin gate {gates[1]['status']}.",
            ),
            (
                "Q3 · Adaptive component",
                f"Repro adaptive minus tail {_fmt(repro_tail, signed=True)}. Margin gate {gates[3]['status']}.",
            ),
            (
                "Q4 · First-order grid",
                ", ".join(
                    f"{rate.removeprefix('first_order-')} {_fmt(value, signed=True)}"
                    for rate, value in gates[4]["evidence"].items()
                )
                + f". Grid gate {gates[4]['status']}.",
            ),
            (
                "Q5 · Endpoint sensitivity",
                "Step 40 Repro minus pooled "
                + _fmt(
                    by_key["selector", "energy_pooled", secondary]["equal_seed_mean"],
                    signed=True,
                )
                + ", Repro minus random mean "
                + _fmt(
                    by_key["selector", "random_average", secondary]["equal_seed_mean"],
                    signed=True,
                )
                + ". The separate step-80 estimates appear above.",
            ),
            (
                "Q6 · Calibration cost",
                f"Compute gate {gates[5]['status']}. See break-even and storage below.",
            ),
        ],
    )
    lines += ["## Validation endpoints", ""]
    _table(
        lines,
        ["Unique run", "Status", "Step 40", "Step 80"],
        [
            (
                row["id"],
                row["status"],
                _fmt(row["loss_step_40"]),
                _fmt(row["loss_step_80"]),
            )
            for row in endpoints
        ],
    )
    sections = {
        "selector": "Matched adaptive selectors",
        "ablation": "Adaptive component vs residual tail only",
        "ablation_difference": "Adaptive component effect for Repro minus each other selector’s effect",
        "first_order": "Adaptive vs each prespecified first-order rate",
        "adamw": "Adaptive vs restarted full AdamW",
    }
    lines += [
        (
            "Deltas subtract the reference from the first arm. Negative values favor the first arm. "
            "The random average repeats the two shared runs in each calibration block. For shared mechanism or "
            "reference comparisons with random arms, entries appear once per seed. A missing required comparison "
            "makes that full-cohort estimate unavailable. Sample SD is descriptive across three seed means."
        ),
        "",
    ]
    for family, title in sections.items():
        lines.extend((f"## {title}", ""))
        if family == "ablation":
            lines.extend(
                (
                    (
                        "The intervention removes the entire projected adaptive update, including any update in the selected "
                        "directions. The effect combines direction coverage and adaptivity. Tail-only uses less persistent state."
                    ),
                    "",
                )
            )
        if family == "first_order":
            lines.extend(
                (
                    (
                        "The hybrid first-order/AdamW arms have lower state and a prespecified rate grid. "
                        "Each grid entry is reported separately as a diagnostic comparison."
                    ),
                    "",
                )
            )
        if family == "adamw":
            lines.extend(("Full AdamW is a higher-state reference.", ""))
        pair_lookup = {
            (row["contrast"], row["step"], row["seed"], row["plan"]): row
            for row in pairs
            if row["family"] == family
        }
        _table(
            lines,
            ["Contrast", "Seed", "Plan", "Δ step 40", "Δ step 80"],
            [
                (
                    _contrast_label(contrast),
                    seed,
                    plan or "shared",
                    _fmt(
                        pair_lookup[contrast, secondary, seed, plan]["delta"],
                        signed=True,
                    ),
                    _fmt(row["delta"], signed=True),
                )
                for (contrast, step, seed, plan), row in pair_lookup.items()
                if step == primary
            ],
        )
        _table(
            lines,
            [
                "Contrast",
                "Step",
                "Seed 186",
                "Seed 188",
                "Seed 190",
                "Equal-seed Δ",
                "Sample SD",
                "Favorable / unfavorable / tie / invalid",
                "Best",
                "Worst",
            ],
            [
                (
                    _contrast_label(row["contrast"]),
                    row["step"],
                    *(_fmt(value, signed=True) for value in row["by_seed"].values()),
                    _fmt(row["equal_seed_mean"], signed=True),
                    _fmt(row["sample_sd_across_model_seeds"]),
                    "/".join(
                        str(row[key])
                        for key in ("favorable", "unfavorable", "ties", "invalid")
                    ),
                    _fmt(row["best"], signed=True),
                    _fmt(row["worst"], signed=True),
                )
                for row in summaries
                if row["family"] == family
            ],
        )
    lines += [
        "## Memory, runtime and update diagnostics",
        "",
        (
            "Storage is the measured live tensor storage. AdamW moments are lazy until the first real update. "
            "Model parameters are separate. RSS is the cumulative process high-water for sequential execution."
        ),
        "",
    ]
    _table(
        lines,
        [
            "Mode",
            "Model bytes",
            "Optimizer bytes at construction",
            "Optimizer bytes at step 1",
            "Optimizer bytes at step 80",
            "Selected first / second / counter / basis bytes at 80",
            "Common first / second / counter bytes at 80",
        ],
        [
            _memory_summary(
                mode,
                [
                    run
                    for run in runs.values()
                    if run["spec"]["mode"] == mode and run["status"] == "valid"
                ],
                primary,
            )
            for mode in MODES
        ],
    )
    _table(
        lines,
        ["Precompute component", "Seconds"],
        [
            (name.replace("_", " "), f"{value:.6f}")
            for name, value in compute["precompute"].items()
            if name.endswith("seconds")
        ],
    )
    _table(
        lines,
        [
            "Mode",
            "Runs",
            "Forward/backward s",
            "Clipping s",
            "Optimizer s",
            "Validation s",
            "Diagnostics s",
            "Run wall s",
        ],
        [
            (
                mode,
                row["runs"],
                *(
                    f"{row[key]:.4f}"
                    for key in (
                        "forward_backward_seconds",
                        "clipping_seconds",
                        "optimizer_seconds",
                        "evaluation_seconds",
                        "diagnostic_seconds",
                        "wall_seconds_excluding_replay",
                    )
                ),
            )
            for mode, row in compute["training_by_mode"].items()
        ],
    )
    _table(
        lines,
        [
            "Reference",
            "Incremental calibration s",
            "Repro compute savings s/update",
            "Break-even updates",
            "Repro net seconds saved at 80",
        ],
        [
            (
                _contrast_label(reference),
                f"{row['incremental_precompute_seconds']:.6f}",
                f"{row['seconds_saved_per_update']:+.7f}",
                row["break_even_updates"]
                if row["break_even_updates"] is not None
                else "no finite break-even",
                f"{row['net_seconds_saved_at_horizon']:+.6f}",
            )
            for reference, row in compute["break_even_vs"].items()
        ],
    )
    lines += [
        (
            "The compute estimate extrapolates observed mean forward/backward, clipping and optimizer time. It excludes "
            "validation, diagnostics, snapshot I/O and startup. Repro is charged all shared gradient extraction, SVD, "
            "basis and audit time against random selection and full AdamW. Against pooled energy both use the measured joint "
            "setup, so incremental setup is treated as zero. The timing is sequential and sensitive to execution order and system load."
        ),
        "",
        (
            f"Synthetic profile guarded estimate {profile.get('estimated_total_seconds_with_safety_allowance', 'unavailable')} s. "
            f"Study runtime through measurement {runtime.get('wall_seconds_through_measurement', 'unavailable')} s. "
            f"Measurement high-water RSS {runtime.get('process_peak_rss_bytes_through_measurement', 'unavailable')} bytes. "
            "The complete CLI runtime and final RSS are recorded separately after export."
        ),
        "",
        "[Synthetic profile](../profile.json) · [Complete runtime and peak RSS](../execution.json) · [Compute](compute.json) · [State tensor CSV](state_tensors.csv)",
        "",
    ]
    diagnostic_keys = (
        "gradient_norm_before_clip",
        "selected_gradient_norm_after_clip",
        "projected_gradient_norm",
        "residual_gradient_norm",
        "projected_update_norm",
        "residual_update_norm",
        "net_parameter_update_norm_including_decay",
        "projected_update_fraction",
    )
    _table(
        lines,
        [
            "Arm",
            "Global grad",
            "Eligible clipped grad",
            "Projected grad",
            "Tail grad",
            "Projected update",
            "Tail update",
            "Net model update",
            "Projected fraction",
        ],
        _diagnostic_means(runs, diagnostic_keys),
    )
    lines += [
        (
            "Norms are arithmetic means of per-update norms over the valid unique runs in each row. "
            "The projected fraction uses the L2 norm of projected and residual component norms. "
            "The net model update includes decoupled decay and common parameters. "
            "Per-step nonfinite incidence is recorded in the trajectory, and failed steps appear in the failure audit."
        ),
        "",
        "[Per-step diagnostics and losses](training.csv) · [Validation](validation.csv) · [Raw JSON](raw_results.json) · [Matched CSV](comparisons.csv) · [Seed CSV](seed_summaries.csv)",
        "",
        "## Deterministic replay and failures",
        "",
    ]
    _table(
        lines,
        ["Run", "Replay status"],
        [(key, row["status"] if row else "unavailable") for key, row in replay.items()],
    )
    lines += [
        (
            f"{len(audit['runs'])} invalid or blocked runs. {len(audit['phase_issues'])} phase failures. "
            "Replay verifies step 40 restoration and step 80 model tensors, optimizer tensors, bases, counters, RNG, "
            "training rows and validation metrics. Timing and RSS are excluded from equality."
        ),
        "",
        "[Replay audit](replay.json) · [Failure audit and block validity](failure_audit.json)",
        "",
        "## Provisional decision criteria",
        "",
        config["margin_rationale"],
    ]
    _table(
        lines,
        ["Criterion", "Rule", "Status"],
        [(row["criterion"], row["rule"], row["status"]) for row in gates],
    )
    lines += [
        "[Machine-readable criterion evidence](decisions.csv)",
        "",
        "## Figures",
        "",
        "[Validation curves](plots/validation_loss.png) · [Step-80 selector differences](plots/selector_step80.png) · "
        "[Adaptive vs tail](plots/adaptive_tail.png) · [Step 40 vs step 80](plots/endpoints.png) · "
        "[Optimizer memory](plots/memory.png) · [Training loss vs measured compute](plots/training_compute.png)"
        if n_valid
        else "The study has no valid trajectories for figures.",
        "",
        "## Verification and verdict",
        "",
        "[Command log and verification](../commands.md) · [Final execution checks](../verification.json)",
        "",
        (
            "The prespecified static optimizer criteria passed on this reused cohort. Assess generality and time variation before considering dynamic allocation."
            if passed
            else "Keep the fixed-subspace methods as research controls and postpone dynamic allocation. "
            "The measured selector, intervention and first-order results above define the scope of any advantage at step 80."
        ),
        "",
    ]
    return "\n".join(lines)


def _memory_summary(mode, group, step):
    if not group:
        return (mode, *("unavailable",) * 6)
    memory = group[0]["memory"]
    end = memory[str(step)]
    paths = {
        path: [
            sum(
                record["tensors"].get(key, {}).get("storage_bytes", 0)
                for record in end["parameters"].values()
                if record["path"] == path
            )
            for key in keys
        ]
        for path, keys in (
            ("selected", ("exp_avg", "exp_avg_sq", "step", "basis")),
            ("common", ("exp_avg", "exp_avg_sq", "step")),
        )
    }
    return (
        mode,
        end["model_parameter_bytes"],
        *(memory[str(i)]["total_state_bytes"] for i in (0, 1, step)),
        " / ".join(str(value) for value in paths["selected"]),
        " / ".join(str(value) for value in paths["common"]),
    )


def _diagnostic_means(runs, keys):
    groups = {}
    for run in runs.values():
        if run["status"] == "valid":
            groups.setdefault(_group_name(run["spec"]), []).extend(run["training"])
    return [
        (
            name,
            *(
                _fmt(fmean(values))
                if (values := [row[key] for row in rows if key in row])
                else "—"
                for key in keys
            ),
        )
        for name, rows in groups.items()
    ]
