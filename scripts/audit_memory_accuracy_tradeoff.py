"""Verify the local Task 018 archive and derive the Task 019 evidence without training."""

import argparse
import csv
import io
import json
from collections import Counter, defaultdict
from hashlib import file_digest, sha256
from math import ceil, isclose, isfinite
from pathlib import Path
from statistics import fmean, stdev
from tempfile import NamedTemporaryFile

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = Path("results/task018_strong_baselines")
LOCAL = Path("results/task019_tradeoff")
PUBLIC = Path("docs/evidence")
CONFIG = "configs/wikitext2_strong_baselines_v1.json"
PROTOCOL_SHA = "c2e7a0bd840e0c9995759f21096a2b3c2f1c9e42c424f8a846f9d38fa1bbdd24"
RAW_SHA = "540d5d88a19af1d46c33f0ad12df6c7f8e7383801afdf96d0fe4783f65fbe393"
REPRO = "reproducibility-adaptive"
RANDOM = {
    f"random_average-{mode}": (f"random_R1-{mode}", f"random_R2-{mode}")
    for mode in ("adaptive", "tail_only")
}
COMPARATORS = (
    "energy_pooled-adaptive",
    *RANDOM["random_average-adaptive"],
    "random_average-adaptive",
    "reproducibility-tail_only",
    "first_order-0.003",
    "first_order-0.010",
    "first_order-0.030",
    "adamw",
)
TRAIN_TIMES = (
    "forward_backward_seconds",
    "clipping_seconds",
    "optimizer_seconds",
    "diagnostic_seconds",
    "update_compute_seconds",
)


def require(condition, subject):
    if not condition:
        raise ValueError(f"Task 018 evidence mismatch: {subject}")


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


class Sources:
    def __init__(self, root):
        self.root = root
        self.inventory = {}

    def record(self, path, expected=None):
        relative = Path(path).as_posix()
        entry = self.inventory.get(relative)
        actual = entry["sha256"] if entry else digest(self.root / path)
        if expected is not None:
            require(actual == expected, f"{relative} SHA-256")
        self.inventory[relative] = {
            "sha256": actual,
            "matched_expected_sha256": expected is not None
            or bool(entry and entry["matched_expected_sha256"]),
        }
        return self.root / path

    def read(self, path, expected=None):
        return json.loads(self.record(path, expected).read_bytes())

    def sealed(self, path, expected=None):
        seal = self.record(Path(path).with_suffix(".sha256")).read_text().split()[0]
        require(expected is None or seal == expected, f"{path} seal")
        return self.read(path, seal)


def csv_bytes(rows, *, newline="\n"):
    stream = io.StringIO(newline="")
    columns = list(dict.fromkeys(key for row in rows for key in row))
    writer = csv.DictWriter(stream, columns, lineterminator=newline)
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode()


def json_bytes(value):
    return (
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n"
    ).encode()


def verify_inputs(sources, protocol, assets):
    from reprocore.optim.strong_baselines_inputs import (
        freeze_schedule,
        load_inputs,
        seed_config,
        verify_checkpoint,
    )

    dirs = {
        "task016": Path("results/task016_independent_seed_study"),
        "task008": Path("results/task008_multiseed"),
        "corpus": Path("data/wikitext-2-raw-v1"),
        "full_manifest": Path("results/task007_predictive/dataset_manifest.json"),
    }
    for name, expected in protocol["archive_sha256"].items():
        sources.record(dirs["task016"] / name, expected)
    old = sources.read(dirs["task016"] / "pre_training_protocol.json")
    for key, path in (
        ("task008_protocol", dirs["task008"] / "analysis_protocol.json"),
        (
            "task008_training_metadata",
            dirs["task008"] / "experiment/seed-180/metadata.json",
        ),
        ("task008_dataset_manifest", dirs["task008"] / "dataset_manifest.json"),
        ("full_corpus_manifest", dirs["full_manifest"]),
    ):
        sources.record(path, old["historical_inputs"][key])
    dataset = assets["dataset_manifest.json"]
    require(
        dataset["verified_partitions"] == ["train", "validation"]
        and not dataset["test_shard_opened"],
        "permitted corpus partitions",
    )
    for split in ("train", "validation"):
        shard = dataset["shards"][split]
        sources.record(dirs["corpus"] / shard["filename"], shard["sha256"])
    paths = {name: sources.root / path for name, path in dirs.items()}
    history, experiment, corpus = load_inputs(protocol, paths)
    require(corpus.manifest == dataset, "reconstructed train and validation provenance")
    for name in protocol["selection"]["plans"]:
        key = f"calibration_{name}.json"
        require(assets[key] == history[key], key)
    require(
        freeze_schedule(protocol, history, corpus) == assets["schedule_234.json"],
        "reconstructed calibration plans and continuation schedule",
    )
    for pair in protocol["checkpoints"]:
        seed = str(pair["initialization_seed"])
        locked = history["input_lock.json"]["checkpoint_records"][seed]
        warm = dirs["task016"] / "warm" / f"seed-{seed}"
        manifest = sources.read(
            warm / "training_manifest.json", locked["training_manifest_sha256"]
        )
        sources.record(warm / "metadata.json", manifest["training_metadata_sha256"])
        sources.record(warm / "metrics.jsonl", manifest["metrics_sha256"])
        sources.record(warm / locked["step_80"]["file"], pair["sha256"])
        record, shapes = verify_checkpoint(
            seed_config(experiment, pair), paths, history, pair
        )
        recorded = assets["model_provenance.json"][seed]
        require(
            shapes == protocol["eligible_parameters"]
            and {k: v for k, v in record.items() if k != "path"}
            == {k: v for k, v in recorded.items() if k != "path"},
            f"warm model provenance seed {seed}",
        )


def verify_bases(sources, bases, protocol):
    import torch

    from reprocore.optim.strong_baselines_optim import basis_record

    max_error = {"learned": 0.0, "random": 0.0}
    for key, record in bases.items():
        _, variant = key.split("-", 1)
        path = sources.record(ARCHIVE / record["file"], record["file_sha256"])
        payload = torch.load(path, map_location="cpu", weights_only=True)
        require(
            payload.keys() == record["tensors"].keys() and record["status"] == "valid",
            key,
        )
        if variant in protocol["selection"]["random_seeds"]:
            group = "random"
            require(
                record["random_seed"] == protocol["selection"]["random_seeds"][variant]
                and set(payload) == {variant},
                key,
            )
        else:
            group = "learned"
            provenance = sources.read(
                ARCHIVE / record["provenance_file"], record["provenance_sha256"]
            )
            require(provenance["timings"] == record["selection_timings"], key)
        for method, tensors in payload.items():
            require(tensors.keys() == protocol["eligible_parameters"].keys(), key)
            for name, tensor in tensors.items():
                observed = basis_record(tensor)
                saved = record["tensors"][method][name]
                require(
                    observed["shape"]
                    == [
                        protocol["eligible_parameters"][name][0],
                        protocol["selection"]["rank"],
                    ]
                    and observed["dtype"] == "torch.float32"
                    and all(
                        observed[k] == saved[k] for k in ("shape", "dtype", "sha256")
                    )
                    and saved["max_abs_gram_error"] <= 1e-5,
                    f"{key} {method} {name} basis identity",
                )
                max_error[group] = max(max_error[group], saved["max_abs_gram_error"])
    return max_error


def measure_snapshot(payload, mode, eligible):
    from reprocore.optim.fixed_subspace import measure_state

    optimizer = payload["optimizer"]
    names = payload["parameter_names"]
    selected = optimizer.get("selected", {})
    if mode == "tail_only":
        selected = {
            name: {"basis": tensor} for name, tensor in optimizer["bases"].items()
        }
    ordinary = optimizer if mode == "adamw" else optimizer["common"]
    ordinary_names = names if mode == "adamw" else optimizer["common_names"]
    states = dict(
        zip(
            ordinary_names,
            (ordinary["state"][i] for i in ordinary["param_groups"][0]["params"]),
            strict=True,
        )
    )
    common = {name: state for name, state in states.items() if name not in eligible}
    if mode == "adamw":
        selected = {name: state for name, state in states.items() if name in eligible}
    for record in (*selected.values(), *common.values()):
        if "step" in record:
            require(
                record["step"].item() == payload["completed_step"], "saved step counter"
            )
    storage = {}
    for name in names:
        item = payload["model"][name].untyped_storage()
        storage[item.data_ptr()] = item.nbytes()
    return {
        **measure_state(selected, common),
        "model_parameter_bytes": sum(storage.values()),
    }


def account_memory(record):
    components = Counter()
    labels = {
        "basis": "basis",
        "exp_avg": "first_moment",
        "exp_avg_sq": "second_moment",
        "step": "step_counter",
    }
    for matrix in record["parameters"].values():
        for tensor, info in matrix["tensors"].items():
            label = labels.get(tensor, "other")
            path = "fixed" if label == "basis" else matrix["path"]
            components[path, label] += info["storage_bytes"]
    return {
        **{
            f"{path}_{label}_bytes": components[path, label]
            for path in ("selected", "common")
            for label in ("first_moment", "second_moment", "step_counter", "other")
        },
        "fixed_basis_bytes": components["fixed", "basis"],
        "common_adamw_bytes": sum(
            size for (path, _), size in components.items() if path == "common"
        ),
        "optimizer_state_bytes": sum(components.values()),
        "model_parameter_bytes": record["model_parameter_bytes"],
        "combined_bytes": sum(components.values()) + record["model_parameter_bytes"],
    }


def distinct_runs(specs, blocks):
    expected = {spec["id"]: spec for spec in specs}
    used = {run for block in blocks for run in block["runs"].values()}
    require(
        len(expected) == len(specs) and expected.keys() == used, "unique run design"
    )
    return expected


def total(values):
    values = tuple(values)
    return sum(values) if values and all(v is not None for v in values) else None


def mean(values):
    values = tuple(values)
    return fmean(values) if total(values) is not None else None


def difference(left, right):
    return left - right if left is not None and right is not None else None


def verify_runs(sources, protocol, assets, raw):
    import torch

    from reprocore.optim.checkpoint import FORMAT, tensor_sha256
    from reprocore.optim.strong_baselines_report import _state_rows

    design, bases = assets["design.json"], assets["basis_manifest.json"]
    require(
        raw["design"] == design and raw["basis_manifest"] == bases,
        "frozen design and bases",
    )
    specs = distinct_runs(design["runs"], design["blocks"])
    runs = raw["runs"]
    require(len(specs) == 48 and specs.keys() == runs.keys(), "completed-run manifest")
    states = {}
    starting = defaultdict(set)
    replays = {}
    schedule = [
        [w["index"] for w in batch] for batch in assets["schedule_234.json"]["batches"]
    ]
    for key, spec in specs.items():
        run = runs[key]
        source = assets["model_provenance.json"][str(spec["seed"])]
        basis = (
            bases[spec["basis_key"]]["tensors"][spec["selector"]]
            if spec["basis_key"]
            else None
        )
        identity = {
            "run": spec,
            "protocol_sha256": PROTOCOL_SHA,
            "schedule_sha256": protocol["artifact_sha256"]["schedule_234.json"],
            "warm_checkpoint_sha256": source["sha256"],
            "initial_model_tensor_sha256": source["model_tensor_sha256"],
            "basis_tensor_sha256": basis,
        }
        leaf = ARCHIVE / "runs" / key
        require(
            run["status"] == "valid"
            and run["spec"] == spec
            and run["identity"] == identity
            and sources.read(leaf / "attempt.json") == spec
            and sources.read(leaf / "result.json") == run,
            key,
        )
        training, validation = run["training"], run["validation"]
        require(
            [row["step"] for row in training] == list(range(1, 81))
            and [row["window_indices"] for row in training] == schedule
            and [row["step"] for row in validation]
            == protocol["continuation"]["evaluation_steps"]
            and all(
                row["target_tokens"] == protocol["validation_target_tokens"]
                and isfinite(row["loss"])
                for row in validation
            )
            and all(
                isfinite(row["train_loss"])
                and row["nonfinite_gradient_incidence"]
                == row["nonfinite_update_incidence"]
                == 0
                for row in training
            ),
            f"{key} loss records",
        )
        starting[spec["seed"]].add(validation[0]["loss"])
        for name, expected in {
            **{
                field: total(row.get(field) for row in training)
                for field in TRAIN_TIMES
            },
            "evaluation_seconds": total(row.get("seconds") for row in validation),
        }.items():
            require(run["timing"].get(name) == expected, f"{key} {name}")
        snapshot_steps = {80: "endpoint_sha256"}
        if spec["replay"]:
            replay = run["replay"]
            require(
                replay["status"] == "exact"
                and replay["interruption_step"] == 40
                and all(replay["restored"].values())
                and all(replay["endpoint"].values()),
                f"{key} replay",
            )
            replays[key] = replay
            snapshot_steps[40] = "interruption_sha256"
        require(spec["replay"] == bool(run["replay"]), f"{key} replay presence")
        for step, field in snapshot_steps.items():
            path = sources.record(leaf / f"step-{step}.pt", run[field])
            payload = torch.load(path, map_location="cpu", weights_only=True)
            require(
                payload["format"] == FORMAT
                and payload["completed_step"] == step
                and payload["identity"] == identity,
                f"{key} snapshot identity",
            )
            memory = measure_snapshot(
                payload, spec["mode"], protocol["eligible_parameters"]
            )
            require(memory == run["memory"]["80"], f"{key} snapshot tensor accounting")
            optimizer = payload["optimizer"]
            stored = (
                {name: data["basis"] for name, data in optimizer["selected"].items()}
                if spec["mode"] == "adaptive"
                else optimizer.get("bases", {})
            )
            require(
                {n: tensor_sha256(t) for n, t in stored.items()}
                == {n: r["sha256"] for n, r in (basis or {}).items()},
                f"{key} snapshot basis tensors",
            )
        row = account_memory(memory)
        require(row["optimizer_state_bytes"] == memory["total_state_bytes"], key)
        mode = spec["mode"]
        require(states.setdefault(mode, row) == row, f"{mode} constant memory")
    require(
        all(len(losses) == 1 for losses in starting.values()),
        "matched initial validation",
    )
    require(
        len(replays) == 6 and sources.read(ARCHIVE / "run/replay.json") == replays,
        "replay manifest",
    )
    failures = sources.read(ARCHIVE / "run/failure_audit.json")
    require(
        all(
            not failures[key]
            for key in ("phase_issues", "runs", "calibration_and_random_bases")
        )
        and failures["primary_blocks"]
        == [{**block, "invalid_selector_runs": []} for block in design["blocks"]],
        "failure audit",
    )
    for name in ("training", "validation"):
        rows = [{"run": key, **row} for key, run in runs.items() for row in run[name]]
        recorded = sources.record(ARCHIVE / f"run/{name}.csv").read_bytes()
        require(recorded == csv_bytes(rows, newline="\r\n"), f"{name} CSV rows")
    state_csv = sources.record(ARCHIVE / "run/state_tensors.csv").read_bytes()
    require(
        state_csv == csv_bytes(_state_rows(runs), newline="\r\n"),
        "state accounting CSV",
    )
    require(
        Counter(run["spec"]["mode"] for run in runs.values())
        == {"adaptive": 18, "tail_only": 18, "first_order": 9, "adamw": 3},
        "mode counts",
    )
    adamw = states["adamw"]
    for row in states.values():
        for field in ("optimizer_state_bytes", "combined_bytes"):
            row[field.replace("_bytes", "_reduction_pct_vs_adamw")] = (
                100 * (adamw[field] - row[field]) / adamw[field]
            )
    return states


def observed_loss(run, step):
    if run["status"] == "valid":
        return next(
            (row["loss"] for row in run["validation"] if row["step"] == step), None
        )
    return None


def matched_rows(runs, blocks, steps):
    rows = []
    for step in steps:
        for block in blocks:
            arms = block["runs"]
            left = observed_loss(runs[arms[REPRO]], step)
            for comparator in COMPARATORS:
                ids = [arms[key] for key in RANDOM.get(comparator, (comparator,))]
                right = mean(observed_loss(runs[key], step) for key in ids)
                rows.append(
                    {
                        "step": step,
                        "comparator": comparator,
                        "seed": block["seed"],
                        "plan": block["plan"],
                        "repro_run": arms[REPRO],
                        "comparator_runs": "|".join(ids),
                        "repro_loss": left,
                        "comparator_loss": right,
                        "delta": difference(left, right),
                    }
                )
    return rows


def describe(rows, seeds, plans):
    by_cell = {(row["seed"], row["plan"]): row["delta"] for row in rows}
    require(len(by_cell) == len(rows), "one paired delta per seed and plan")
    by_seed = {
        seed: mean(by_cell.get((seed, plan)) for plan in plans) for seed in seeds
    }
    by_plan = {
        plan: mean(by_cell.get((seed, plan)) for seed in seeds) for plan in plans
    }
    overall = mean(by_seed.values())
    valid = [value for value in by_cell.values() if value is not None]
    return {
        "equal_seed_mean": overall,
        "seed_sample_sd": stdev(by_seed.values())
        if overall is not None and len(seeds) > 1
        else None,
        **{f"plan_{plan}_mean": value for plan, value in by_plan.items()},
        **{f"seed_{seed}_mean": value for seed, value in by_seed.items()},
        "negative": sum(value < 0 for value in valid),
        "positive": sum(value > 0 for value in valid),
        "ties": sum(value == 0 for value in valid),
        "missing": len(seeds) * len(plans) - len(valid),
        "best": min(valid, default=None),
        "worst": max(valid, default=None),
    }


def dominates(loss_a, bytes_a, loss_b, bytes_b):
    return (
        loss_a is not None
        and loss_b is not None
        and loss_a <= loss_b
        and bytes_a <= bytes_b
        and (loss_a < loss_b or bytes_a < bytes_b)
    )


def pareto_rows(runs, blocks, states, step, *, average_random):
    def annotate(group):
        for row in group:
            dominators = [
                candidate["method"]
                for candidate in group
                if dominates(
                    candidate["loss_nats_per_token"],
                    candidate["optimizer_state_bytes"],
                    row["loss_nats_per_token"],
                    row["optimizer_state_bytes"],
                )
            ]
            row["dominators"] = "|".join(dominators)
            row["frontier"] = (
                None
                if any(x["loss_nats_per_token"] is None for x in group)
                else not dominators
            )
        return group

    cells = []
    for block in blocks:
        ids = {method: (run,) for method, run in block["runs"].items()}
        if average_random:
            for method, (r1, r2) in RANDOM.items():
                ids[method] = (*ids.pop(r1), *ids.pop(r2))
        for method, keys in sorted(ids.items()):
            mode = runs[keys[0]]["spec"]["mode"]
            cells.append(
                {
                    "scope": "matched_block",
                    "seed": block["seed"],
                    "plan": block["plan"],
                    "method": method,
                    "run_ids": "|".join(keys),
                    "optimizer_state_bytes": states[mode]["optimizer_state_bytes"],
                    "loss_nats_per_token": mean(
                        observed_loss(runs[key], step) for key in keys
                    ),
                }
            )
    aggregate = []
    for method in sorted({row["method"] for row in cells}):
        group = [row for row in cells if row["method"] == method]
        seeds = sorted({row["seed"] for row in group})
        loss = mean(
            mean(row["loss_nats_per_token"] for row in group if row["seed"] == seed)
            for seed in seeds
        )
        aggregate.append(
            {
                **group[0],
                "scope": "equal_seed_aggregate",
                "seed": None,
                "plan": None,
                "run_ids": None,
                "loss_nats_per_token": loss,
            }
        )
    return [
        *[
            row
            for block in blocks
            for row in annotate(
                [
                    row
                    for row in cells
                    if (row["seed"], row["plan"]) == (block["seed"], block["plan"])
                ]
            )
        ],
        *annotate(aggregate),
    ]


def compute_rows(runs, bases, execution):
    rows = []

    def add(scope, method, metric, seconds, units):
        rows.append(
            {
                "scope": scope,
                "method": method,
                "metric": metric,
                "seconds": seconds,
                "count": units,
            }
        )

    learned = [
        r["selection_timings"] for r in bases.values() if "selection_timings" in r
    ]
    random = [
        r["random_basis_generation_seconds"]
        for r in bases.values()
        if "random_basis_generation_seconds" in r
    ]
    fields = (
        "gradient_a_seconds",
        "gradient_b_seconds",
        "joint_selection_seconds",
        "selection_audit_seconds",
    )
    for field in fields:
        add(
            "calibration_total",
            "learned_shared",
            field,
            total(row.get(field) for row in learned),
            len(learned),
        )
    joint = total(total(row.get(field) for field in fields) for row in learned)
    add(
        "calibration_total",
        "learned_shared",
        "all_measured_calibration_seconds",
        joint,
        len(learned),
    )
    add(
        "calibration_total",
        "random",
        "random_basis_generation_seconds",
        total(random),
        len(random),
    )
    add(
        "execution",
        "study",
        "total_wall_seconds",
        execution.get("total_wall_seconds"),
        1,
    )
    add(
        "execution",
        "study",
        "wall_seconds_through_measurement",
        execution.get("wall_seconds_through_measurement"),
        1,
    )
    add(
        "execution",
        "study",
        "process_cpu_seconds",
        execution.get("process_cpu_seconds"),
        1,
    )
    groups = defaultdict(list)
    for run in runs.values():
        spec = run["spec"]
        if run["status"] == "valid":
            groups["mode_total", spec["mode"]].append(run)
            method = (
                spec["variant"].removeprefix(f"{spec['plan']}-")
                if spec["plan"]
                else spec["variant"]
            )
            groups["method_total", method].append(run)
    updates = {}
    for (scope, method), group in sorted(groups.items()):
        count = sum(len(run["training"]) for run in group)
        for field in (
            *TRAIN_TIMES,
            "evaluation_seconds",
            "wall_seconds_excluding_replay",
        ):
            value = total(run["timing"].get(field) for run in group)
            add(scope, method, field, value, len(group))
            if field in TRAIN_TIMES[:3] or field == "update_compute_seconds":
                per_update = value / count if value is not None and count else None
                add(
                    scope.replace("_total", "_per_update"),
                    method,
                    field,
                    per_update,
                    count,
                )
                if scope == "method_total" and field == "update_compute_seconds":
                    updates[method] = per_update
    return (
        rows,
        updates,
        joint / len(learned) if joint is not None else None,
        mean(random),
    )


def break_even(setup, repro_seconds, comparator_seconds, horizon):
    saving = difference(comparator_seconds, repro_seconds)
    net = None if saving is None or setup is None else horizon * saving - setup
    updates = None
    if net is not None and saving >= 0:
        if setup <= 0:
            updates = 0
        elif saving > 0:
            updates = ceil(setup / saving)
    return {
        "incremental_setup_seconds": setup,
        "comparator_minus_repro_seconds_per_update": saving,
        "break_even_updates": updates,
        "net_seconds_saved_at_horizon": net,
    }


def audit(root):
    sources = Sources(root)
    protocol = sources.sealed(ARCHIVE / "protocol.json", PROTOCOL_SHA)
    sources.record(CONFIG, protocol["versioned_config_sha256"])
    review = sources.read(ARCHIVE / "figure_review/verification.json")
    changed = []
    source_revision = protocol["source_revision"]
    require(
        source_revision["git_head"].startswith(protocol["git_head"]),
        "frozen Git revision",
    )
    for name, expected in source_revision["source_files_sha256"].items():
        if name == review["plot_source"]:
            require(expected == review["frozen_source_sha256"], "frozen plot source")
            sources.record(
                ARCHIVE / "figure_review/frozen_plot_source.py.txt", expected
            )
            plot_digest = digest(root / name)
            if plot_digest != expected:
                expected = review["reviewed_source_sha256"]
                changed.append(name)
        sources.record(name, expected)
    require(review["raw_results_sha256"] == RAW_SHA, "raw evidence digest agreement")
    raw = sources.read(ARCHIVE / "run/raw_results.json", RAW_SHA)
    old_summary = sources.read(ARCHIVE / "run/summary.json", review["summary_sha256"])
    assets = {
        name: sources.sealed(ARCHIVE / name, expected)
        for name, expected in sorted(protocol["artifact_sha256"].items())
    }
    tokenizer = assets["tokenizer_provenance.json"]
    sources.record("reprocore/data/tokenizer.py", tokenizer["implementation_sha256"])
    verify_inputs(sources, protocol, assets)
    bases = assets["basis_manifest.json"]
    require(len(bases) == 12, "frozen basis bundle count")
    max_orthogonality_error = verify_bases(sources, bases, protocol)
    states = verify_runs(sources, protocol, assets, raw)

    runs = raw["runs"]
    blocks = sorted(raw["design"]["blocks"], key=lambda b: (b["seed"], b["plan"]))
    require(
        len(blocks) == 6
        and len({r["seed"] for r in blocks}) == 3
        and all(
            len({b["runs"][arm] for b in blocks if b["seed"] == seed}) == 1
            for seed in {r["seed"] for r in blocks}
            for arm in blocks[0]["runs"]
            if arm.startswith(("random_", "first_order")) or arm == "adamw"
        ),
        "matched calibration and shared controls",
    )
    execution = sources.read(ARCHIVE / "execution.json")
    runtime = sources.read(ARCHIVE / "run/runtime.json")
    profile = sources.sealed(ARCHIVE / "profile.json")
    require(
        execution["protocol_sha256"] == profile["protocol_sha256"] == PROTOCOL_SHA
        and all(execution[k] == v for k, v in runtime.items())
        and runtime == old_summary["runtime"]
        and profile["within_limits"]
        and not execution["phase_issues"]
        and not execution["source_changed_since_freeze"],
        "runtime and preflight records",
    )

    steps = sorted(protocol["endpoints"].values())
    seeds = sorted({b["seed"] for b in blocks})
    plans = sorted({b["plan"] for b in blocks})
    pairs = matched_rows(runs, blocks, steps)
    comparisons = [
        {
            "step": step,
            "comparator": method,
            **describe(
                [r for r in pairs if (r["step"], r["comparator"]) == (step, method)],
                seeds,
                plans,
            ),
        }
        for step in steps
        for method in COMPARATORS
    ]
    primary = protocol["endpoints"]["primary"]
    frontier = pareto_rows(runs, blocks, states, primary, average_random=True)
    draw_frontier = pareto_rows(runs, blocks, states, primary, average_random=False)
    endpoints = [
        {
            "run_id": key,
            "seed": run["spec"]["seed"],
            "plan": run["spec"]["plan"],
            "variant": run["spec"]["variant"],
            "mode": run["spec"]["mode"],
            "optimizer_state_bytes": states[run["spec"]["mode"]][
                "optimizer_state_bytes"
            ],
            **{
                f"step_{step}_nats_per_token": observed_loss(run, step)
                for step in protocol["continuation"]["evaluation_steps"]
            },
        }
        for key, run in sorted(runs.items())
    ]
    timing, updates, learned_setup, random_setup = compute_rows(runs, bases, execution)
    estimates = {
        label: break_even(setup, updates[REPRO], update, primary)
        for label, setup, update in (
            (
                "random_average",
                difference(learned_setup, random_setup),
                mean(updates[arm] for arm in RANDOM["random_average-adaptive"]),
            ),
            ("energy_pooled", 0.0, updates["energy_pooled-adaptive"]),
            ("adamw", learned_setup, updates["adamw"]),
        )
    }
    old_compute = sources.read(ARCHIVE / "run/compute.json")
    require(old_compute == old_summary["compute"], "archived compute exports")
    for label, estimate in estimates.items():
        old_estimate = old_compute["break_even_vs"][label]
        require(
            estimate["break_even_updates"] == old_estimate["break_even_updates"]
            and isclose(
                estimate["net_seconds_saved_at_horizon"],
                old_estimate["net_seconds_saved_at_horizon"],
            ),
            f"{label} archived amortization estimate",
        )
    by_comparison = {r["comparator"]: r for r in comparisons if r["step"] == primary}
    pooled, random, tail = (
        by_comparison[arm]
        for arm in (
            "energy_pooled-adaptive",
            "random_average-adaptive",
            "reproducibility-tail_only",
        )
    )
    margin = protocol["margin"]
    gates = [
        pooled["equal_seed_mean"] <= -margin,
        random["equal_seed_mean"] <= -margin,
        all(
            sum(row[f"seed_{s}_mean"] < 0 for s in seeds) >= 2
            for row in (pooled, random)
        ),
        tail["equal_seed_mean"] <= -margin,
        all(
            by_comparison[arm]["equal_seed_mean"] <= margin
            for arm in COMPARATORS
            if arm.startswith("first_order")
        ),
        estimates["random_average"]["net_seconds_saved_at_horizon"] >= 0,
    ]
    require(
        gates == [r["status"] == "passed" for r in old_summary["decisions"]],
        "archived advancement gates",
    )
    missing = {
        "isolated_method_peak_rss_bytes": None,
        "temporary_gradient_storage_bytes": None,
        "activation_storage_bytes": None,
        "optimizer_workspace_bytes": None,
        "standalone_selector_only_svd_or_basis_time_seconds": None,
        "matched_time_to_target_seconds": None,
        "full_gradient_calibration_tensors": None,
        "token_level_validation_logits": None,
        "archived_replay_generated_final_snapshot": None,
    }
    resource = {
        "process_peak_rss_bytes": execution["process_peak_rss_bytes"],
        "process_peak_rss_bytes_through_measurement": execution[
            "process_peak_rss_bytes_through_measurement"
        ],
        "synthetic_preflight_estimated_wall_seconds": profile[
            "estimated_total_seconds_with_safety_allowance"
        ],
        "standalone_repro_setup_seconds_conservative": learned_setup,
        "standalone_random_setup_seconds_per_draw": random_setup,
        "break_even": estimates,
        "unavailable": missing,
    }
    public = {
        "task018_unique_runs.csv": csv_bytes(endpoints),
        "task018_matched_deltas.csv": csv_bytes(pairs),
        "task018_loss_summary.csv": csv_bytes(comparisons),
        "optimizer_memory_comparison.csv": csv_bytes(
            [
                {"mode": mode, **states[mode]}
                for mode in ("adamw", "adaptive", "tail_only", "first_order")
            ]
        ),
        "task018_pareto_step80.csv": csv_bytes(frontier),
        "task018_compute.csv": csv_bytes(timing),
        "task018_compute_context.json": json_bytes(resource),
    }
    index_files = (
        "protocol.json",
        "design.json",
        "basis_manifest.json",
        "model_provenance.json",
        "calibration_A.json",
        "calibration_B.json",
        "dataset_manifest.json",
        "tokenizer_provenance.json",
        "schedule_234.json",
        "execution.json",
        "profile.json",
        "run/raw_results.json",
        "run/training.csv",
        "run/validation.csv",
        "run/state_tensors.csv",
        "run/failure_audit.json",
        "run/replay.json",
        "run/runtime.json",
        "run/compute.json",
        "run/summary.json",
        "figure_review/verification.json",
    )
    provenance = {
        "archive": ARCHIVE.as_posix(),
        "sources": {
            name: sources.inventory[(ARCHIVE / name).as_posix()] for name in index_files
        },
        "versioned_config": {CONFIG: sources.inventory[CONFIG]},
        "protocol_sha256": PROTOCOL_SHA,
        "starting_git_revision_at_freeze": source_revision["git_head"],
        "source_fingerprint_count": len(source_revision["source_files_sha256"]),
        "reviewed_post_freeze_source_changes": changed,
        "unique_runs": len(runs),
        "logical_run_references": sum(len(b["runs"]) for b in blocks),
        "replay_records_exact": sum(bool(r["replay"]) for r in runs.values()),
        "seed_count": len(seeds),
        "plans": plans,
        "endpoints": protocol["endpoints"],
        "advancement_gates_passed": gates,
        "data_files_sha256": {
            name: sha256(content).hexdigest() for name, content in public.items()
        },
        "formulas_and_scope": {
            "task018_unique_runs.csv": "Recorded validation loss is token-weighted cross-entropy per target token.",
            "task018_matched_deltas.csv": "Repro loss minus comparator loss within seed, plan and step. Random average is the mean of R1 and R2 losses within the same seed.",
            "task018_loss_summary.csv": "Mean paired deltas over plans within seed, then mean and sample SD over seeds. Plan means weight seeds equally. Counts and extrema use matched blocks.",
            "optimizer_memory_comparison.csv": "Sum backing tensor storage once by optimizer role. Combine with separate parameter bytes; tied model storage counted once. Percent reduction is 100*(AdamW-metric)/AdamW.",
            "task018_pareto_step80.csv": "Both loss and bytes minimized, with at least one strict improvement. Draws are averaged separately for each random mode within seed. Aggregate loss averages plans within seed then seeds.",
            "task018_compute.csv": "Sum timing fields over unique runs. Per-update rows divide by total original updates. Calibration totals sum distinct jobs; execution fields are recorded process-level measurements.",
            "task018_compute_context.json": "Difference in per-update forward/backward + clipping + optimizer-call time. Net seconds saved at T is T*(comparator-repro) minus incremental setup. A positive setup with nonpositive saving has no finite break-even. RSS is process-wide.",
        },
    }
    public["evidence_provenance.json"] = json_bytes(provenance)
    local = {
        "source_inventory.json": json_bytes(sources.inventory),
        "pareto_step80_random_draws.csv": csv_bytes(draw_frontier),
        "archive_audit.json": json_bytes(
            {
                "unique_runs": len(runs),
                "training_rows": sum(len(r["training"]) for r in runs.values()),
                "validation_rows": sum(len(r["validation"]) for r in runs.values()),
                "verified_endpoint_snapshots": len(runs),
                "verified_interruption_snapshots": provenance["replay_records_exact"],
                "basis_bundles": len(bases),
                "recorded_max_orthogonality_error": max_orthogonality_error,
                "missing_evidence": missing,
                "provenance": provenance,
            }
        ),
    }
    return public, local


def write_exports(root, folder, files):
    directory = root / folder
    # Reject redirected output paths before doing any writes.
    require(directory.resolve() == directory, f"redirected output directory {folder}")
    for name in files:
        path = directory / name
        require(
            path.resolve() == path and not path.is_symlink(),
            f"redirected output file {name}",
        )
    directory.mkdir(parents=True, exist_ok=True)
    for name, content in files.items():
        path = directory / name
        if not path.is_file() or path.read_bytes() != content:
            # Replace the directory entry, so even an existing hard link is safe.
            with NamedTemporaryFile(dir=directory, delete=False) as temporary:
                temporary.write(content)
            Path(temporary.name).replace(path)
            path.chmod(0o644)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--write-public", action="store_true", help="also regenerate docs/evidence"
    )
    mode.add_argument(
        "--check-public",
        action="store_true",
        help="compare docs/evidence without writing",
    )
    args = parser.parse_args(argv)
    try:
        public, local = audit(ROOT)
        if args.check_public:
            for name, data in public.items():
                require(
                    (ROOT / PUBLIC / name).read_bytes() == data, f"public export {name}"
                )
        else:
            write_exports(ROOT, LOCAL, {**public, **local})
            if args.write_public:
                write_exports(ROOT, PUBLIC, public)
    except (OSError, ValueError, KeyError, RuntimeError, ImportError) as exc:
        parser.exit(1, f"Cannot verify Task 018 archive: {exc}\n")
    print(
        "Verified 48 unique Task 018 runs and generated or checked Task 019 evidence."
    )


if __name__ == "__main__":
    main()
