"""Task 016 design, integrity, and end-to-end checks on a synthetic corpus."""

import csv
import json
import random
import shutil
import sys
from dataclasses import asdict, replace
from pathlib import Path
from statistics import mean, stdev

import pytest
import torch
from test_optimizer_study import protocol as historical_protocol
from test_optimizer_study import single_thread  # noqa: F401
from test_optimizer_study import tiny_history as historical_fixture

from reprocore.analysis import multiseed
from reprocore.analysis.reproducibility import write_report
from reprocore.data.wikitext import _prepare_partitions, sha256_file
from reprocore.optim import independent_seed_inputs as inputs
from reprocore.optim import independent_seed_study as study
from reprocore.optim import optimizer_study as legacy
from reprocore.optim.independent_seed_report import DELTA, summarize
from reprocore.optim.orientation_study import _read_sealed
from scripts import run_independent_seed_study as cli

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/wikitext2_independent_seed_study_v1.json"
protocol = historical_protocol
tiny_history = historical_fixture


def read(path):
    return json.loads(path.read_bytes())


def distinct_context_corpus(corpus):
    rng = random.Random(719)
    splits = ("train", "validation")
    rows = {
        split: [
            row
            for i in range(12 if split == "train" else 3)
            for row in (
                "",
                f" = {split[0]}{i:03d} = ",
                "",
                "".join(rng.choices("ABCDEabcde1247 .,", k=85)),
            )
        ]
        for split in splits
    }
    return _prepare_partitions(
        rows,
        replace(corpus.source, corpus_fingerprint=None),
        corpus.context_length,
        splits,
        None,
    )


def test_production_seed_assignments_and_unique_run_grid():
    design = read(CONFIG)
    assert [
        tuple(rec[key] for key in ("initialization_seed", "shuffle_seed"))
        for rec in design["checkpoints"]
    ] == [(186, 187), (188, 189), (190, 191)]
    assert design["selection"]["plans"] == {"A": 222, "B": 223}
    assert design["continuation"]["schedules"] == {"1": 232, "2": 233}
    assert design["continuation"]["training"]["max_steps"] == 40
    blocks = legacy.crossed_blocks(design)
    assert len({b["block_id"] for b in blocks}) == len(blocks) == 12
    runs = {m: {b["runs"][m] for b in blocks} for m in study.METHODS}
    assert [len(ids) for ids in runs.values()] == [12, 12, 6]
    assert len(set.union(*runs.values())) == 30


def test_historical_training_recipe_reuses_every_field(tmp_path):
    path = tmp_path / "analysis_protocol.json"
    shutil.copyfile(ROOT / "configs/wikitext2_multiseed_v1.json", path)
    _, config, _ = multiseed.load_protocol(path)
    meta = tmp_path / "experiment/seed-180/metadata.json"
    metadata = {
        "config": asdict(config),
        "optimizer": "AdamW",
        "device": "cpu",
        "runtime": {"torch_default_dtype": "torch.float32"},
    }
    write_report(meta, metadata)
    hashes = {
        "task008_protocol": sha256_file(path),
        "task008_training_metadata": sha256_file(meta),
    }
    actual, _ = inputs.historical_recipe(tmp_path, hashes)
    assert actual == config
    for pair in read(CONFIG)["checkpoints"]:
        new = inputs.seed_config(actual, pair)
        assert (
            replace(
                new,
                data=replace(new.data, seed=config.data.seed),
                training=replace(new.training, seed=config.training.seed),
            )
            == config
        )
    metadata["config"]["training"]["learning_rate"] *= 2
    meta.write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        inputs.historical_recipe(tmp_path, hashes)
    hashes["task008_training_metadata"] = sha256_file(meta)
    with pytest.raises(ValueError, match="differs from recorded training"):
        inputs.historical_recipe(tmp_path, hashes)


def test_protocol_can_only_be_frozen_once_and_detects_edits(tmp_path):
    path = tmp_path / inputs.PROTOCOL
    frozen = {"schema_version": 1, "frozen_at_utc": inputs.now()}
    digest = inputs.seal_json(path, frozen)
    assert _read_sealed(path) == (frozen, digest)
    assert not (tmp_path / inputs.LOCK).exists()
    with pytest.raises(FileExistsError):
        inputs.seal_json(path, {"replaced": True})
    assert sha256_file(path) == digest
    path.write_text("{}")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        _read_sealed(path)


def test_exact_schedule_and_train_only_calibration(tiny_history, tmp_path):
    tiny, _, _, corpus = tiny_history
    design = read(CONFIG)
    protocol = {
        **tiny,
        "selection": {**tiny["selection"], "plans": design["selection"]["plans"]},
        "continuation": {
            **tiny["continuation"],
            "schedules": design["continuation"]["schedules"],
        },
    }
    protocol["continuation"]["training"]["max_steps"] = 40
    original = inputs.make_plans(corpus, protocol)["calibration_A.json"]
    assert original["status"] == "invalid" and original["retry_count"] == 0
    assert "duplicate context" in original["failures"][0]
    corpus = distinct_context_corpus(corpus)

    class TrainingOnly(dict):
        def __getitem__(self, field):
            assert field == "train"
            return super().__getitem__(field)

    protected = replace(corpus, datasets=TrainingOnly(corpus.datasets))
    plans = inputs.make_plans(protected, protocol)
    assert plans == inputs.make_plans(protected, protocol)
    entries = [
        window
        for name in ("calibration_A.json", "calibration_B.json")
        for batch in plans[name]["pairs"][0].values()
        for window in batch
    ]
    assert all(
        len({entry[key] for entry in entries}) == 8
        for key in ("document_id", "index", "example_sha256", "context_sha256")
    )
    assert all(entry["document_id"].startswith("train:") for entry in entries)
    assert all(plans[f"calibration_{plan}.json"]["retry_count"] == 0 for plan in "AB")
    excluded = {entry["index"] for entry in entries}
    pool = [i for i in range(len(corpus.datasets["train"])) if i not in excluded]
    for number, seed in design["continuation"]["schedules"].items():
        schedule = plans[f"schedule_{number}.json"]
        indices = [r["index"] for batch in schedule["batches"] for r in batch]
        assert indices == random.Random(seed).sample(pool, 80)
        assert [len(batch) for batch in schedule["batches"]] == [2] * 40
        assert not set(indices) & excluded
        assert not schedule["calibration_window_overlap"]
        assert schedule["split"] == "train"

    with pytest.raises(ValueError, match="official train and validation"):
        inputs.make_plans(
            replace(corpus, datasets={"test": corpus.datasets["train"]}), protocol
        )
    leaky = {**plans["calibration_A.json"], "split": "validation"}
    config = multiseed.load_protocol(tiny_history[2][0] / "analysis_protocol.json")[1]
    model = multiseed._load_model(config, None)[0]
    with pytest.raises(ValueError, match="official training split"):
        legacy.pilot.fit_bases(model, corpus, leaky, tiny["selection"], tmp_path)


def test_equal_seed_mean_and_failures_preserve_both_signs():
    p = read(CONFIG)
    deltas = (-0.04, -0.03, -0.02, 0.01, 0.04, 0.01, 0.01, 0.02, 0, -0.01, 0, 0.01)
    rows = [
        {
            **b,
            "status": "valid",
            DELTA: value,
            "pair_failures": [],
            "arm_statuses": dict.fromkeys(study.METHODS, "valid"),
        }
        for b, value in zip(legacy.crossed_blocks(p), deltas, strict=True)
    ]
    means = [mean(deltas[i : i + 4]) for i in range(0, 12, 4)]
    result = summarize(p, rows)
    assert [r["mean_delta"] for r in result["by_seed"]] == pytest.approx(means)
    assert result["primary"]["equal_seed_mean_delta"] == pytest.approx(mean(means))
    assert result["primary"]["sample_sd_across_seed_means"] == pytest.approx(
        stdev(means)
    )
    assert result["primary"]["seed_counts"] == {
        "reproducibility_wins": 1,
        "pooled_energy_wins": 1,
        "ties": 1,
    }
    assert result["by_seed"][0]["blocks"][0][DELTA] == -0.04
    rows[0].update(status="invalid", delta_repro_minus_pooled=None)
    result = summarize(p, rows)
    assert result["primary"]["equal_seed_mean_delta"] is None
    assert result["primary"]["unavailable_blocks"] == 1
    assert result["by_seed"][0]["mean_delta"] is None
    assert result["incomplete_sensitivity"][
        "available_case_equal_seed_mean"
    ] == pytest.approx(mean([mean(deltas[1:4]), *means[1:]]))


def test_tiny_cli_warm_replay_continuation_exports_and_tamper(
    tmp_path, tiny_history, monkeypatch
):
    historical, _, (old, corpus_dir, full), corpus = tiny_history
    corpus = distinct_context_corpus(corpus)
    before = {p: sha256_file(p) for p in old.rglob("*") if p.is_file()}
    p = read(CONFIG)
    p.update(
        frozen_at_utc=inputs.now(),
        warm_start_recipe={"checkpoint_steps": [2, 4]},
        dataset=historical["dataset"],
        expected_state_bytes=historical["expected_state_bytes"],
    )
    p["dataset"]["validation_target_tokens"] = (
        len(corpus.datasets["validation"]) * corpus.context_length
    )
    p["selection"].update(
        {k: v for k, v in historical["selection"].items() if k != "plans"}
    )
    p["continuation"].update(
        {k: v for k, v in historical["continuation"].items() if k != "schedules"}
    )
    p["runtime"].update(
        threads=1,
        interop_threads=torch.get_num_interop_threads(),
        python_major_minor=list(sys.version_info[:2]),
        torch_version=str(torch.__version__),
        replay_interruption_step=2,
    )
    p["primary"]["endpoint"] = 4
    output = tmp_path / "study"
    output.mkdir()
    historical_dir = tmp_path / "historical_corpus"
    historical_dir.mkdir()
    full_manifest = historical_dir / "full.json"
    shutil.copyfile(full, full_manifest)
    archived_summary = tmp_path / "task015/run/summary.json"
    historical_context = {
        "by_seed": [{"initialization_seed": 180, "mean_delta": -0.01}],
        "mean": -0.01,
        "sample_sd": 0.02,
    }
    artifact_records = {
        "design.json": {"blocks": legacy.crossed_blocks(p)},
        "dataset_manifest.json": corpus.manifest,
        "historical_task015.json": historical_context,
        "tokenizer_provenance.json": {"tokenizer": "byte"},
        **inputs.make_plans(corpus, p),
    }
    p["artifact_sha256"] = {
        k: inputs.seal_json(output / k, v) for k, v in artifact_records.items()
    }
    digest = inputs.seal_json(output / inputs.PROTOCOL, p)
    experiment = replace(
        multiseed.load_protocol(old / "analysis_protocol.json")[1],
        dataset=corpus.source,
    )
    monkeypatch.setattr(
        inputs,
        "load_frozen",
        lambda *_: (p, digest, artifact_records, experiment, corpus),
    )
    monkeypatch.setenv("MPLCONFIGDIR", str(output / ".matplotlib"))
    args = [
        "--output-dir",
        str(output),
        "--task008",
        str(old),
        "--corpus",
        str(corpus_dir),
        "--full-manifest",
        str(full_manifest),
        "--task015-summary",
        str(archived_summary),
    ]
    deterministic = torch.are_deterministic_algorithms_enabled()
    try:
        assert not (output / inputs.LOCK).exists()
        cli.main(["warm", *args])
        lock, lock_digest = _read_sealed(output / inputs.LOCK)
        assert (
            lock["pre_training_protocol_sha256"]
            == digest
            == sha256_file(output / inputs.PROTOCOL)
        )
        assert lock["locked_at_utc"] > p["frozen_at_utc"]
        assert list(lock["checkpoint_records"]) == ["186", "188", "190"]
        assert (
            len({r["step_80"]["sha256"] for r in lock["checkpoint_records"].values()})
            == 3
        )
        assert all(
            r["warm_replay"]["verified"] for r in lock["checkpoint_records"].values()
        )
        cli.main(["profile", *args])
        cli.main(["run", *args])
    finally:
        torch.use_deterministic_algorithms(deterministic)

    raw = read(output / "run/raw_results.json")
    assert raw["input_lock_sha256"] == lock_digest
    summary = read(output / "run/summary.json")
    assert summary["unique_run_counts"] == {"valid": 30, "invalid": 0, "blocked": 0}
    assert len(summary["references"]) == 6
    assert len(summary["by_seed"]) == 3 and summary["primary"]["valid_blocks"] == 12
    assert len(list((output / "run/plots").glob("*.png"))) == 6
    assert (output / "run/report.md").read_text().startswith("# Task 016")
    with (output / "run/blocks.csv").open() as stream:
        assert len(list(csv.DictReader(stream))) == 12
    for block in raw["blocks"]:
        a, b, reference = [raw["runs"][block["runs"][m]] for m in study.METHODS]
        assert block[DELTA] == a["validation"][-1]["loss"] - b["validation"][-1]["loss"]
        assert all(block["fairness"].values())
        assert (
            a["fresh_optimizer_state_verified"] and b["fresh_optimizer_state_verified"]
        )
        assert a["memory_final"] == b["memory_final"]
        for mem in (a["memory_final"], reference["memory_final"]):
            assert len(mem["parameters"]) == len(a["initial_model_tensor_sha256"]) - 1
        for record in a["memory_final"]["parameters"].values():
            if record["path"] == "selected":
                tensors = record["tensors"]
                assert set(tensors) == {"exp_avg", "exp_avg_sq", "basis", "step"}
                assert len(tensors["exp_avg_sq"]["shape"]) == 1
        assert [r["window_indices"] for r in a["training"]] == [
            r["window_indices"] for r in b["training"]
        ]
    replays = read(output / "run/replay.json")["replays"]
    assert len(replays) == 3
    assert all(r["verified"] and all(r["restore_checks"].values()) for r in replays)
    assert read(output / "run/failure_audit.json")["failures"] == []

    first = raw["blocks"][0]
    pooled = raw["runs"][first["runs"][legacy.PROJECTED[1]]]
    pooled["identity"]["calibration_gradient_sha256"] = {"tampered": True}
    failure = study.matched_results([first], raw["runs"], 4)[0]
    assert failure[DELTA] is None and failure["status"] == "invalid"
    assert failure["pair_failures"][0]["code"] == "pairing_mismatch"

    assert before == {path: sha256_file(path) for path in before}
    with pytest.raises(ValueError, match="outside historical"):
        cli.execute(
            cli.argparse.Namespace(
                phase="freeze",
                output_dir=old / "new",
                corpus=corpus_dir,
                task008=old,
                full_manifest=full_manifest,
                task015_summary=archived_summary,
            ),
            [],
        )
    checkpoint = output / "warm/seed-186/checkpoints/step-00000004.pt"
    with checkpoint.open("ab") as stream:
        stream.write(b"tamper")
    with pytest.raises(ValueError, match="checkpoint SHA-256 mismatch"):
        inputs.load_locked_models(output, p, digest, experiment)
    with (output / inputs.LOCK).open("ab") as stream:
        stream.write(b" ")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        inputs.load_locked_models(output, p, digest, experiment)
