"""Task 013 protocol, pairing, failure handling and tiny end-to-end execution."""

import csv
import json
import random
import subprocess
import sys
from dataclasses import asdict, replace
from pathlib import Path
from statistics import stdev

import pytest
import torch

from reprocore.analysis import multiseed
from reprocore.analysis.gradients import projection_weights
from reprocore.analysis.reproducibility import _load_model, write_report
from reprocore.data import wikitext
from reprocore.data.wikitext import SPLITS, WikitextSource, sha256_file
from reprocore.optim import optimizer_study as study
from reprocore.optim import optimizer_study_report as reporting
from reprocore.optim.checkpoint import model_hashes
from reprocore.training.config import TrainingConfig
from scripts import run_optimizer_study as cli

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "configs"


def read(path):
    return json.loads(path.read_bytes())


@pytest.fixture(scope="module", autouse=True)
def single_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(previous)


@pytest.fixture
def protocol():
    return read(CONFIGS / "wikitext2_optimizer_study_v1.json")


@pytest.fixture
def tiny_history(tmp_path, monkeypatch, protocol):
    arrow = pytest.importorskip("pyarrow")
    parquet = pytest.importorskip("pyarrow.parquet")
    directory = tmp_path / "corpus"
    directory.mkdir()
    shards = {}
    rng = random.Random(974)
    for split in SPLITS:
        rows = [
            row
            for i in range(12 if split == "train" else 3)
            for row in (
                "",
                f" = {split} article {i} = ",
                "",
                "".join(rng.choices("ABCDEabcde1247 .,", k=68)),
            )
        ]
        shard = directory / f"{split}-00000-of-00001.parquet"
        parquet.write_table(arrow.table({"text": rows}), shard)
        shards[split] = len(rows), sha256_file(shard)
    monkeypatch.setattr(wikitext, "_SHARDS", shards)
    full = wikitext.load_wikitext(
        directory,
        WikitextSource(wikitext.WIKITEXT_VARIANT, wikitext.WIKITEXT_REVISION, 12, 90),
        8,
    )
    reference = tmp_path / "full.json"
    write_report(reference, full.manifest)
    corpus = wikitext.load_wikitext_train_validation(
        directory, full.source, 8, full.manifest
    )
    # Leave only the two official partitions needed by Task 013 in the fixture cache.
    (directory / "test-00000-of-00001.parquet").unlink()

    historical = read(CONFIGS / "wikitext2_multiseed_v1.json")
    config = historical["experiment"]
    config["dataset"] = asdict(full.source)
    config["data"].update(context_length=8, batch_size=2)
    config["model"].update(context_length=8, n_layers=1, d_model=8, n_heads=2)
    config["training"].update(max_steps=4, checkpoint_interval=2, eval_interval=2)
    historical["analysis"].update(
        ranks=[1, 2], candidate_rank=3, checkpoint_steps=[2, 4]
    )
    historical["runtime"]["profile_steps"] = [1, 2]
    historical["primary"].update(step=4, rank=1)
    historical["secondary"]["checkpoint_rank_pairs"] = [[2, 1], [2, 2], [4, 2]]
    historical["training_target_tokens_per_seed"] = 64
    old = tmp_path / "task008"
    write_report(old / "analysis_protocol.json", historical)
    write_report(
        old / "sampling_plan.json", {"synthetic_historical_validation_plan": True}
    )
    write_report(old / "dataset_manifest.json", corpus.manifest)
    pinned = {
        key: sha256_file(old / filename)
        for key, filename in (
            ("protocol_sha256", "analysis_protocol.json"),
            ("sampling_plan_sha256", "sampling_plan.json"),
            ("dataset_manifest_sha256", "dataset_manifest.json"),
        )
    }
    _, experiment, _ = multiseed.load_protocol(old / "analysis_protocol.json")
    for pair, pin in zip(
        historical["training_seeds"], protocol["checkpoints"], strict=True
    ):
        seed_config = multiseed._seed_config(experiment, pair)
        run_dir = old / "experiment" / f"seed-{pair['initialization']}"
        history = multiseed._train_seed(
            seed_config, corpus, run_dir, (2, 4), pinned, lambda _: None
        )
        pin.update(
            checkpoint_sha256=history["checkpoints"][-1]["sha256"],
            training_manifest_sha256=sha256_file(run_dir / "training_manifest.json"),
        )

    protocol["source"] = {
        "step": 4,
        "full_corpus_manifest_sha256": sha256_file(reference),
        **{f"task008_{k}": v for k, v in pinned.items()},
    }
    model, _ = _load_model(experiment, None)
    parameters = dict(model.named_parameters())
    selected = projection_weights(model)
    rank = 1
    ordinary = lambda p: 2 * p.numel() * p.element_size() + 4
    projected = sum(
        8 * rank * p.shape[1] + 4 * p.shape[0] * rank + 8 for p in selected.values()
    )
    projected += sum(ordinary(p) for k, p in parameters.items() if k not in selected)
    protocol["model"] = asdict(model.config)
    protocol["model_parameter_count"] = sum(p.numel() for p in parameters.values())
    protocol["expected_state_bytes"] = {
        **dict.fromkeys(study.PROJECTED, projected),
        study.REFERENCE: sum(ordinary(p) for p in parameters.values()),
    }
    protocol["selection"].update(
        rank=rank,
        candidate_rank=3,
        projection_count=len(selected),
        batch_size=2,
        eligible_matrices={name: list(p.shape) for name, p in selected.items()},
    )
    protocol["continuation"].update(
        context_length=8, batch_size=2, evaluation_steps=[0, 2, 4]
    )
    protocol["continuation"]["training"].update(max_steps=4, eval_interval=2)
    protocol["primary"]["endpoint"] = 4
    protocol["runtime"].update(
        threads=1,
        replay_interruption_step=2,
        torch_version=str(torch.__version__),
        python_major_minor=list(sys.version_info[:2]),
    )
    protocol["dataset"].update(
        **asdict(corpus.source),
        train_validation_fingerprint=corpus.manifest["train_validation_fingerprint"],
        train_windows=len(corpus.datasets["train"]),
        validation_windows=len(corpus.datasets["validation"]),
        validation_target_tokens=len(corpus.datasets["validation"]) * 8,
    )
    protocol_path = tmp_path / "protocol.json"
    write_report(protocol_path, protocol)
    return protocol, protocol_path, (old, directory, reference), corpus


def test_production_crossed_design_and_reference_reuse(protocol):
    blocks = study.crossed_blocks(protocol)
    assert len(blocks) == len({b["block_id"] for b in blocks}) == 12
    assert {
        (
            b["initialization_seed"],
            b["shuffle_seed"],
            b["calibration_seed"],
            b["continuation_seed"],
        )
        for b in blocks
    } == {
        (seed, seed + 1, cal, schedule)
        for seed in (180, 182, 184)
        for cal in (220, 221)
        for schedule in (230, 231)
    }
    assert all(
        len({b["runs"][method] for b in blocks}) == 12 for method in study.PROJECTED
    )
    assert len({b["runs"][study.REFERENCE] for b in blocks}) == 6
    assert protocol["primary"]["endpoint"] == 40
    assert protocol["continuation"]["evaluation_steps"] == [0, 10, 20, 30, 40]
    assert protocol["selection"]["rank"] == 4
    assert protocol["selection"]["candidate_rank"] == 8


def test_calibration_and_schedule_freeze_and_train_only(
    tiny_history, tmp_path, monkeypatch
):
    protocol, _, paths, corpus = tiny_history
    model, _, _ = study.verified_model(protocol, protocol["checkpoints"][0], *paths)

    class TrainingOnly(dict):
        def __getitem__(self, key):
            assert key == "train"
            return super().__getitem__(key)

    train_only = replace(corpus, datasets=TrainingOnly(corpus.datasets))
    plans, schedules = study.freeze_plans(train_only, protocol)
    assert (plans, schedules) == study.freeze_plans(train_only, protocol)
    entries = [
        entry
        for plan in plans.values()
        for entry in plan["pairs"][0]["batch_a"] + plan["pairs"][0]["batch_b"]
    ]
    assert all(plan["status"] == "valid" for plan in plans.values())
    assert all(
        len({e[key] for e in entries}) == 8
        for key in ("document_id", "index", "context_sha256")
    )
    assert all(e["token_end_exclusive"] - e["token_start"] == 9 for e in entries)
    for schedule in schedules.values():
        assert schedule["excluded_window_indices"] == sorted(
            e["index"] for e in entries
        )
        used = {e["index"] for batch in schedule["batches"] for e in batch}
        assert len(used) == 8 and not (used & set(schedule["excluded_window_indices"]))

    original = study.pilot.extract_gradients
    calls = []

    def observe(initial, batch, **kwargs):
        calls.append(batch)
        return original(initial, batch, **kwargs)

    monkeypatch.setattr(study.pilot, "extract_gradients", observe)
    study.pilot.fit_bases(
        model, train_only, plans["A"], protocol["selection"], tmp_path
    )
    assert len(calls) == 2
    for partition in ("validation", "test"):
        with pytest.raises(ValueError, match="official training split"):
            study.pilot.fit_bases(
                model,
                train_only,
                {**plans["A"], "split": partition},
                protocol["selection"],
                tmp_path,
            )
    assert len(calls) == 2


@pytest.mark.parametrize(
    "tamper", ["missing_checkpoint", "checkpoint_hash", "history_hash"]
)
def test_checkpoint_provenance_failure_is_preserved(tiny_history, tmp_path, tamper):
    protocol, config, paths, _ = tiny_history
    old = paths[0] / "experiment/seed-182"
    checkpoint = old / "checkpoints/step-00000004.pt"
    if tamper == "missing_checkpoint":
        checkpoint.unlink()
    elif tamper == "checkpoint_hash":
        checkpoint.write_bytes(b"not the pinned checkpoint")
    else:
        (old / "metrics.jsonl").write_bytes(b"tampered metrics")
    output = tmp_path / "failed"
    with pytest.raises(ValueError, match="checkpoint or corpus prerequisite failed"):
        study.freeze(output, config, paths, {"git_head": protocol["git_head"]}, {})
    record = read(output / "checkpoint_verification.json")
    assert [record[str(seed)]["status"] for seed in (180, 182, 184)] == [
        "valid",
        "invalid",
        "valid",
    ]
    assert record["182"]["failure"]["code"] == (
        "missing_checkpoint"
        if tamper == "missing_checkpoint"
        else "checkpoint_provenance"
    )
    assert (output / "protocol.sha256").read_text().split()[0] == sha256_file(
        output / "protocol.json"
    )


def test_calibration_rank_failure_and_original_gradients_preserved(
    tiny_history, tmp_path, monkeypatch
):
    protocol, _, paths, corpus = tiny_history
    model, _, _ = study.verified_model(protocol, protocol["checkpoints"][0], *paths)
    plans, _ = study.freeze_plans(corpus, protocol)
    calls = []

    def rank_zero(model, batch, **kwargs):
        calls.append(batch)
        return {
            name: torch.zeros_like(p) for name, p in projection_weights(model).items()
        }

    monkeypatch.setattr(study.pilot, "extract_gradients", rank_zero)
    output = tmp_path / "phase/calibrations/seed-180-plan-A"
    bases, result = study._fit(
        output,
        model,
        corpus,
        plans["A"],
        protocol,
        {
            "initial_model_tensor_sha256": model_hashes(model),
        },
    )
    assert bases is None and len(calls) == 2
    assert read(output / "calibration.json") == result
    assert result["failure"]["code"] == "calibration_failure"
    assert {f["status"] for f in result["selector_failures"]} == {
        "insufficient_candidate_rank",
        "insufficient_energy_rank",
    }


def test_nonfinite_loss_preserves_partial_trajectory(
    tiny_history, tmp_path, monkeypatch
):
    protocol, _, paths, corpus = tiny_history
    model, _, _ = study.verified_model(protocol, protocol["checkpoints"][0], *paths)
    _, schedules = study.freeze_plans(corpus, protocol)
    original = study.pilot._batch_loss

    def nonfinite(model, batch, device, phase):
        if phase == "step 2":
            raise FloatingPointError("step 2 produced a nonfinite loss: nan")
        return original(model, batch, device, phase)

    monkeypatch.setattr(study.pilot, "_batch_loss", nonfinite)
    result = study.run_arm(
        tmp_path / "nonfinite",
        model,
        corpus,
        schedules["1"],
        protocol,
        study.REFERENCE,
        None,
        {"initial_model_tensor_sha256": model_hashes(model)},
        profile=False,
        replay=False,
    )
    assert result["status"] == "invalid"
    assert result["failure"]["code"] == "nonfinite_loss"
    assert [r["step"] for r in result["training"]] == [1]
    assert [r["step"] for r in result["validation"]] == [0]
    assert not (tmp_path / "nonfinite/final.pt").exists()


def test_audit_detects_zero_moment_and_duplicate_update(tiny_history):
    protocol, _, paths, _ = tiny_history
    model, _, _ = study.verified_model(protocol, protocol["checkpoints"][0], *paths)
    settings = TrainingConfig(**protocol["continuation"]["training"])
    bases = {
        name: torch.eye(p.shape[0], 1) for name, p in projection_weights(model).items()
    }
    arm = study.pilot.new_arm(model, bases, settings, 1.0)
    study.audit_state(arm, bases, settings, 1.0, 0)
    moments = arm.optimizer.state_dict()["selected"]
    first = next(iter(moments.values()))["exp_avg"]
    first.fill_(1)
    with pytest.raises(study.InvalidRun, match="nonzero initial moments"):
        study.audit_state(arm, bases, settings, 1.0, 0)
    first.zero_()
    for p in arm.parameters.values():
        p.grad = torch.zeros_like(p)
    arm.optimizer.step()
    study.audit_state(arm, bases, settings, 1.0, 1)
    arm.optimizer.step()
    with pytest.raises(study.InvalidRun, match="optimizer step 2 differs"):
        study.audit_state(arm, bases, settings, 1.0, 1)


def test_step_40_is_used_even_when_earlier_step_is_better(protocol):
    block = study.crossed_blocks(protocol)[0]
    runs = {}
    for method, identifier in block["runs"].items():
        final = dict(zip(study.pilot.METHODS, (2.75, 2.5, 2.25), strict=True))[method]
        runs[identifier] = {
            "status": "valid",
            "validation": [
                {"step": s, "loss": v, "target_tokens": 8}
                for s, v in ((0, 3), (10, 1), (20, 1.5), (30, 2), (40, final))
            ],
            "training": [{"step": s, "window_indices": [s]} for s in range(1, 41)],
            "initial_model_tensor_sha256": {"weights": "identical"},
            "identity": {
                "schedule_sha256": "identical",
                "calibration_sha256": "identical",
            },
            **{
                key: {"common_state_bytes": 42}
                for key in (
                    "memory_at_step_zero",
                    "memory_after_first_step",
                    "memory_final",
                )
            },
        }
    result = reporting.block_results([block], runs, 40)[0]
    assert result["delta_repro_minus_pooled"] == 0.25
    assert result["winner"] == "energy_pooled"
    assert result["initial_minus_final"]["reproducibility"] == 0.25
    assert result["projected_minus_reference"]["reproducibility"] == 0.5
    runs[block["runs"]["reproducibility"]]["validation"].pop()
    assert (
        reporting.block_results([block], runs, 40)[0]["delta_repro_minus_pooled"]
        is None
    )


def test_equal_seed_weight_and_failure_sensitivity(protocol):
    blocks = study.crossed_blocks(protocol)
    values = [-2, -1, 1, 2, 3, 7, None, None, -5, None, None, None]
    for block, delta in zip(blocks, values, strict=True):
        block.update(
            status="valid" if delta is not None else "invalid",
            delta_repro_minus_pooled=delta,
            arm_statuses=dict.fromkeys(
                study.PROJECTED, "valid" if delta is not None else "blocked"
            ),
            pair_failures=[]
            if delta is not None
            else [{"code": "calibration_failure"}],
        )
    result = reporting.aggregate(protocol, blocks)
    assert [s["mean_delta"] for s in result["by_seed"]] == [0, 5, -5]
    primary = result["primary"]
    assert primary["equal_seed_mean_delta"] == 0
    assert primary["sample_sd_across_seed_means"] == stdev([0, 5, -5])
    assert primary["status"] == "incomplete"
    assert primary["valid_blocks"] == 7 and primary["invalid_blocks"] == 5
    assert primary["pooled_energy_wins"] == 4 and primary["reproducibility_wins"] == 3
    assert result["incomplete_sensitivity"]["pooled_available_pair_mean"] == 5 / 7
    assert result["incomplete_sensitivity"]["common_cell_equal_seed_mean"] == -4 / 3
    assert result["by_seed"][2]["blocks"][1]["pair_failures"] == [
        {"code": "calibration_failure"}
    ]
    blocks[8].update(status="invalid", delta_repro_minus_pooled=None)
    assert (
        reporting.aggregate(protocol, blocks)["primary"]["equal_seed_mean_delta"]
        is None
    )


def test_all_cli_phases_with_tiny_history(tiny_history, tmp_path, monkeypatch):
    pytest.importorskip("matplotlib")
    protocol, config, (old, corpus_dir, reference), _ = tiny_history
    monkeypatch.setattr(torch, "set_num_interop_threads", lambda _: None)
    monkeypatch.setattr(
        cli, "_source_revision", lambda: {"git_head": protocol["git_head"]}
    )
    monkeypatch.setenv("MPLCONFIGDIR", str(tmp_path / "matplotlib"))
    output = tmp_path / "output"
    args = [
        "--config",
        str(config),
        "--output-dir",
        str(output),
        "--task008-dir",
        str(old),
        "--corpus-dir",
        str(corpus_dir),
        "--full-manifest",
        str(reference),
    ]
    threads = torch.get_num_threads()
    deterministic = torch.are_deterministic_algorithms_enabled()
    precision = torch.get_float32_matmul_precision()
    try:
        with torch.random.fork_rng(devices=[]):
            for phase in ("freeze", "profile", "run"):
                cli.main([phase, *args])
    finally:
        torch.set_num_threads(threads)
        torch.use_deterministic_algorithms(deterministic)
        torch.set_float32_matmul_precision(precision)
    frozen = read(output / "protocol.json")
    assert frozen["git_head"] == protocol["git_head"]
    assert all(
        sha256_file(output / name) == digest
        for name, digest in frozen["frozen_artifact_sha256"].items()
    )
    phase = output / "run"
    summary = read(phase / "summary.json")
    raw = read(phase / "raw_results.json")
    assert summary["unique_run_counts"] == {"valid": 30, "invalid": 0, "blocked": 0}
    assert summary["primary"]["valid_blocks"] == 12
    assert len(raw["calibrations"]) == 6
    assert len(summary["reference_runs"]) == 6
    assert (
        sum(bool(r["replay"] and r["replay"]["verified"]) for r in raw["runs"].values())
        == 3
    )
    for block in raw["blocks"]:
        repro, pooled, ref = (
            raw["runs"][block["runs"][method]] for method in study.pilot.METHODS
        )
        assert all(r["fresh_optimizer_state_verified"] for r in (repro, pooled, ref))
        assert repro["memory_final"] == pooled["memory_final"]
        assert (
            repro["memory_final"]["total_state_bytes"]
            < ref["memory_final"]["total_state_bytes"]
        )
        assert (
            repro["identity"]["calibration_sha256"]
            == pooled["identity"]["calibration_sha256"]
        )
        assert (
            repro["identity"]["basis_sha256"].keys()
            == pooled["identity"]["basis_sha256"].keys()
        )
        assert all(
            r["identity"]["schedule_sha256"]
            == frozen["frozen_artifact_sha256"][f"schedule_{block['schedule']}.json"]
            and r["initial_model_tensor_sha256"] == repro["initial_model_tensor_sha256"]
            for r in (repro, pooled, ref)
        )
        for name in repro["identity"]["basis_sha256"]:
            record = repro["memory_final"]["parameters"][name]["tensors"]
            assert record["basis"]["shape"][1] == protocol["selection"]["rank"]
            assert record["exp_avg_sq"]["shape"][0] == protocol["selection"]["rank"]
    with (phase / "training.csv").open() as stream:
        assert len(list(csv.DictReader(stream))) == 30 * 4
    with (phase / "validation.csv").open() as stream:
        assert len(list(csv.DictReader(stream))) == 30 * 3
    assert "Controlled multi-seed" in (phase / "report.md").read_text()
    plots = list((phase / "plots").glob("*.png"))
    assert len(plots) == 5
    assert all(p.read_bytes().startswith(b"\x89PNG\r\n\x1a\n") for p in plots)
    (output / "schedule_1.json").write_text("{}")
    with pytest.raises(ValueError, match="SHA-256"):
        study.load_frozen(
            output,
            (old, corpus_dir, reference),
            frozen["source_revision"],
            frozen["environment"],
        )


def test_cli_help():
    result = subprocess.run(
        [sys.executable, str(ROOT / "scripts/run_optimizer_study.py"), "--help"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "{freeze,profile,run}" in result.stdout
