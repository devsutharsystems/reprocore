"""Tiny article-local fixtures for the fixed-subspace pilot and its snapshots."""

import csv
import json
import random
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest
import torch
from torch.utils.data import DataLoader

from reprocore.analysis.gradients import projection_weights
from reprocore.data.wikitext import (
    SPLITS,
    WIKITEXT_REVISION,
    WIKITEXT_VARIANT,
    WikitextSource,
    prepare_corpus,
)
from reprocore.models.transformer import Transformer, TransformerConfig
from reprocore.optim import pilot
from reprocore.optim.checkpoint import (
    model_hashes,
    restore_snapshot,
    same_state,
    save_snapshot,
)
from reprocore.training.config import TrainingConfig
from scripts import run_fixed_subspace_pilot as cli

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/wikitext2_fixed_subspace_v1.json"


@pytest.fixture(scope="module", autouse=True)
def one_cpu_thread():
    original = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(original)


@pytest.fixture
def inputs():
    rng = random.Random(974)
    rows = {
        split: [
            row
            for i in range(12)
            for row in (
                "",
                f" = {split} article {i} = ",
                "",
                "".join(rng.choices("ABCDEabcde1247 .,", k=60)),
            )
        ]
        for split in SPLITS
    }
    source = WikitextSource(WIKITEXT_VARIANT, WIKITEXT_REVISION, 12, 90)
    corpus = prepare_corpus(rows, source, 6)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(974)
        initial = Transformer(
            TransformerConfig(
                vocab_size=257,
                context_length=6,
                n_layers=1,
                d_model=8,
                n_heads=2,
                mlp_ratio=2,
                tie_weights=True,
            )
        )
    protocol = pilot.load_config(CONFIG)
    protocol["selection"].update(
        rank=1, candidate_rank=3, projection_count=6, batch_size=3
    )
    protocol["continuation"].update(context_length=6, batch_size=3)
    protocol["continuation"]["training"].update(max_steps=4, eval_interval=2)
    protocol["runtime"].update(threads=1)
    return initial, corpus, protocol


def test_versioned_configuration_matches_frozen_budget():
    config = pilot.load_config(CONFIG)
    assert config["source"]["step"] == 80
    assert config["source"]["initialization_seed"] == 180
    assert config["selection"]["rank"] == 4
    assert config["selection"]["candidate_rank"] == 8
    assert config["selection"]["projection_count"] == 12
    assert config["continuation"]["training"]["max_steps"] == 40
    assert config["continuation"]["batch_size"] == 8
    assert config["continuation"]["context_length"] == 64


def test_calibration_and_schedule_are_deterministic_and_train_only(inputs, tmp_path):
    initial, corpus, protocol = inputs

    class TrainOnly(dict):
        def __getitem__(self, key):
            assert key == "train", f"unexpected calibration access to {key}"
            return super().__getitem__(key)

    only_train = replace(corpus, datasets=TrainOnly(corpus.datasets))
    calibration, schedule, batches = pilot.freeze_plans(only_train, protocol)
    assert pilot.freeze_plans(only_train, protocol) == (calibration, schedule, batches)
    pair = calibration["pairs"][0]
    assert not pair["shared_documents"] and not pair["shared_example_hashes"]
    assert pair["shared_token_positions"] == 0
    entries = pair["batch_a"] + pair["batch_b"]
    assert len({entry["document_id"] for entry in entries}) == 6
    assert len({entry["example_sha256"] for entry in entries}) == 6
    assert all(
        entry["token_end_exclusive"] - entry["token_start"] == 7 for entry in entries
    )
    assert not (
        {entry["index"] for entry in entries} & {i for batch in batches for i in batch}
    )
    assert len({i for batch in batches for i in batch}) == 12

    before = model_hashes(initial)
    for directory in (tmp_path / "first", tmp_path / "repeat"):
        fitted, _, provenance = pilot.fit_bases(
            initial, only_train, calibration, protocol["selection"], directory
        )
        if directory.name == "first":
            first = fitted
        else:
            assert same_state(first, fitted)
        assert not provenance["failures"]
    assert model_hashes(initial) == before
    assert all(p.grad is None for p in initial.parameters())
    with pytest.raises(ValueError, match="official training split"):
        pilot.fit_bases(
            initial,
            only_train,
            {**calibration, "split": "validation"},
            protocol["selection"],
            tmp_path,
        )


def test_unresolved_selection_records_reason_and_stops(inputs, tmp_path, monkeypatch):
    initial, corpus, protocol = inputs
    calibration, _, _ = pilot.freeze_plans(corpus, protocol)
    a_b_calls = []

    def zero_gradients(model, batch, **kwargs):
        a_b_calls.append(batch)
        return {
            name: torch.zeros_like(weight)
            for name, weight in projection_weights(model).items()
        }

    monkeypatch.setattr(pilot, "extract_gradients", zero_gradients)
    with pytest.raises(ValueError, match="calibration failures"):
        pilot.fit_bases(initial, corpus, calibration, protocol["selection"], tmp_path)
    record = json.loads((tmp_path / "basis_provenance.json").read_bytes())
    assert len(a_b_calls) == 2
    assert {row["parameter"] for row in record["failures"]} == set(
        projection_weights(initial)
    )
    assert {row["status"] for row in record["failures"]} == {
        "insufficient_candidate_rank",
        "insufficient_energy_rank",
    }
    assert not list(tmp_path.glob("*.pt"))


def test_candidate_cutoff_tie_is_preserved(inputs, tmp_path, monkeypatch):
    initial, corpus, protocol = inputs
    calibration, _, _ = pilot.freeze_plans(corpus, protocol)

    def tied_gradients(model, batch, **kwargs):
        result = {}
        for name, weight in projection_weights(model).items():
            gradient = torch.zeros_like(weight)
            gradient.diagonal()[:4] = torch.tensor([5.0, 3.0, 2.0, 2.0])
            result[name] = gradient
        return result

    monkeypatch.setattr(pilot, "extract_gradients", tied_gradients)
    with pytest.raises(ValueError, match="calibration failures"):
        pilot.fit_bases(initial, corpus, calibration, protocol["selection"], tmp_path)
    record = json.loads((tmp_path / "basis_provenance.json").read_bytes())
    assert len(record["failures"]) == 6
    assert {item["status"] for item in record["failures"]} == {"candidate_cutoff_tie"}
    assert all(
        item["candidate_diagnostics"]["a"]["near_tied_cutoff"]
        for item in record["measurements"].values()
    )


@pytest.mark.parametrize("method", pilot.METHODS)
def test_exact_snapshot_resume_with_tied_parameters(inputs, tmp_path, method):
    initial, corpus, protocol = inputs
    calibration, _, batches = pilot.freeze_plans(corpus, protocol)
    bases, _, _ = pilot.fit_bases(
        initial, corpus, calibration, protocol["selection"], tmp_path
    )
    settings = TrainingConfig(**protocol["continuation"]["training"])
    validation = DataLoader(
        corpus.datasets["validation"],
        batch_size=3,
        shuffle=False,
        generator=torch.Generator().manual_seed(5),
    )
    original = pilot.new_arm(initial, bases.get(method), settings, 1.0)
    restarted = pilot.new_arm(initial, bases.get(method), settings, 1.0)
    assert (
        model_hashes(initial)
        == model_hashes(original.model)
        == model_hashes(restarted.model)
    )
    assert original.model.lm_head.weight is original.model.token_embedding.weight
    assert "lm_head.weight" not in original.parameters
    steps = {"settings": settings, "completed": 0, "stop": 2, "final_step": 4}
    identity = {"method": method, "protocol": protocol, "batches": batches}
    pilot.advance_arm(original, corpus, batches, validation, **steps)
    checkpoint = tmp_path / "interruption.pt"
    digest = save_snapshot(checkpoint, original, identity, 2)
    with pytest.raises(FileExistsError):
        save_snapshot(checkpoint, original, identity, 2)
    with pytest.raises(ValueError, match="SHA-256"):
        restore_snapshot(checkpoint, restarted, identity, "0" * 64, max_steps=4)
    with pytest.raises(ValueError, match="run identity"):
        restore_snapshot(
            checkpoint,
            restarted,
            {**identity, "method": "different"},
            digest,
            max_steps=4,
        )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(3)
        assert (
            restore_snapshot(checkpoint, restarted, identity, digest, max_steps=4) == 2
        )
    steps.update(completed=2, stop=4)
    first = pilot.advance_arm(original, corpus, batches, validation, **steps)
    second = pilot.advance_arm(restarted, corpus, batches, validation, **steps)
    assert [pilot._without_timings(rows) for rows in first] == [
        pilot._without_timings(rows) for rows in second
    ]
    assert same_state(original.model.state_dict(), restarted.model.state_dict())
    assert same_state(original.optimizer.state_dict(), restarted.optimizer.state_dict())
    assert restarted.model.lm_head.weight is restarted.model.token_embedding.weight


def test_cli_help():
    result = subprocess.run(
        [sys.executable, str(ROOT / "scripts/run_fixed_subspace_pilot.py"), "--help"],
        text=True,
        capture_output=True,
        check=True,
        cwd=ROOT,
    )
    assert "{profile,run}" in result.stdout
    assert "--output-dir" in result.stdout


def test_cli_serializes_actual_measurements_from_synthetic_inputs(
    inputs, tmp_path, monkeypatch
):
    initial, corpus, protocol = inputs
    matplotlib_dir = tmp_path / "matplotlib"
    monkeypatch.setenv("MPLCONFIGDIR", str(matplotlib_dir))
    pytest.importorskip("matplotlib")
    config = tmp_path / "tiny.json"
    config.write_text(json.dumps(protocol), encoding="utf-8")
    monkeypatch.setattr(
        cli,
        "load_inputs",
        lambda *args: (initial, corpus, {"source": "synthetic fixture"}),
    )
    monkeypatch.setattr(cli, "_source_revision", lambda: {"git_head": "fixture"})
    monkeypatch.setattr(cli, "version", lambda _: "test")
    monkeypatch.setattr(torch, "set_num_interop_threads", lambda _: None)
    was_deterministic = torch.are_deterministic_algorithms_enabled()
    matmul_precision = torch.get_float32_matmul_precision()
    argv = ["--config", str(config), "--output-dir", str(tmp_path)]
    try:
        with torch.random.fork_rng(devices=[]):
            cli.main(["profile", *argv])
            cli.main(["run", *argv])
    finally:
        torch.use_deterministic_algorithms(was_deterministic)
        torch.set_float32_matmul_precision(matmul_precision)
    profile = json.loads((tmp_path / "profile/summary.json").read_bytes())
    assert all(arm["exact_resume_verified"] for arm in profile["arms"].values())
    output = tmp_path / "run"
    raw = json.loads((output / "raw_results.json").read_bytes())
    summary = json.loads((output / "summary.json").read_bytes())
    arms = raw["arms"]
    first, pooled, ref = (arms[method] for method in pilot.METHODS)
    assert first["memory_final"] == pooled["memory_final"]
    assert (
        first["memory_final"]["total_state_bytes"]
        < ref["memory_final"]["total_state_bytes"]
    )
    assert (
        first["memory_final"]["common_state_bytes"]
        == ref["memory_final"]["common_state_bytes"]
    )
    indices = [[r["window_indices"] for r in arm["training"]] for arm in arms.values()]
    assert indices[0] == indices[1] == indices[2]
    assert all(
        arm["initial_model_tensor_sha256"] == first["initial_model_tensor_sha256"]
        for arm in arms.values()
    )
    assert all(
        [r["step"] for r in arm["validation"]] == [0, 2, 4] for arm in arms.values()
    )
    assert summary["reproducibility_minus_pooled_final_validation_loss"] == (
        first["validation"][-1]["loss"] - pooled["validation"][-1]["loss"]
    )
    with (output / "training.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 12
    assert json.loads(rows[0]["window_indices"]) == indices[0][0]
    for plot in (output / "plots").glob("*.png"):
        assert plot.read_bytes().startswith(b"\x89PNG")
    assert len(list((output / "plots").glob("*.png"))) == 2
