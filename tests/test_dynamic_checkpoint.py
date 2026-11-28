"""Restricted dynamic snapshot validation and crash-boundary recovery."""

import json
import random
from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from dynamic_fixture import (
    CONFIG,
    FixtureTransformer,
    assert_exact,
    checkpoint_payload,
    fresh_runner,
    resume_runner,
)

from reprocore.data.wikitext import sha256_file
from reprocore.optim import dynamic_checkpoint
from reprocore.optim.checkpoint import CPU, restore_snapshot, save_snapshot
from reprocore.optim.dynamic_checkpoint import latest_manifest, restore_checkpoint
from reprocore.optim.fixed_subspace import ColumnIsotropicProjectedAdamW
from reprocore.training.checkpoint import capture_rng, restore_rng


@pytest.fixture(autouse=True)
def cpu_state():
    previous = torch.get_num_threads()
    rng = capture_rng(CPU)
    torch.set_num_threads(2)
    try:
        yield
    finally:
        torch.set_num_threads(previous)
        restore_rng(rng, CPU)


@pytest.fixture
def sealed(tmp_path):
    runner = fresh_runner()
    manifest = runner.advance(20, directory=tmp_path, checkpoint_at=(20,))[20]
    return runner, manifest


def _rewrite(manifest, payload):
    path = manifest.with_suffix(".pt")
    torch.save(payload, path)
    entry = json.loads(manifest.read_bytes())
    entry["sha256"] = sha256_file(path)
    manifest.write_text(json.dumps(entry), encoding="utf-8")


def test_independent_restore_includes_model_modes_buffers_and_validation_rng(tmp_path):
    runner = fresh_runner()
    runner.advance(20)
    runner.model.blocks[0].eval()
    runner.model.calibration_probe.fill_(12)
    manifest = runner.advance(20, directory=tmp_path, checkpoint_at=(20,))[20]
    rng = capture_rng(CPU)
    expected = checkpoint_payload(manifest)
    random.random()
    np.random.random()
    torch.rand(4)
    recovered = restore_checkpoint(manifest, runner.spec, FixtureTransformer)
    assert recovered.completed_updates == 20
    assert (
        recovered.model is not runner.model
        and recovered.optimizer is not runner.optimizer
    )
    assert recovered.model.lm_head.weight is recovered.model.token_embedding.weight
    assert not recovered.model.blocks[0].training and recovered.model.training
    assert recovered.model.training_forwards.item() == 20
    assert recovered.model.calibration_probe.item() == 12
    assert all(p.grad is None for p in recovered.model.parameters())
    assert_exact(recovered.optimizer.state_dict(), expected["optimizer"])
    assert_exact(dict(recovered.model.state_dict()), expected["model"]["state"])
    assert_exact(recovered.validation_generator.get_state(), expected["validation_rng"])
    assert_exact(capture_rng(CPU), rng)
    with pytest.raises(FileExistsError):
        runner.advance(20, directory=tmp_path, checkpoint_at=(20,))


def test_fixed_and_dynamic_checkpoint_envelopes_are_incompatible(sealed, tmp_path):
    runner, manifest = sealed
    model = FixtureTransformer()
    parameters = dict(model.named_parameters())
    fixed = ColumnIsotropicProjectedAdamW(
        model, runner.optimizer.bases, runner.spec.settings, tail_scale=1
    )
    arm = SimpleNamespace(model=model, optimizer=fixed, parameters=parameters)
    snapshot = tmp_path / "fixed.pt"
    fixed_digest = save_snapshot(snapshot, arm, {"fixture": "fixed"}, 0)
    assert (
        restore_snapshot(
            snapshot, arm, {"fixture": "fixed"}, fixed_digest, max_steps=80
        )
        == 0
    )
    dynamic = manifest.with_suffix(".pt")
    with pytest.raises(ValueError, match="pilot checkpoint format"):
        restore_snapshot(dynamic, arm, {}, sha256_file(dynamic), max_steps=80)
    _rewrite(manifest, torch.load(snapshot, weights_only=True))
    with pytest.raises(ValueError, match="dynamic checkpoint schema"):
        restore_checkpoint(manifest, runner.spec, FixtureTransformer)


@pytest.mark.parametrize(
    "failure",
    [
        "truncated",
        "checksum",
        "schema",
        "protocol",
        "model",
        "alias",
        "layout",
        "nan_model",
        "rank",
        "basis",
        "negative_moment",
        "age",
        "reset_history",
        "common_step",
        "adamw_option",
        "missing_rng",
        "torch_rng",
        "numpy_rng",
        "python_rng",
        "validation_rng",
        "refresh_cursor",
        "batch_cursor",
        "metrics",
        "manifest_metrics",
    ],
)
def test_corruption_rejects_without_mutation(sealed, failure):
    runner, manifest = sealed
    bad = checkpoint_payload(manifest)
    spec = runner.spec
    model_factory = FixtureTransformer
    first = next(iter(bad["optimizer"]["selected"]))
    selected = bad["optimizer"]["selected"][first]
    if failure == "truncated":
        path = manifest.with_suffix(".pt")
        path.write_bytes(path.read_bytes()[:416])
        entry = json.loads(manifest.read_bytes())
        entry["sha256"] = sha256_file(path)
        manifest.write_text(json.dumps(entry), encoding="utf-8")
    elif failure == "checksum":
        entry = json.loads(manifest.read_bytes())
        entry["sha256"] = "0" * 64
        manifest.write_text(json.dumps(entry), encoding="utf-8")
    elif failure == "manifest_metrics":
        entry = json.loads(manifest.read_bytes())
        entry["metrics_sha256"] = "0" * 64
        manifest.write_text(json.dumps(entry), encoding="utf-8")
    elif failure == "protocol":
        spec = replace(spec, provenance=spec.provenance | {"protocol_sha256": "0" * 64})
    elif failure == "model":
        model_factory = lambda: FixtureTransformer(replace(CONFIG, n_layers=2))
    else:
        if failure == "schema":
            bad["format"] = "reprocore.dynamic_allocation.v2"
        if failure == "alias":
            bad["model"]["state"]["lm_head.weight"] = bad["model"]["state"][
                "lm_head.weight"
            ].neg()
        if failure == "layout":
            bad["optimizer"]["selected_names"] = tuple(
                reversed(bad["optimizer"]["selected_names"])
            )
        if failure == "nan_model":
            bad["model"]["state"]["final_norm.weight"][0] = float("nan")
        if failure == "rank":
            bad["optimizer"]["ranks"][first] += 1
        if failure == "basis":
            selected["basis"].neg_()
        if failure == "negative_moment":
            selected["exp_avg_sq"][0] = -1
        if failure == "age":
            selected["step"].fill_(1)
        if failure == "reset_history":
            bad["optimizer"]["history"][0]["matrices"][first]["action"] = "preserve"
        if failure == "common_step":
            next(iter(bad["optimizer"]["common"]["state"].values()))["step"].fill_(21)
        if failure == "adamw_option":
            bad["optimizer"]["common"]["param_groups"][0]["foreach"] = True
        if failure == "missing_rng":
            del bad["rng"]["numpy"]
        if failure == "torch_rng":
            bad["rng"]["torch_cpu"] = torch.zeros(8, dtype=torch.uint8)
        if failure == "numpy_rng":
            bad["rng"]["numpy"][1][3] = -1
        if failure == "python_rng":
            bad["rng"]["python"] = (3, (), None)
        if failure == "validation_rng":
            bad["validation_rng"] = None
        if failure == "refresh_cursor":
            bad["optimizer"]["refresh_cursor"] = 0
        if failure == "batch_cursor":
            bad["progress"]["next_batch_index"] = 19
        if failure == "metrics":
            bad["metrics"][19]["train_loss"] += 0.1
        _rewrite(manifest, bad)
    rng = capture_rng(CPU)
    before_model = deepcopy(dict(runner.model.state_dict()))
    before_optimizer = runner.optimizer.state_dict()
    with pytest.raises(ValueError):
        restore_checkpoint(manifest, spec, model_factory)
    assert_exact(capture_rng(CPU), rng)
    assert_exact(dict(runner.model.state_dict()), before_model)
    assert_exact(runner.optimizer.state_dict(), before_optimizer)


@pytest.mark.parametrize(
    "failure", ["candidate", "before_refresh_commit", "serialize", "manifest"]
)
def test_failed_boundary_replays_from_last_manifest(tmp_path, monkeypatch, failure):
    attempt = tmp_path / "attempt"
    initial_rng = capture_rng(CPU)
    runner = fresh_runner()
    manifest = runner.advance(19, directory=attempt, checkpoint_at=(19,))[19]
    with monkeypatch.context() as patch:
        if failure == "before_refresh_commit":
            original = runner.optimizer._prepare_refresh

            def fail(*args):
                original(*args)
                raise RuntimeError("injected before refresh commit")

            patch.setattr(runner.optimizer, "_prepare_refresh", fail)
        elif failure == "manifest":
            original = dynamic_checkpoint._publish_manifest

            def fail(path, entry):
                if path.name.startswith("step-"):
                    raise RuntimeError("injected manifest")
                return original(path, entry)

            patch.setattr(dynamic_checkpoint, "_publish_manifest", fail)
        else:

            def fail(*args):
                raise RuntimeError(f"injected {failure}")

            if failure == "candidate":
                patch.setattr(runner, "_selector", fail)
            else:
                patch.setattr(dynamic_checkpoint.torch, "save", fail)
        with pytest.raises(RuntimeError, match="injected"):
            runner.advance(20, directory=attempt, checkpoint_at=(20,))
    assert runner.completed_updates == 20
    assert runner.optimizer.refresh_cursor == (
        1 if failure in {"serialize", "manifest"} else 0
    )
    assert latest_manifest(attempt) == manifest
    assert not (attempt / "step-00000020.json").exists()
    assert (attempt / "step-00000020.pt").exists() is (failure == "manifest")
    if failure == "serialize":
        assert list(attempt.glob(".step-00000020.pt-*"))
    (audit,) = attempt.glob("failed-*.json")
    record = json.loads(audit.read_bytes())
    assert record["completed_updates"] == 20
    assert record["refresh_cursor"] == runner.optimizer.refresh_cursor
    with pytest.raises(RuntimeError, match="failed"):
        runner.advance(21)

    retried = resume_runner(manifest)
    replay = retried.advance(41, directory=tmp_path / "retry", checkpoint_at=(41,))[41]
    restore_rng(initial_rng, CPU)
    reference = fresh_runner()
    control = reference.advance(
        41, directory=tmp_path / "control", checkpoint_at=(41,)
    )[41]
    assert_exact(checkpoint_payload(replay), checkpoint_payload(control))
    assert [event["step"] for event in retried.optimizer.refresh_history] == [20, 40]
