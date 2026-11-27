"""Small CPU fixtures for Task 025 measurement, recovery and paired analysis."""

import json
import random
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import pytest
import torch

from reprocore.analysis.gradients import projection_weights
from reprocore.optim.dynamic_allocation import (
    MatrixSpec,
    account_state,
    partition_trainable_parameters,
)
from reprocore.optim.dynamic_checkpoint import RunSpec, _model_payload, record_sha256
from reprocore.optim.dynamic_runner import FrozenBatches, fit_initial_bases
from reprocore.optim.dynamic_study import (
    ResourceBudget,
    ResourceStop,
    StudyRunner,
    checkpoint_exact,
    exact_equal,
    model_digest,
    reconcile_timing,
    replay_dynamic,
    restore_warm,
    run_arm,
    run_warm_start,
    selector_for,
    shared_initial,
    validation_evaluator,
    warm_arm,
    warm_identity,
)
from reprocore.optim.dynamic_study_inputs import (
    StudyInputs,
    configure_runtime,
    load_config,
    model_factory,
    run_matrix,
)
from reprocore.optim.dynamic_study_report import (
    audit_results,
    paired_metrics,
    report_results,
)
from reprocore.training.checkpoint import capture_rng
from reprocore.training.config import TrainingConfig


@pytest.fixture
def small():
    torch.set_num_threads(2)
    return fixture()


def fixture():
    config = load_config()
    config["model"].update(
        vocab_size=31, context_length=6, n_layers=1, d_model=8, n_heads=2, dropout=0.1
    )
    config.update(
        initialization_seeds=[410],
        initial_rank=2,
        rank_bounds=[1, 3],
        candidate_rank=4,
        calibration_steps=[0, 2, 3],
        expected_runs=9,
        evaluation_steps=[0, 2, 4],
        validation_tokens=36,
    )
    config["training"]["max_steps"] = 4
    model = warm_arm(config, 410).model
    selected, common = partition_trainable_parameters(model, projection_weights(model))
    matrices = [
        MatrixSpec(n, *p.shape, *config["rank_bounds"]) for n, p in selected.items()
    ]
    ranks = dict.fromkeys(selected, config["initial_rank"])
    common_elements = {n: p.numel() for n, p in common.items()}
    ledger = account_state(matrices, ranks, common_elements=common_elements)
    config["projected_budget_bytes"] = ledger.reserved_bytes
    for arm in config["arms"]:
        arm["state_bytes"] = {
            "tail_only": ledger.common_reserved_bytes
            + sum(4 * matrix.rows * 2 for matrix in matrices),
            "first_order": ledger.common_reserved_bytes,
            "adamw": sum(8 * p.numel() + 4 for p in model.parameters()),
        }.get(arm["mode"], ledger.reserved_bytes)
    layout = {
        "matrices": [asdict(m) for m in matrices],
        "initial_ranks": ranks,
        "common_elements": common_elements,
    }
    generator = torch.Generator(device="cpu").manual_seed(817)

    def batch():
        x = torch.randint(31, (3, 7), generator=generator)
        return x[:, :-1], x[:, 1:]

    frozen = FrozenBatches(
        [batch() for _ in range(4)],
        {
            step: tuple(batch() for _ in range(3))
            for step in config["calibration_steps"]
        },
        [batch(), batch()],
    )
    inputs = StudyInputs(
        frozen, tuple(batch() for _ in range(4)), frozen.hashes["validation"], 36
    )
    bundle = {
        "config": config,
        "layout": layout,
        "batch_sha256": inputs.hashes,
        "source": {"sha256": record_sha256("fixture-code")},
        "protocol_sha256": record_sha256("fixture-protocol"),
    }
    bundle["run_matrix"] = run_matrix(config, layout, inputs.hashes)
    return bundle, inputs


def budget(path, config):
    return ResourceBudget(path, config["limits"], perf_counter() + 60)


def test_timing_and_resource_limits(tmp_path):
    result = reconcile_timing([{"wall": 0.6, "optimizer": 0.5}], 0.8)
    assert result["phase_seconds"]["optimizer"] == 0.5
    assert result["phase_unattributed_seconds"] == pytest.approx(0.1)
    assert result["outside_timed_rows_seconds"] == pytest.approx(0.2)
    with pytest.raises(ValueError, match="disjoint"):
        reconcile_timing([{"wall": 0.2, "optimizer": 0.5}], 0.8)
    cfg = load_config()
    with pytest.raises(ResourceStop, match="wall clock"):
        ResourceBudget(tmp_path, cfg["limits"], 0).check()
    with pytest.raises(ResourceStop, match="peak RSS"):
        budget(tmp_path, {**cfg, "limits": {**cfg["limits"], "rss_bytes": 1}}).check()
    with pytest.raises(ResourceStop, match="artifact"):
        budget(
            tmp_path, {**cfg, "limits": {**cfg["limits"], "artifact_bytes": 1}}
        ).check(publication_bytes=2)


def test_full_small_arm_grid_and_retained_failure(tmp_path, small):
    bundle, inputs = small
    config = bundle["config"]
    digest = record_sha256(bundle)
    model = warm_arm(config, 410).model
    payload_digest = model_digest(_model_payload(model))
    bases, _ = shared_initial(bundle, inputs.continuation, model)
    original = {name: value.clone() for name, value in bases.items()}
    rng = capture_rng(torch.device("cpu"))
    for plan in bundle["run_matrix"]:

        def source(use_bases=plan["arm"]["shared_basis"]):
            return (
                warm_arm(config, 410).model,
                bases if use_bases else {},
                payload_digest,
                0.25,
            )

        outcome = run_arm(
            bundle,
            digest,
            plan,
            inputs,
            tmp_path / plan["arm"]["id"],
            budget(tmp_path, config),
            source,
        )
        assert outcome["status"] == "COMPLETE", outcome.get("reason")
        assert outcome["memory"][-1]["live_bytes"] == plan["arm"]["state_bytes"]
        assert [q["step"] for q in outcome["quality"]] == config["evaluation_steps"]
        assert all(
            q["targets_sha256"] == inputs.validation_targets_sha256
            for q in outcome["quality"]
        )
        assert len(outcome["updates"]) == 4
    assert exact_equal(original, bases)
    assert (
        exact_equal(rng, capture_rng(torch.device("cpu"))) is False
    )  # dropout advances the arm RNG

    plan = bundle["run_matrix"][0]
    failed_root = tmp_path / "failed"
    (failed_root / "runs").mkdir(parents=True)
    folder = failed_root / "runs" / plan["id"]

    def failed_source():
        raise ValueError("fixture startup fault")

    failed = run_arm(
        bundle, digest, plan, inputs, folder, budget(failed_root, config), failed_source
    )
    assert failed["status"] == "FAILED" and failed["phase"] == "startup"
    with pytest.raises(FileExistsError):
        run_arm(
            bundle,
            digest,
            plan,
            inputs,
            folder,
            budget(failed_root, config),
            failed_source,
        )
    audit = audit_results(bundle, digest, failed_root)
    assert audit["status_counts"]["FAILED"] == 1
    assert audit["status_counts"]["PLANNED"] == 8
    assert report_results(bundle, audit)["descriptive_advancement_gate"] is False


def test_restart_warm_records_with_strict_identity_and_fresh_moments(tmp_path, small):
    bundle, inputs = small
    config = bundle["config"]
    digest = record_sha256(bundle)
    main, replay = tmp_path / "original", tmp_path / "replay"
    result = run_warm_start(bundle, digest, inputs, 410, main, budget(tmp_path, config))
    duplicate = run_warm_start(
        bundle, digest, inputs, 410, replay, budget(tmp_path, config), replay_from=main
    )
    assert duplicate["exact_replay"]
    identity = warm_identity(bundle, digest, 410)
    arm, step = restore_warm(
        main,
        result["endpoint"],
        identity,
        config,
        inputs.warm_start,
        restore_optimizer=False,
    )
    assert step == 4 and not arm.optimizer.state
    assert model_digest(_model_payload(arm.model)) == result["endpoint"]["model_sha256"]
    assert (
        model_digest(_model_payload(warm_arm(config, 411).model))
        != result["initial_model_sha256"]
    )
    assert arm.model.lm_head.weight is arm.model.token_embedding.weight
    with pytest.raises(ValueError, match="provenance"):
        restore_warm(
            main,
            result["endpoint"],
            {**identity, "seed": 420},
            config,
            inputs.warm_start,
            restore_optimizer=False,
        )


def test_paired_random_average_and_incomplete_block():
    seeds = [260, 262, 264, 266]
    references = ("dynamic_random_r1", "dynamic_random_r2")
    index = {}
    for i, seed in enumerate(seeds):
        for name, loss in zip(
            ("dynamic_repro", *references), (5.0 + i, 5.0 + 2 * i, 7.0), strict=True
        ):
            index[seed, name] = {
                "status": "COMPLETE",
                "outcome": {"quality": [{"step": 80, "loss_nats_per_token": loss}]},
            }
    result = paired_metrics(index, seeds, references, 80)
    assert [row["delta"] for row in result["pairs"]] == [-1.0] * 4
    assert result["mean"] == -1.0 and result["sample_sd"] == 0
    index[266, references[1]] = {"status": "RESOURCE_STOPPED", "reason": "RSS"}
    result = paired_metrics(index, seeds, references, 80)
    assert result["mean"] is None and result["missing"][0]["seed"] == 266


def _replay_fixture(output, *, resume):
    config = load_config()
    configure_runtime(config)
    bundle, inputs = fixture()
    config = bundle["config"]
    evidence = []
    for plan in bundle["run_matrix"][1:6]:
        arm = plan["arm"]
        random.seed(41)
        torch.random.default_generator.manual_seed(41)
        spec = RunSpec(
            TrainingConfig(**config["training"]),
            tuple(MatrixSpec(**m) for m in bundle["layout"]["matrices"]),
            arm["state_bytes"],
            1.0,
            {
                "run_id": plan["id"],
                "code_sha256": bundle["source"]["sha256"],
                "protocol_sha256": bundle["protocol_sha256"],
                "input_sha256": inputs.continuation.hashes,
                "streams": {"fixture": 41},
            },
            refresh_steps=(2, 3),
            evaluation_steps=(0, 2, 4),
        )
        source = output / arm["id"]
        selector = selector_for(config, plan)

        def check():
            return None

        def factory():
            return model_factory(config)

        evaluator = validation_evaluator(inputs, check)
        if not resume:
            model = warm_arm(config, 410).model
            base = fit_initial_bases(
                model,
                spec,
                inputs.continuation,
                bundle["layout"]["initial_ranks"],
                candidate_rank=4,
            )
            initial_rng = capture_rng(torch.device("cpu"))
            runner = StudyRunner.start(
                spec,
                inputs.continuation,
                model,
                base.bases,
                selector=selector,
                evaluation=evaluator,
            ).observe(check)
            assert exact_equal(initial_rng, capture_rng(torch.device("cpu")))
            runner.advance(directory=source, checkpoint_at=(2, 4))
            for event in runner.optimizer.refresh_history:
                for row in event["matrices"].values():
                    assert (row["action"] == "reset") == (
                        row["old_sha256"] != row["new_sha256"]
                    )
        else:
            path = replay_dynamic(
                source / "step-00000002.json",
                spec,
                inputs.continuation,
                factory,
                selector,
                evaluator,
                output / "replay" / arm["id"],
                check,
            )
            assert checkpoint_exact(path, source / "step-00000004.json", spec, factory)
            evidence.append(arm["id"])
    return evidence


def test_independent_synthetic_replay_all_five_refreshing_policies(tmp_path):
    command = [sys.executable, str(Path(__file__).resolve()), str(tmp_path)]
    subprocess.run(command, check=True, capture_output=True, text=True)
    checked = subprocess.run(
        [*command, "--replay"], check=True, capture_output=True, text=True
    )
    assert json.loads(checked.stdout) == [
        "rank4_refit",
        "dynamic_repro",
        "dynamic_pooled",
        "dynamic_random_r1",
        "dynamic_random_r2",
    ]


if __name__ == "__main__":
    print(json.dumps(_replay_fixture(Path(sys.argv[1]), resume="--replay" in sys.argv)))
