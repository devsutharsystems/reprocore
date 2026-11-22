import csv
import json
from dataclasses import asdict, replace
from pathlib import Path

import pytest
import torch
import yaml

from reprocore.analysis import predictive_pilot
from reprocore.analysis.document_sampling import make_triplet_plan
from reprocore.analysis.predictive import (
    aligned_midpoints,
    evaluate_bases,
    predictive_score,
    select_bases,
)
from reprocore.analysis.predictive_report import aggregate
from reprocore.data.wikitext import (
    SPLITS,
    WIKITEXT_REVISION,
    WIKITEXT_VARIANT,
    WikitextSource,
    prepare_corpus,
    sha256_file,
)
from reprocore.models.transformer import Transformer
from reprocore.training.checkpoint import Checkpoint, capture_rng, save_checkpoint
from reprocore.training.config import ExperimentConfig
from scripts import run_predictive_pilot

MATRIX = "blocks.0.attn.q_proj.weight"


def test_predictive_score_uses_column_space_and_squared_frobenius_energy():
    gradient = torch.tensor([[2.0, 3.0], [3.0, 0.0], [0.0, 1.0]])
    u = torch.eye(3)[:, :2]
    assert predictive_score(u, gradient) == pytest.approx(22 / 23)
    assert predictive_score(u, gradient * 1e36) == pytest.approx(22 / 23)
    assert predictive_score(u, gradient * 1e-36) == pytest.approx(22 / 23)
    assert predictive_score(torch.eye(3), gradient) == pytest.approx(1)
    assert predictive_score(torch.eye(3)[:, 2:], gradient) == pytest.approx(1 / 23)
    with pytest.raises(ValueError, match="orthonormal"):
        predictive_score(u * 2, gradient)


def test_identical_candidates_preserve_full_common_span_and_decline_split_tie():
    a = torch.eye(6)[:, :2]
    b = a.flip(1)
    selected = aligned_midpoints(a, b, 2)
    assert selected.status == "ok"
    assert torch.allclose(selected.basis @ selected.basis.T, a @ a.T, atol=1e-6)
    assert predictive_score(selected.basis, a) == pytest.approx(1)
    assert aligned_midpoints(a, b, 1).status == "principal_cutoff_tie"


def test_orthogonal_candidates_have_no_resolved_aligned_directions():
    axis = torch.eye(4)
    a, b = axis[:, :2], axis[:, 2:]
    selection = aligned_midpoints(a, b, 2)
    assert selection.status == "unresolved_principal_alignment"
    assert selection.basis is None
    assert selection.numerical_rank == 0
    assert predictive_score(a, b) == 0


def _canonical_bases(cosines):
    axis = torch.eye(2 * len(cosines))
    a, perpendicular = axis.chunk(2, dim=1)
    sigma = torch.tensor(cosines)
    return a, a * sigma + perpendicular * (1 - sigma.square()).sqrt()


def test_rank_k_principal_midpoints_rotate_and_flip_invariantly():
    a, b = _canonical_bases([0.9, 0.8, 0.3])
    rng = torch.Generator().manual_seed(101)
    rotation = torch.linalg.qr(torch.randn(3, 3, generator=rng)).Q
    k = 2
    reference = aligned_midpoints(a, b, k).basis
    expected = torch.nn.functional.normalize((a + b)[:, :k], dim=0)
    assert reference.shape == (6, k)
    assert torch.allclose(reference.T @ reference, torch.eye(k), atol=1e-6)
    for first, second in ((a, b), (a @ rotation, -b @ rotation.T), (b, a)):
        result = aligned_midpoints(first, second, k).basis
        assert torch.allclose(result @ result.T, expected @ expected.T, atol=1e-6)
    assert predictive_score(reference, b) == pytest.approx((1.9 + 1.8) / 6)


def test_near_tied_principal_block_can_be_selected_whole():
    a, b = _canonical_bases([0.9, 0.9 - 2e-7, 0.2])
    assert aligned_midpoints(a, b, 1).status == "principal_cutoff_tie"
    result = aligned_midpoints(a, b, 2)
    rotated = aligned_midpoints(a.roll(1, dims=1), -b.flip(1), 2)
    assert result.status == rotated.status == "ok"
    assert torch.allclose(
        result.basis @ result.basis.T, rotated.basis @ rotated.basis.T, atol=1e-6
    )


def test_equal_rank_baselines_use_the_actual_average_and_a_only():
    a = torch.diag(torch.tensor([12.0, 3.0, 1.0, 0.0]))
    b = torch.diag(torch.tensor([-11.0, 10.0, 1.0, 0.0]))
    methods, _ = select_bases(a, b, (1,), 2, include_a_only=True)
    results, _ = evaluate_bases({"a": a, "b": b, "c": b}, methods)
    methods, results = methods[1], results[1]
    # The average cancels most of the first axis. A-only keeps that axis.
    assert predictive_score(methods["energy_average"].basis, torch.eye(4)[:, 1:2]) == 1
    assert predictive_score(methods["energy_a"].basis, torch.eye(4)[:, :1]) == 1
    assert results["energy_average"]["energy"]["a"] == pytest.approx(9 / 154)
    assert results["energy_average"]["energy"]["b"] == pytest.approx(100 / 222)
    assert (
        results["energy_average"]["selected_rank"]
        == results["energy_a"]["selected_rank"]
        == 1
    )
    with pytest.raises(ValueError, match="smaller than the candidate"):
        select_bases(a, b, (2,), 2, include_a_only=False)


def test_pooled_energy_preserves_opposite_signed_gradients():
    a = torch.diag(torch.tensor([4.0, 1.0, 0.0]))
    methods, _ = select_bases(a, -a, (1,), 2, include_a_only=False)
    results, _ = evaluate_bases({"a": a, "b": -a, "c": a}, methods)
    assert (
        results[1]["energy_average"]["selection_status"] == "insufficient_energy_rank"
    )
    pooled = results[1]["energy_pooled"]
    assert pooled["selection_status"] == "ok"
    assert pooled["selected_rank"] == 1
    assert pooled["selection_numerical_rank"] == 2
    assert pooled["energy"]["c"] == pytest.approx(16 / 17)


def test_pooled_basis_matches_gram_eigenspace_at_rank_k():
    a = torch.tensor(
        [[5.0, 0.0, 0.0], [0.0, 2.0, 0.0], [1.0, 0.0, 0.1], [0.0, 0.0, 0.0]]
    )
    b = torch.tensor(
        [[0.0, 1.0, 0.0], [3.0, 0.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]]
    )
    methods, _ = select_bases(a, b, (1, 2), 3, include_a_only=False)
    eigenvalues, expected = torch.linalg.eigh(a @ a.T + b @ b.T)
    for rank, selections in methods.items():
        assert eigenvalues[-rank] - eigenvalues[-rank - 1] > 1
        actual = selections["energy_pooled"].basis
        target = expected[:, -rank:]
        assert actual.shape == (4, rank)
        assert actual.dtype == torch.float32
        torch.testing.assert_close(
            actual.T @ actual, torch.eye(rank), atol=1e-6, rtol=0
        )
        torch.testing.assert_close(
            actual @ actual.T, target @ target.T, atol=1e-6, rtol=0
        )


@pytest.mark.parametrize("scale, expected_rank", [(0.0, 0), (1.0, 1)])
def test_pooled_insufficient_rank_has_no_held_out_score(scale, expected_rank):
    a = torch.diag(torch.tensor([scale, 0.0, 0.0]))
    zero = torch.zeros_like(a)
    methods, _ = select_bases(a, zero, (2,), 3, include_a_only=False)
    results, _ = evaluate_bases({"a": a, "b": zero, "c": torch.eye(3)}, methods)
    pooled = results[2]["energy_pooled"]
    assert pooled["selection_status"] == "insufficient_energy_rank"
    assert pooled["selected_rank"] == 0
    assert pooled["selection_numerical_rank"] == expected_rank
    assert pooled["energy"]["c"] is None


def test_rank_deficient_candidates_are_reported_without_padding():
    a = torch.diag(torch.tensor([4.0, 0.0, 0.0, 0.0]))
    b = torch.diag(torch.tensor([4.0, 3.0, 0.0, 0.0]))
    methods, diagnostics = select_bases(a, b, (1, 2), 3, include_a_only=True)
    assert diagnostics["a"]["effective_rank"] == 1
    assert diagnostics["b"]["effective_rank"] == 2
    assert diagnostics["a"]["numerical_rank"] == 1
    assert methods[1]["reproducibility"].basis.shape == (4, 1)
    assert methods[2]["reproducibility"].status == "insufficient_candidate_rank"
    assert methods[2]["reproducibility"].basis is None
    assert methods[2]["energy_average"].basis.shape == (4, 2)
    assert methods[2]["energy_a"].status == "insufficient_energy_rank"


def test_candidate_and_energy_cutoff_ties_are_explicit():
    gradient = torch.diag(torch.tensor([5.0, 5.0, 1.0, 1.0]))
    methods, diagnostics = select_bases(
        gradient, gradient, (1,), 3, include_a_only=True
    )
    assert diagnostics["a"]["near_tied_cutoff"]
    assert methods[1]["reproducibility"].status == "candidate_cutoff_tie"
    assert methods[1]["energy_average"].status == "energy_cutoff_tie"
    assert methods[1]["energy_pooled"].status == "energy_cutoff_tie"
    assert methods[1]["energy_a"].status == "energy_cutoff_tie"


@pytest.mark.parametrize("fill", [0.0, float("nan"), float("inf")])
def test_zero_and_nonfinite_gradients_are_recorded_without_invalid_scores(fill):
    a, bad = torch.diag(torch.arange(4.0)), torch.full((4, 4), fill)
    methods, info = select_bases(a, bad, (1,), 2, include_a_only=True)
    rows, gradient_info = evaluate_bases({"a": a, "b": bad, "c": bad}, methods)
    status = "zero_gradient" if fill == 0 else "nonfinite_gradient"
    assert info["b"]["status"] == gradient_info["c"]["status"] == status
    assert all(result["energy"]["c"] is None for result in rows[1].values())
    pooled = rows[1]["energy_pooled"]
    if fill == 0:
        assert pooled["selection_status"] == "ok"
        assert pooled["energy"]["b"] is None
        assert gradient_info["c"]["frobenius_norm"] == 0
        assert gradient_info["c"]["numerical_rank"] == 0
        assert predictive_score(torch.eye(4), bad) is None
    else:
        assert pooled["selection_status"] == "nonfinite_gradient"
        assert pooled["selected_rank"] == 0
        assert gradient_info["c"]["frobenius_norm"] is None
        assert gradient_info["c"]["numerical_rank"] is None
        with pytest.raises(FloatingPointError, match="nonfinite"):
            predictive_score(torch.eye(4), bad)


@pytest.fixture
def corpus():
    source = WikitextSource(WIKITEXT_VARIANT, WIKITEXT_REVISION, 12, 128)
    rows = {
        split: [
            row
            for article_id in range(8)
            for row in (
                "",
                f" = {split} {article_id} = ",
                "",
                f"Article {article_id} " + "x" * 20,
            )
        ]
        for split in SPLITS
    }
    return prepare_corpus(rows, source, 5)


def test_triplet_plan_is_deterministic_document_disjoint_and_auditable(corpus):
    options = {"split": "validation", "batch_size": 2, "triplet_count": 20, "seed": 101}
    plan = make_triplet_plan(corpus, **options)
    assert json.loads(json.dumps(plan, allow_nan=False)) == plan
    assert make_triplet_plan(corpus, **options) == plan
    assert make_triplet_plan(corpus, **(options | {"seed": 100})) != plan
    assert plan["sampling_counts"]["duplicate_context_rejections"] > 0
    seen = {}
    for row in plan["triplets"]:
        examples = [(role, e) for role in ("a", "b", "c") for e in row[f"batch_{role}"]]
        for key in ("index", "document_id", "context_sha256", "example_sha256"):
            assert len({e[key] for _, e in examples}) == 6
        for role, entry in examples:
            dataset = corpus.datasets["validation"]
            source_record = dataset.example_record(entry["index"])
            assert all(entry[key] == value for key, value in source_record.items())
            assert entry["document_id"].startswith("validation:")
            assert entry["document_roles_in_earlier_triplets"] == sorted(
                seen.get(entry["document_id"], ())
            )
            assert entry["token_end_exclusive"] - entry["token_start"] == 6
            seen.setdefault(entry["document_id"], set()).add(role)
    assert any(len(roles) == 3 for roles in seen.values())
    with pytest.raises(ValueError, match="at least 9 distinct articles"):
        make_triplet_plan(corpus, **(options | {"batch_size": 3}))
    with pytest.raises(ValueError, match="unknown official split"):
        make_triplet_plan(corpus, **(options | {"split": "evaluation"}))


@pytest.fixture
def saved_checkpoints(tmp_path, corpus):
    experiment = ExperimentConfig.from_mapping(
        {
            "model": {
                "vocab_size": 257,
                "context_length": 5,
                "n_layers": 1,
                "d_model": 8,
                "n_heads": 2,
                "dropout": 0.2,
            },
            "data": {"context_length": 5, "batch_size": 2, "seed": 22},
            "training": {"device": "cpu", "seed": 21, "max_steps": 2},
            "dataset": asdict(replace(corpus.source, corpus_fingerprint=None)),
            "tokenizer": "byte",
        }
    )
    settings = predictive_pilot.PredictiveSettings(
        split="validation",
        checkpoint_steps=(1, 2),
        ranks=(1, 2),
        candidate_rank=3,
        projections=("q_proj", "up_proj"),
        batch_size=1,
        triplet_count=3,
        sampling_seed=18,
        random_seed=13,
        random_draws=4,
        include_a_only=True,
    )
    paths = tuple(
        tmp_path / f"step-{step:08d}.pt" for step in settings.checkpoint_steps
    )
    for step, path in enumerate(paths, 1):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(step)
            model = Transformer(experiment.model)
        save_checkpoint(
            path,
            Checkpoint(
                step,
                asdict(experiment.bind_corpus(corpus)),
                "cpu",
                model.state_dict(),
                {},
                {},
                {},
                torch.empty(0),
                0.0,
                "",
                "",
            ),
        )
    return experiment, settings, paths


@pytest.fixture
def single_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(previous)


def test_harness_selects_from_identical_a_b_before_accessing_c(
    corpus, saved_checkpoints, single_thread, monkeypatch
):
    experiment, settings, _ = saved_checkpoints
    settings = replace(settings, triplet_count=1, ranks=(1,), projections=("q_proj",))
    triplets = predictive_pilot._plan(corpus, settings)["triplets"]
    a, b, first_c = (
        torch.diag(t)
        for t in (
            torch.tensor([8.0, 2.0, 1.0, 0, 0, 0, 0, 0]),
            torch.tensor([7.0, 0.0, 0.0, 12, 1, 0, 0, 0]),
            torch.tensor([9.0, 0.0, 0.0, 0, 0, 0, 0, 0]),
        )
    )
    c = first_c
    calls, bases = [], []
    real_select = select_bases

    def select(first, second, *args, **kwargs):
        assert first is a and second is b
        assert calls == ["a", "b"]
        selections, diagnostics = real_select(first, second, *args, **kwargs)
        bases.append(
            {name: method.basis.clone() for name, method in selections[1].items()}
        )
        calls.append("selected")
        return selections, diagnostics

    def extract(_model, _dataset, indices):
        for role, gradient in (("a", a), ("b", b), ("c", c)):
            if indices == [triplets[0][f"batch_{role}"][0]["index"]]:
                calls.append(role)
                if role == "c":
                    assert calls == ["a", "b", "selected", "c"]
                return {MATRIX: gradient}, None
        pytest.fail("unexpected batch")

    monkeypatch.setattr(predictive_pilot, "select_bases", select)
    monkeypatch.setattr(predictive_pilot, "_extract", extract)
    model = Transformer(experiment.model)
    first = predictive_pilot._measure(model, None, triplets, settings, 1)[0]
    calls.clear()
    c = first_c.roll(3, dims=0)
    second = predictive_pilot._measure(model, None, triplets, settings, 1)[0]
    assert all(torch.equal(value, bases[1][name]) for name, value in bases[0].items())
    for method in (
        "reproducibility",
        "energy_average",
        "energy_a",
        "energy_pooled",
        "random",
    ):
        assert (
            first["methods"][method]["selected_rank"]
            == second["methods"][method]["selected_rank"]
            == 1
        )
        assert (
            first["methods"][method]["energy"]["c"]
            != second["methods"][method]["energy"]["c"]
        )
    assert first["pooled_paired_difference"] == 1.0
    assert second["pooled_paired_difference"] == -1.0
    assert first["paired_difference"] == second["paired_difference"] == 0.0

    calls.clear()
    c = torch.zeros_like(first_c)
    invalid = predictive_pilot._measure(model, None, triplets, settings, 1)[0]
    assert invalid["methods"]["energy_pooled"]["selection_status"] == "ok"
    assert invalid["pooled_paired_difference"] is None


def test_checkpoints_reuse_exact_triplets_and_preserve_state_rng(
    corpus, saved_checkpoints, single_thread, monkeypatch
):
    experiment, settings, paths = saved_checkpoints
    plan = predictive_pilot._plan(corpus, settings)
    models, forwards = [], []
    real_load = predictive_pilot._load_model

    def load(*args):
        model, provenance = real_load(*args)
        model.train()
        model.final_norm.eval()
        model.register_buffer("example_buffer", torch.zeros(1))
        parameter = next(model.parameters())
        parameter.grad = torch.ones_like(parameter)
        states = {key: value.clone() for key, value in model.state_dict().items()}
        modes = [module.training for module in model.modules()]

        def register(current, _):
            forwards.append([module.training for module in current.modules()])
            current.example_buffer.add_(1)
            torch.rand(())

        model.register_forward_pre_hook(register)
        models.append((model, states, modes))
        return model, provenance

    monkeypatch.setattr(predictive_pilot, "_load_model", load)
    before = capture_rng(torch.device("cpu"))
    measured = predictive_pilot.analyze_checkpoints(
        experiment, corpus, plan, settings, paths
    )
    after = capture_rng(torch.device("cpu"))
    assert torch.equal(before.pop("torch_cpu"), after.pop("torch_cpu"))
    assert before == after
    assert len(forwards) == 18 and not any(any(modes) for modes in forwards)
    for model, states, modes in models:
        assert [module.training for module in model.modules()] == modes
        assert all(
            torch.equal(value, states[key]) for key, value in model.state_dict().items()
        )
        assert torch.equal(
            next(model.parameters()).grad, torch.ones_like(next(model.parameters()))
        )
        assert all(p.grad is None for p in list(model.parameters())[1:])
    rows = measured["measurements"]
    for left, right in zip(rows[:12], rows[12:], strict=True):
        expected = plan["triplets"][left["triplet"] - 1]
        assert (
            left["indices"]
            == right["indices"]
            == {
                role: [entry["index"] for entry in expected[f"batch_{role}"]]
                for role in ("a", "b", "c")
            }
        )
        assert left["methods"]["random"]["seed"] == right["methods"]["random"]["seed"]
        assert (
            len(left["methods"]["random"]["held_out_draw_scores"])
            == settings.random_draws
        )

    plan["triplets"][0]["batch_c"][0]["index"] += 1
    with pytest.raises(ValueError, match="saved triplet plan"):
        predictive_pilot.analyze_checkpoints(experiment, corpus, plan, settings, paths)


def test_aggregation_preserves_paired_negative_positive_and_invalid_rows():
    rows = []
    for step, pairs in (
        (40, [(0.5, 0.25), (0.25, 0.375), (None, 0.625)]),
        (80, [(0.625, 0.25), (0.125, 0.375), (0.75, 0.5)]),
    ):
        for triplet_id, (repro, energy) in enumerate(pairs, 1):
            rows.append(
                {
                    "step": step,
                    "triplet": triplet_id,
                    "rank": 2,
                    "matrix": MATRIX,
                    "layer": 0,
                    "projection": "q_proj",
                    "indices": {"a": [1], "b": [2], "c": [triplet_id + 2]},
                    "methods": {
                        "reproducibility": {"energy": {"c": repro}},
                        "energy_average": {"energy": {"c": energy}},
                    },
                    "paired_difference": repro - energy if repro is not None else None,
                }
            )
    raw = {
        "checkpoints": [{"completed_step": 40}, {"completed_step": 80}],
        "measurements": rows,
        "label": "Synthetic",
        "dataset_split": "validation",
        "corpus_fingerprint": "synthetic",
        "profile": False,
    }
    summary = aggregate(raw)
    early = summary["by_checkpoint"][0]
    assert early["paired_difference"]["mean"] == pytest.approx(0.0625)
    assert early["paired_difference"]["median"] == pytest.approx(0.0625)
    assert (
        early["valid_matched_matrix_observations"]
        == early["valid_matched_triplets"]
        == 2
    )
    assert (
        early["invalid_matched_matrix_observations"]
        == early["invalid_matched_triplets"]
        == 1
    )
    assert early["matrix_difference_signs"] == {"positive": 1, "negative": 1, "zero": 0}
    assert early["methods"]["energy_average"]["valid_matrix_scores"] == 3
    assert early["methods"]["energy_average"]["n"] == 2
    changes = summary["checkpoint_comparisons"][0]
    assert changes["valid_matched_triplets"] == 2
    assert changes["metrics"]["paired_difference"]["change"]["mean"] == 0
    assert [t["paired_difference"]["change"] for t in changes["triplets"]] == [
        0.125,
        -0.125,
        None,
    ]
    for row, score in zip(rows, (0.375, None, 0.5, 0.5, 0.375, None), strict=True):
        row["methods"]["energy_pooled"] = {"energy": {"c": score}}
        repro = row["methods"]["reproducibility"]["energy"]["c"]
        row["pooled_paired_difference"] = (
            repro - score if repro is not None and score is not None else None
        )
    extended = aggregate(raw)
    assert extended["by_checkpoint"] == summary["by_checkpoint"]
    assert extended["checkpoint_comparisons"] == summary["checkpoint_comparisons"]
    pooled_early = extended["pooled_by_checkpoint"][0]
    assert (
        pooled_early["valid_matched_triplets"]
        == pooled_early["valid_matched_matrix_observations"]
        == 1
    )
    assert pooled_early["invalid_matched_matrix_observations"] == 2
    assert pooled_early["methods"]["energy_pooled"]["valid_matrix_scores"] == 2
    assert pooled_early["methods"]["energy_pooled"]["mean"] == 0.375
    pooled_late = next(
        r
        for r in extended["pooled_by_checkpoint"]
        if r["step"] == 80 and r["group"] == "overall"
    )
    assert pooled_late["paired_difference"]["mean"] == -0.0625
    assert pooled_late["matrix_difference_signs"] == {
        "positive": 1,
        "negative": 1,
        "zero": 0,
    }
    assert extended["pooled_checkpoint_comparisons"][0]["valid_matched_triplets"] == 1
    rows[-1]["indices"]["c"] = [36]
    with pytest.raises(ValueError, match="identical nonempty triplet plans"):
        aggregate(raw)


def test_cli_and_report_serialization(
    tmp_path, corpus, saved_checkpoints, single_thread, monkeypatch, capsys
):
    pytest.importorskip("matplotlib")
    experiment, settings, paths = saved_checkpoints
    training_path = tmp_path / "training.yaml"
    training_path.write_text(yaml.safe_dump({"experiment": asdict(experiment)}))
    config_path = tmp_path / "analysis.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {"experiment_config": training_path.name, "analysis": asdict(settings)}
        )
    )
    output = tmp_path / "output"
    plan_path = tmp_path / "original_plan.json"
    plan_path.write_text(json.dumps(predictive_pilot._plan(corpus, settings)))
    monkeypatch.setattr(predictive_pilot, "load_wikitext", lambda *_: corpus)
    monkeypatch.setattr(run_predictive_pilot, "version", lambda _: "test")
    monkeypatch.setattr(torch, "set_num_interop_threads", lambda _: None)
    monkeypatch.setenv("MPLCONFIGDIR", str(tmp_path / "mpl"))
    monkeypatch.setattr(
        "sys.argv",
        [
            "run_predictive_pilot.py",
            "--config",
            str(config_path),
            "--output-dir",
            str(output),
            "--corpus-dir",
            str(tmp_path),
            "--checkpoint-dir",
            str(paths[0].parent),
            "--sampling-plan",
            str(plan_path),
            "--threads",
            "1",
        ],
    )
    run_predictive_pilot.main()
    assert "artifacts saved" in capsys.readouterr().out

    def read(filename):
        return json.loads((output / filename).read_text())

    raw = read("raw_measurements.json")
    summary = read("summary.json")
    assert summary == aggregate(raw)
    assert raw["sampling_plan_sha256"] == sha256_file(output / "sampling_plan.json")
    assert raw["experiment_sha256"] == sha256_file(output / "experiment.json")
    for record, path in zip(raw["checkpoints"], paths, strict=True):
        assert record["checkpoint_sha256"] == sha256_file(path)
    assert len(read("sampling_plan.json")["triplets"]) == 3
    assert read("sampling_plan.json") == json.loads(plan_path.read_text())
    assert read("experiment.json")["source_sampling_plan"] == str(plan_path)
    assert read("runtime.json")["process_peak_rss_bytes"] > 0
    for table, count in (
        ("raw_measurements", 24),
        ("by_checkpoint", len(summary["by_checkpoint"])),
        ("checkpoint_comparisons", len(summary["checkpoint_comparisons"])),
        ("pooled_by_checkpoint", len(summary["pooled_by_checkpoint"])),
        (
            "pooled_checkpoint_comparisons",
            len(summary["pooled_checkpoint_comparisons"]),
        ),
    ):
        with (output / f"{table}.csv").open(newline="") as stream:
            records = list(csv.DictReader(stream))
            assert len(records) == count
            if table == "raw_measurements":
                assert {
                    "energy_pooled_energy_c",
                    "pooled_paired_difference",
                } <= records[0].keys()
    plots = sorted((output / "plots").glob("*.png"))
    assert len(plots) == 4 and all(p.stat().st_size > 0 for p in plots)
    assert all(
        Path(record["checkpoint_path"]).is_file() for record in raw["checkpoints"]
    )
