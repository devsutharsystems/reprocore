"""Small CPU checks for fixed-state gradient subspace comparisons."""

import json
import math
import random
import subprocess
import sys
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from reprocore.analysis.gradients import extract_gradients
from reprocore.analysis.null_model import estimate_null
from reprocore.analysis.principal_angles import compare_subspaces
from reprocore.analysis.reproducibility import (
    AnalysisSettings,
    run_analysis,
    sample_minibatch_pairs,
    write_report,
)
from reprocore.analysis.subspace import decompose_gradient, decompose_gradient_ranks
from reprocore.data import ByteTokenizer, DataConfig, NextTokenDataset
from reprocore.models.transformer import Transformer, TransformerConfig
from reprocore.training.checkpoint import capture_rng, restore_rng
from reprocore.training.config import DatasetSource, ExperimentConfig, TrainingConfig
from reprocore.training.experiment import run_experiment

ROOT = Path(__file__).resolve().parents[1]
QUERY_WEIGHT = "blocks.0.attn.q_proj.weight"


@pytest.fixture(scope="module")
def config():
    return ExperimentConfig(
        tokenizer="byte",
        model=TransformerConfig(
            vocab_size=ByteTokenizer.vocab_size,
            context_length=4,
            n_layers=1,
            d_model=8,
            n_heads=2,
            mlp_ratio=2,
            dropout=0.3,
        ),
        data=DataConfig(context_length=4, batch_size=2, validation_ratio=0.25, seed=3),
        training=TrainingConfig(max_steps=1, device="cpu", seed=7),
        dataset=DatasetSource(
            "synthetic",
            ("Four little birds", "The red fox ran", "Blue mountain", "Maps and stars"),
        ),
    )


@pytest.fixture
def model(config):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(config.training.seed)
        return Transformer(config.model)


@pytest.fixture
def batch():
    dataset = NextTokenDataset(["abcdefg", "9876543"], context_length=4)
    return tuple(tensor.unsqueeze(0) for tensor in dataset[0])


def test_identical_orthogonal_and_rotated_subspaces():
    axes = torch.eye(4)
    first = axes[:, :2]
    rotation_and_sign = torch.tensor([[0.6, 0.8], [0.8, -0.6]])
    for equivalent in (first, first @ rotation_and_sign, -first):
        result = compare_subspaces(first, equivalent)
        assert result.cosines == pytest.approx([1.0, 1.0])
        assert result.angles_radians == pytest.approx([0.0, 0.0], abs=5e-4)
        assert result.squared_overlap == pytest.approx(2.0)
        assert result.normalized_overlap == pytest.approx(1.0)
        assert result.chordal_distance == pytest.approx(0.0, abs=5e-4)

    result = compare_subspaces(first, axes[:, 2:])
    assert result.cosines == (0.0, 0.0)
    assert result.angles_radians == pytest.approx([math.pi / 2] * 2)
    assert result.normalized_overlap == 0.0
    assert result.chordal_distance == pytest.approx(math.sqrt(2))


def test_known_principal_angles_and_projection_formulas():
    eye = torch.eye(4)
    a = eye[:, :2]
    b = torch.stack((0.5 * eye[:, 0] + math.sqrt(3) / 2 * eye[:, 2], eye[:, 1]), dim=1)
    result = compare_subspaces(a, b)
    assert result.cosines == pytest.approx([1.0, 0.5])
    assert result.angles_radians == pytest.approx([0.0, math.pi / 3])
    p_a, p_b = a @ a.T, b @ b.T
    assert result.squared_overlap == pytest.approx(torch.trace(p_a @ p_b).item())
    assert result.normalized_overlap == pytest.approx(0.625)
    assert result.chordal_distance == pytest.approx(
        (p_a - p_b).norm().item() / math.sqrt(2)
    )


def test_unequal_ranks_are_symmetric_and_containment_scores_one():
    a, b = torch.eye(4)[:, :1], torch.eye(4)[:, :3]
    result = compare_subspaces(a, b)
    assert result == compare_subspaces(b, a)
    assert result.cosines == (1.0,)
    assert result.squared_overlap == 1.0
    assert result.normalized_overlap == 1.0
    assert result.chordal_distance == 1.0


def test_principal_angle_inputs_must_be_orthonormal_and_nonempty():
    with pytest.raises(ValueError, match="orthonormal"):
        compare_subspaces(torch.ones(4, 2), torch.eye(4)[:, :2])
    with pytest.raises(ValueError, match="positive rank"):
        compare_subspaces(torch.empty(4, 0), torch.eye(4)[:, :2])
    with pytest.raises(ValueError, match="ambient dimension"):
        compare_subspaces(torch.eye(3), torch.eye(4))


def test_svd_left_basis_reconstruction_and_energy():
    matrix = torch.tensor(
        [[0.0, 3.0, 0.0], [4.0, 0.0, 0.0], [0.0, 0.0, 2.0], [3.0, 0.0, 0.0]]
    )
    results = decompose_gradient_ranks(matrix, (1, 2, 3))
    for rank, result in results.items():
        basis = result.basis
        assert basis.shape == (4, rank)
        torch.testing.assert_close(basis.T @ basis, torch.eye(rank))
        assert result.singular_values == pytest.approx([5, 3, 2])
        reconstruction = basis @ (basis.T @ matrix)
        expected = matrix.clone()
        expected[:, rank:] = 0
        torch.testing.assert_close(reconstruction, expected)
        residual_energy = (matrix - reconstruction).square().sum().item()
        expected_energy = (25 / 38, 34 / 38, 1.0)[rank - 1]
        assert result.captured_energy == pytest.approx(expected_energy)
        assert result.captured_energy == pytest.approx(1 - residual_energy / 38)


def test_zero_rank_deficient_and_tied_cutoff():
    zero = decompose_gradient(torch.zeros(4, 3), 2)
    assert zero.basis.shape == (4, 0)
    assert zero.singular_values == (0, 0, 0)
    assert zero.effective_rank == zero.numerical_rank == 0
    assert zero.captured_energy is None

    deficient = torch.diag(torch.tensor([4.0, 1e-9, 0.0]))
    result = decompose_gradient(deficient, 3)
    assert result.effective_rank == result.numerical_rank == 1
    assert result.captured_energy == pytest.approx(1)
    torch.testing.assert_close(result.basis @ (result.basis.T @ deficient), deficient)

    assert decompose_gradient(torch.eye(3), 2).near_tied_cutoff
    assert not decompose_gradient(torch.eye(3), 3).near_tied_cutoff


@pytest.mark.parametrize("scale", [1e-30, 1e30])
def test_scaled_svd_keeps_energy_finite(scale):
    result = decompose_gradient(torch.diag(torch.tensor([3.0, 1.0])) * scale, 1)
    assert result.singular_values == pytest.approx([3 * scale, scale], rel=1e-6, abs=0)
    assert result.captured_energy == pytest.approx(0.9)


@pytest.mark.parametrize("rank", [0, 3, 1.5, True])
def test_svd_rejects_invalid_ranks(rank):
    with pytest.raises(ValueError, match="ranks must be integers"):
        decompose_gradient(torch.zeros(4, 2), rank)


@pytest.mark.parametrize("value", [float("inf"), float("nan")])
def test_svd_rejects_nonfinite_matrices(value):
    with pytest.raises(FloatingPointError, match="nonfinite gradient"):
        decompose_gradient(torch.tensor([[value]]), 1)


def test_random_null_theory_statistics_and_seed():
    def run():
        return estimate_null(
            12, 2, 3, draws=2048, generator=torch.Generator().manual_seed(41)
        )

    null = run()
    assert null == run()
    assert null.expected_squared_overlap == 0.5
    assert null.mean == pytest.approx(null.expected_squared_overlap, abs=0.025)
    overlaps = torch.tensor(null.sorted_overlaps)
    assert null.standard_deviation == pytest.approx(overlaps.std(unbiased=True).item())
    for quantile, value in null.quantiles.items():
        assert value == pytest.approx(torch.quantile(overlaps, float(quantile)).item())
    observed = null.sorted_overlaps[-1]
    assert (
        null.upper_tail_probability(observed)
        == (1 + null.sorted_overlaps.count(observed)) / 2049
    )
    assert null.upper_tail_probability(2.0) == 1 / 2049


def test_full_space_null_is_degenerate_and_includes_ties():
    null = estimate_null(3, 3, 2, draws=8, generator=torch.Generator().manual_seed(1))
    assert null.expected_squared_overlap == null.mean == 2.0
    assert null.standard_deviation == 0.0
    assert null.upper_tail_probability(2.0) == 1.0


def test_pair_sampling_is_deterministic_disjoint_and_local():
    rng_state = random.getstate()
    options = {"batch_size": 3, "pair_count": 8, "seed": 59}
    pairs = sample_minibatch_pairs(9, **options)
    assert pairs == sample_minibatch_pairs(9, **options)
    assert pairs != sample_minibatch_pairs(9, **{**options, "seed": 60})
    assert random.getstate() == rng_state
    for a, b in pairs:
        assert len(a) == len(b) == 3
        assert len(set(a + b)) == 6
        assert set(a + b) <= set(range(9))
    with pytest.raises(ValueError, match="require at least 6 windows"):
        sample_minibatch_pairs(5, **options)


def test_separate_gradients_match_independent_backwards_and_preserve_model(model):
    dataset = NextTokenDataset(["abcdefghijk", "0123456789"], context_length=4)
    indices_a, indices_b = sample_minibatch_pairs(
        len(dataset), batch_size=2, pair_count=1, seed=4
    )[0]
    batches = [
        tuple(
            torch.stack(items)
            for items in zip(*(dataset[index] for index in indices), strict=True)
        )
        for indices in (indices_a, indices_b)
    ]
    model.train()
    model.blocks[0].residual_dropout.eval()
    modes = [module.training for module in model.modules()]
    values = deepcopy(model.state_dict())
    previous_gradients = {}
    for index, (name, parameter) in enumerate(model.named_parameters(), start=1):
        parameter.grad = torch.full_like(parameter, float(index))
        previous_gradients[name] = parameter.grad, parameter.grad.clone()

    with torch.no_grad(), torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        a, b = (extract_gradients(model, batch) for batch in batches)
    assert (
        set(a)
        == set(b)
        == {
            "blocks.0.attn.q_proj.weight",
            "blocks.0.attn.k_proj.weight",
            "blocks.0.attn.v_proj.weight",
            "blocks.0.attn.out_proj.weight",
            "blocks.0.mlp.up_proj.weight",
            "blocks.0.mlp.down_proj.weight",
        }
    )
    assert not torch.allclose(a[QUERY_WEIGHT], b[QUERY_WEIGHT])

    for batch, actual in zip(batches, (a, b), strict=True):
        reference = deepcopy(model).eval()
        reference.zero_grad(set_to_none=True)
        logits, _ = reference(batch[0])
        F.cross_entropy(logits.flatten(0, 1), batch[1].flatten()).backward()
        for name, parameter in reference.named_parameters():
            if name in actual:
                assert actual[name].dtype == torch.float32
                torch.testing.assert_close(actual[name], parameter.grad, rtol=0, atol=0)
    assert [module.training for module in model.modules()] == modes
    for name, parameter in model.named_parameters():
        torch.testing.assert_close(parameter, values[name], rtol=0, atol=0)
        original, expected_value = previous_gradients[name]
        assert parameter.grad is original
        torch.testing.assert_close(parameter.grad, expected_value, rtol=0, atol=0)


def test_buffer_writes_are_isolated_and_eval_mode_restored(config, batch):
    class BufferedTransformer(Transformer):
        def forward(self, input_ids, targets=None):
            assert not any(module.training for module in self.modules())
            self.counter.add_(1)
            logits, loss = super().forward(input_ids, targets)
            return logits, loss * self.counter

    model = BufferedTransformer(config.model).eval()
    buffer = torch.tensor(0.0)
    model.register_buffer("counter", buffer)
    a, b = extract_gradients(model, batch), extract_gradients(model, batch)
    assert model.counter is buffer
    assert model.counter.item() == 0.0
    assert not model.training
    for name in a:
        torch.testing.assert_close(a[name], b[name], rtol=0, atol=0)
    assert all(parameter.grad is None for parameter in model.parameters())


def test_reports_nonfinite_and_missing_gradients_and_restores_mode(
    model, batch, monkeypatch
):
    q_proj = model.blocks[0].attn.q_proj
    with (
        q_proj.weight.register_hook(lambda grad: torch.full_like(grad, float("nan"))),
        pytest.raises(
            FloatingPointError, match=f"nonfinite gradient for {QUERY_WEIGHT}"
        ),
    ):
        extract_gradients(model, batch)
    assert model.training
    assert all(parameter.grad is None for parameter in model.parameters())

    q_proj.weight.requires_grad_(False)
    with pytest.raises(ValueError, match="weight is frozen"):
        extract_gradients(model, batch)
    q_proj.weight.requires_grad_(True)
    monkeypatch.setattr(q_proj, "forward", lambda tokens: torch.zeros_like(tokens))
    with pytest.raises(ValueError, match=f"missing gradient for {QUERY_WEIGHT}"):
        extract_gradients(model, batch)
    assert model.training


def test_json_report_and_fixed_seed_reproducibility(config, tmp_path):
    settings = AnalysisSettings(batch_size=2, ranks=(1, 2), pair_count=3, null_draws=32)
    start_rng = torch.get_rng_state()
    path = tmp_path / "results" / "fixed-seed.json"
    report = run_analysis(config, settings)
    assert report == run_analysis(config, settings)
    assert torch.equal(torch.get_rng_state(), start_rng)
    write_report(path, report)
    with pytest.raises(FileExistsError):
        write_report(path, {"label": "would replace report"})
    parsed = json.loads(path.read_text())
    assert parsed["label"] == "synthetic sanity-check measurements"
    assert parsed["settings"]["ranks"] == [1, 2]
    expected_pairs = sample_minibatch_pairs(
        parsed["dataset"]["window_count"], batch_size=2, pair_count=3, seed=0
    )
    for pair, (a, b) in zip(parsed["pairs"], expected_pairs, strict=True):
        assert pair["indices_a"] == a and pair["indices_b"] == b
        assert pair["shared_boundary_token_positions"] == sum(
            abs(i - j) == 1 for i in a for j in b
        )
        row = pair["parameters"][QUERY_WEIGHT]
        assert row["gradient_shape"] == [8, 8]
        assert len(row["batch_a"]["singular_values"]) == 8
        for rank in ("1", "2"):
            comparison = row["by_rank"][rank]["comparison"]
            assert len(comparison["cosines"]) == int(rank)
            assert comparison["null_key"] in parsed["null_distributions"]
    assert parsed["summary"][QUERY_WEIGHT]["by_rank"]["1"]["pair_count"] == 3


def test_runner_represents_unresolved_subspaces_as_null(config, monkeypatch):
    def zero_gradients(model, batch):
        return {
            name: torch.zeros_like(value)
            for name, value in extract_gradients(model, batch).items()
        }

    monkeypatch.setattr(
        "reprocore.analysis.reproducibility.extract_gradients", zero_gradients
    )
    report = run_analysis(
        config, AnalysisSettings(batch_size=1, pair_count=1, null_draws=2)
    )
    json.dumps(report, allow_nan=False)
    row = report["pairs"][0]["parameters"][QUERY_WEIGHT]["by_rank"]["2"]
    assert row["status"] == "no_resolved_subspace"
    assert row["comparison"] is None
    assert row["batch_a"]["captured_energy"] is None
    summary = report["summary"][QUERY_WEIGHT]["by_rank"]["2"]
    assert summary["compared_pair_count"] == 0
    assert summary["mean_normalized_overlap"] is None
    assert report["null_distributions"] == {}


@pytest.fixture(scope="module")
def checkpoint_path(config, tmp_path_factory):
    run_dir = tmp_path_factory.mktemp("training-checkpoint")
    device = torch.device("cpu")
    original_rng = capture_rng(device)
    try:
        run_experiment(
            replace(
                config, training=replace(config.training, save_final_checkpoint=True)
            ),
            run_dir,
        )
    finally:
        restore_rng(original_rng, device)
    return run_dir / "checkpoints" / "step-00000001.pt"


def test_analysis_reads_a_trusted_training_checkpoint_without_changing_artifacts(
    config, checkpoint_path
):
    run_dir = checkpoint_path.parents[1]
    before = {path: path.read_bytes() for path in run_dir.rglob("*") if path.is_file()}
    analysis_config = replace(
        config,
        data=replace(config.data, batch_size=3),
        training=replace(
            config.training, learning_rate=0.02, weight_decay=0.0, max_steps=13
        ),
    )
    settings = AnalysisSettings(batch_size=1, pair_count=1, null_draws=8)
    report = run_analysis(analysis_config, settings, checkpoint_path=checkpoint_path)
    assert report["model"]["source"] == "training_checkpoint"
    assert report["model"]["completed_step"] == 1
    parsed = json.loads(json.dumps(report))
    assert parsed["model"]["checkpoint_training_data"] == {
        "source": config.dataset.source,
        "documents": list(config.dataset.documents),
        "tokenizer": config.tokenizer,
        "split_seed": config.data.seed,
        "validation_ratio": config.data.validation_ratio,
        "context_length": config.data.context_length,
        "batch_size": config.data.batch_size,
    }
    assert parsed["settings"]["batch_size"] == 1
    assert report["pairs"] != run_analysis(analysis_config, settings)["pairs"]
    assert {
        path: path.read_bytes() for path in run_dir.rglob("*") if path.is_file()
    } == before

    incompatible = replace(config, model=replace(config.model, n_heads=4))
    with pytest.raises(
        ValueError, match="checkpoint model configuration is incompatible"
    ):
        run_analysis(incompatible, settings, checkpoint_path=checkpoint_path)


@pytest.mark.parametrize("reorder", [False, True], ids=["different-text", "reordered"])
def test_checkpoint_rejects_different_documents(config, checkpoint_path, reorder):
    documents = tuple(reversed(config.dataset.documents)) if reorder else ("a", "b")
    incompatible = replace(config, dataset=replace(config.dataset, documents=documents))
    settings = AnalysisSettings(batch_size=1, pair_count=1, null_draws=8)
    with pytest.raises(ValueError, match=r"checkpoint dataset\.documents \(ordered\)"):
        run_analysis(incompatible, settings, checkpoint_path=checkpoint_path)


@pytest.mark.parametrize(
    ("field", "value"), [("seed", 9), ("validation_ratio", 0.5), ("context_length", 3)]
)
def test_checkpoint_rejects_different_split_settings(
    config, checkpoint_path, field, value
):
    incompatible = replace(config, data=replace(config.data, **{field: value}))
    settings = AnalysisSettings(batch_size=1, pair_count=1, null_draws=8)
    with pytest.raises(ValueError, match=rf"checkpoint data\.{field}\b"):
        run_analysis(incompatible, settings, checkpoint_path=checkpoint_path)


def test_cli_smoke_and_invalid_rank(tmp_path):
    output = tmp_path / "gradient-analysis.json"
    command = [
        sys.executable,
        "scripts/analyze_gradients.py",
        "--config",
        "configs/adamw_tiny.yaml",
        "--output",
        str(output),
        "--pairs",
        "2",
        "--batch-size",
        "2",
        "--null-draws",
        "32",
    ]
    result = subprocess.run(
        command + ["--rank", "2"], cwd=ROOT, capture_output=True, text=True, check=True
    )
    assert "Synthetic sanity-check measurements" in result.stdout
    report = json.loads(output.read_text())
    assert report["runtime"]["device"] == "cpu"
    assert len(report["pairs"]) == 2
    assert len(report["summary"]) == 6

    invalid = subprocess.run(
        command + ["--rank", "100"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert invalid.returncode == 1
    assert "candidate rank 100 exceeds min(shape)" in invalid.stderr
    assert report == json.loads(output.read_text())
