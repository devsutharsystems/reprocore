"""CPU checks for AdamW training, validation, and experiment records."""

import json
import math
import subprocess
import sys
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
import yaml
from torch import Tensor
from torch.utils.data import DataLoader

from reprocore.data import (
    ByteTokenizer,
    DataConfig,
    NextTokenDataset,
    create_dataloaders,
)
from reprocore.models.transformer import Transformer, TransformerConfig
from reprocore.training.config import ExperimentConfig, TrainingConfig
from reprocore.training.trainer import evaluate, train

CPU = torch.device("cpu")
ROOT = Path(__file__).resolve().parents[1]
DOCUMENTS = ["abcdefg" * 3, "defghij" * 3, "ghijklm" * 3, "jklmnop" * 3]


@pytest.fixture(autouse=True)
def seed_cpu() -> Iterator[None]:
    """Give each check a fixed initial RNG state without changing other tests."""
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(7)
        yield


@pytest.fixture
def model() -> Transformer:
    return Transformer(
        TransformerConfig(
            vocab_size=257,
            context_length=5,
            n_layers=1,
            d_model=12,
            n_heads=3,
            mlp_ratio=2,
        )
    )


def test_training_updates_parameters_and_fits_repeated_data(model: Transformer) -> None:
    dataset = NextTokenDataset(["ab" * 17], context_length=4)
    batches = DataLoader(dataset, batch_size=4)
    validation = DataLoader(dataset, batch_size=3)
    config = TrainingConfig(learning_rate=0.03, max_steps=12, eval_interval=5)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate)
    initial_parameters = [
        parameter.detach().clone() for parameter in model.parameters()
    ]

    history = train(model, optimizer, batches, validation, config, device=CPU)

    assert any(
        not torch.equal(initial, parameter)
        for initial, parameter in zip(
            initial_parameters, model.parameters(), strict=True
        )
    )
    assert history[-1].train_loss < history[0].train_loss * 0.5
    assert [row.step for row in history] == list(range(1, config.max_steps + 1))
    assert {state["step"].item() for state in optimizer.state.values()} == {
        config.max_steps
    }
    assert [row.step for row in history if row.validation_loss is not None] == [
        5,
        10,
        12,
    ]


def test_training_uses_the_dataset_next_token_targets(model: Transformer) -> None:
    loader = DataLoader(NextTokenDataset(["ab", "cd"], context_length=5), batch_size=1)
    eod = ByteTokenizer.eod_token_id
    expected_inputs = torch.tensor([[ord("a"), ord("b"), eod, ord("c"), ord("d")]])
    expected_targets = torch.tensor([[ord("b"), eod, ord("c"), ord("d"), eod]])
    with torch.inference_mode():
        logits, _ = model(expected_inputs)
        expected_loss = F.cross_entropy(logits.transpose(1, 2), expected_targets).item()

    def check_alignment(module: Transformer, args: tuple[Tensor, Tensor]) -> None:
        inputs, targets = args
        torch.testing.assert_close(inputs, expected_inputs)
        torch.testing.assert_close(targets, expected_targets)

    model.register_forward_pre_hook(check_alignment)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
    history = train(
        model, optimizer, loader, list(loader), TrainingConfig(max_steps=1), device=CPU
    )
    assert history[0].train_loss == pytest.approx(expected_loss)


@pytest.mark.parametrize("initial_mode", [True, False])
def test_evaluation_is_token_weighted_and_preserves_parameters_and_mode(
    model: Transformer, initial_mode: bool
) -> None:
    batches = [
        (torch.tensor([[1, 2, 3], [4, 5, 6]]), torch.tensor([[2, 3, 4], [5, 6, 7]])),
        (torch.tensor([[8]]), torch.tensor([[9]])),
    ]
    with torch.inference_mode():
        token_losses = torch.cat(
            [
                F.cross_entropy(
                    model(inputs)[0].flatten(0, 1), targets.flatten(), reduction="none"
                )
                for inputs, targets in batches
            ]
        )
    expected = token_losses.double().mean().item()
    unweighted = (token_losses[:6].mean().item() + token_losses[-1].item()) / 2
    assert abs(expected - unweighted) > 1e-5
    initial_state = {name: value.clone() for name, value in model.state_dict().items()}
    model.train(initial_mode)
    model.embedding_dropout.train(not initial_mode)
    modes = []

    def track_mode(module: Transformer, _args: tuple[Tensor, ...]) -> None:
        modes.append((module.training, torch.is_inference_mode_enabled()))

    model.register_forward_pre_hook(track_mode)
    metrics = evaluate(model, batches, CPU)

    assert modes == [(False, True), (False, True)]
    assert model.training is initial_mode
    assert model.embedding_dropout.training is not initial_mode
    for name, value in model.state_dict().items():
        torch.testing.assert_close(value, initial_state[name], rtol=0, atol=0)
    assert metrics.loss == pytest.approx(expected, abs=1e-6, rel=0)
    assert metrics.perplexity == pytest.approx(math.exp(metrics.loss), rel=1e-12)


def test_validation_does_not_advance_the_training_loader(model: Transformer) -> None:
    data = DataConfig(context_length=4, batch_size=2, validation_ratio=0.25, seed=12)
    batches, validation = create_dataloaders(DOCUMENTS, data)
    reference, _ = create_dataloaders(DOCUMENTS, data)
    expected = [inputs for inputs, _ in reference] + [inputs for inputs, _ in reference]
    observed = []

    def track_training_batch(module: Transformer, args: tuple[Tensor, Tensor]) -> None:
        if module.training:
            observed.append(args[0])

    model.register_forward_pre_hook(track_training_batch)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
    config = TrainingConfig(max_steps=len(expected), eval_interval=1)
    train(model, optimizer, batches, validation, config, device=CPU)

    for actual, wanted in zip(observed, expected, strict=True):
        torch.testing.assert_close(actual, wanted)


def test_gradient_clipping_records_raw_norm_and_clips_before_step(
    model: Transformer,
) -> None:
    batch = (torch.tensor([[1, 2, 3, 4]]), torch.tensor([[2, 3, 4, 5]]))

    def global_norm() -> float:
        gradients = [p.grad.flatten() for p in model.parameters() if p.grad is not None]
        return torch.linalg.vector_norm(torch.cat(gradients)).item()

    _, loss = model(*batch)
    assert loss is not None
    loss.backward()
    expected_norm = global_norm()
    threshold = expected_norm / 4
    norms_at_update = []
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
    optimizer.register_step_pre_hook(lambda *_: norms_at_update.append(global_norm()))

    [metrics] = train(
        model,
        optimizer,
        [batch],
        [batch],
        TrainingConfig(max_steps=1, grad_clip_norm=threshold),
        device=CPU,
    )

    assert metrics.gradient_norm == pytest.approx(expected_norm, rel=1e-6)
    assert norms_at_update == pytest.approx([threshold], rel=1e-6, abs=1e-6)


@pytest.mark.parametrize("invalid_loss", [float("nan"), float("inf")])
def test_nonfinite_train_loss_prevents_an_update(
    model: Transformer, invalid_loss: float
) -> None:
    batch = (torch.tensor([[1, 2]]), torch.tensor([[2, 3]]))
    model.register_forward_hook(lambda *_: (None, torch.tensor(invalid_loss)))
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
    history = []

    with pytest.raises(FloatingPointError, match="training step 1.*nonfinite loss"):
        train(
            model,
            optimizer,
            [batch],
            [batch],
            TrainingConfig(max_steps=1),
            device=CPU,
            on_step=history.append,
        )

    assert not optimizer.state
    assert history == []


@pytest.mark.parametrize(
    "clip, error", [(None, FloatingPointError), (1.0, RuntimeError)]
)
def test_nonfinite_gradients_prevent_an_update(
    model: Transformer, clip: float | None, error: type[Exception]
) -> None:
    batch = (torch.tensor([[1, 2]]), torch.tensor([[2, 3]]))
    model.token_embedding.weight.register_hook(
        lambda grad: torch.full_like(grad, math.inf)
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)

    with pytest.raises(error, match="training step 1.*non-?finite"):
        train(
            model,
            optimizer,
            [batch],
            [batch],
            TrainingConfig(max_steps=1, grad_clip_norm=clip),
            device=CPU,
        )

    assert not optimizer.state


@pytest.mark.parametrize(
    "loss, message", [(math.nan, "nonfinite loss"), (1000.0, "perplexity is nonfinite")]
)
def test_invalid_validation_metrics_restore_mode(
    model: Transformer, loss: float, message: str
) -> None:
    batch = (torch.tensor([[1, 2]]), torch.tensor([[2, 3]]))
    model.register_forward_hook(lambda *_: (None, torch.tensor(loss)))
    with pytest.raises(FloatingPointError, match=message):
        evaluate(model, [batch], CPU)
    assert model.training


def test_empty_training_and_validation_loaders_raise(model: Transformer) -> None:
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
    with pytest.raises(
        ValueError, match="training loader yielded no batches at step 1"
    ):
        train(model, optimizer, [], [], TrainingConfig(max_steps=1), device=CPU)
    with pytest.raises(ValueError, match="validation loader yielded no target tokens"):
        evaluate(model, [], CPU)


@pytest.mark.parametrize(
    "field, value, error",
    [
        ("learning_rate", 0, ValueError),
        ("learning_rate", True, TypeError),
        ("weight_decay", -0.1, ValueError),
        ("weight_decay", math.nan, ValueError),
        ("betas", [0.9], ValueError),
        ("betas", (0.9, 1.0), ValueError),
        ("betas", (0.9, "0.99"), TypeError),
        ("epsilon", math.inf, ValueError),
        ("max_steps", 0, ValueError),
        ("max_steps", 2.0, TypeError),
        ("grad_clip_norm", -1.0, ValueError),
        ("eval_interval", 0, ValueError),
        ("log_interval", 0, ValueError),
        ("seed", -1, ValueError),
        ("seed", 2**64, ValueError),
        ("device", "gpu", ValueError),
    ],
)
def test_invalid_training_config(
    field: str, value: object, error: type[Exception]
) -> None:
    with pytest.raises(error, match=field):
        TrainingConfig(**{field: value})


def test_cpu_training_reproduces_seeded_runs(model: Transformer) -> None:
    """Compare losses and parameters with relative 1e-6 and absolute 1e-7 tolerance."""
    model_config = replace(model.config, dropout=0.1)
    initial_state = model.state_dict()
    data = DataConfig(context_length=4, batch_size=3, validation_ratio=0.25, seed=12)
    config = TrainingConfig(max_steps=8, eval_interval=3, seed=19, device="cpu")
    histories = []
    states = []

    for _ in range(2):
        candidate = Transformer(model_config)
        candidate.load_state_dict(initial_state)
        optimizer = torch.optim.AdamW(candidate.parameters(), lr=config.learning_rate)
        batches, validation = create_dataloaders(DOCUMENTS, data)
        torch.random.default_generator.manual_seed(config.seed)
        histories.append(
            train(candidate, optimizer, batches, validation, config, device=CPU)
        )
        states.append(candidate.state_dict())

    for first, second in zip(*histories, strict=True):
        assert first.step == second.step
        for name in (
            "train_loss",
            "validation_loss",
            "validation_perplexity",
            "gradient_norm",
        ):
            actual, expected = getattr(first, name), getattr(second, name)
            if expected is None:
                assert actual is None
            else:
                assert actual == pytest.approx(expected, rel=1e-6, abs=1e-7)
    for name in states[0]:
        torch.testing.assert_close(
            states[0][name], states[1][name], rtol=1e-6, atol=1e-7
        )


def test_tiny_cli_experiment_writes_measured_metrics(tmp_path: Path) -> None:
    config_path = tmp_path / "experiment.yaml"
    config_values = yaml.safe_load((ROOT / "configs" / "adamw_tiny.yaml").read_text())
    config_values["training"].update(max_steps=3, eval_interval=2, log_interval=3)
    config_path.write_text(yaml.safe_dump(config_values), encoding="utf-8")
    output_dir = tmp_path / "run"
    result = subprocess.run(
        [
            sys.executable,
            "scripts/train.py",
            "--config",
            str(config_path),
            "--output-dir",
            str(output_dir),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "step    3" in result.stdout

    metadata = json.loads((output_dir / "metadata.json").read_text())
    assert metadata["config"] == config_values
    assert metadata["optimizer"] == "AdamW"
    assert metadata["device"] == "cpu"

    rows = [
        json.loads(line)
        for line in (output_dir / "metrics.jsonl").read_text().splitlines()
    ]
    assert [row["step"] for row in rows] == [1, 2, 3]
    config = ExperimentConfig.from_yaml(config_path)
    torch.random.default_generator.manual_seed(config.training.seed)
    reference = Transformer(config.model)
    batches, _ = create_dataloaders(config.dataset.documents, config.data)
    with torch.inference_mode():
        _, first_loss = reference(*next(iter(batches)))
    assert first_loss is not None
    assert rows[0]["train_loss"] == pytest.approx(first_loss.item(), rel=1e-6)

    previous_elapsed = 0.0
    for row in rows:
        assert set(row) == {
            "step",
            "train_loss",
            "validation_loss",
            "validation_perplexity",
            "learning_rate",
            "gradient_norm",
            "elapsed_seconds",
        }
        assert math.isfinite(row["train_loss"]) and row["train_loss"] > 0
        assert math.isfinite(row["gradient_norm"]) and row["gradient_norm"] > 0
        assert row["learning_rate"] == config.training.learning_rate
        assert (
            math.isfinite(row["elapsed_seconds"])
            and row["elapsed_seconds"] > previous_elapsed
        )
        previous_elapsed = row["elapsed_seconds"]
        if row["step"] == 1:
            assert row["validation_loss"] is None
            assert row["validation_perplexity"] is None
        else:
            assert math.isfinite(row["validation_loss"]) and row["validation_loss"] > 0
            assert row["validation_perplexity"] == pytest.approx(
                math.exp(row["validation_loss"])
            )
