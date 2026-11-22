"""CPU tests for the decoder-only transformer and its language-modeling loss."""

from collections.abc import Iterator

import pytest
import torch
import torch.nn.functional as F

from reprocore.models.transformer import Transformer, TransformerConfig


@pytest.fixture
def config() -> TransformerConfig:
    """Keep the forward and optimization checks small."""
    return TransformerConfig(
        vocab_size=17, context_length=8, n_layers=2, d_model=16, n_heads=4
    )


@pytest.fixture(autouse=True)
def seed_cpu() -> Iterator[None]:
    """Give each test a repeatable CPU seed and restore the caller's RNG state."""
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(0)
        yield


@pytest.mark.parametrize("batch_size, sequence_length", [(1, 1), (2, 8)])
def test_output_shapes(
    config: TransformerConfig, batch_size: int, sequence_length: int
) -> None:
    """Check logits at single-token and full-context sequence lengths."""
    model = Transformer(config)
    tokens = torch.randint(config.vocab_size, (batch_size, sequence_length))

    logits, loss = model(tokens)

    assert logits.shape == (batch_size, sequence_length, config.vocab_size)
    assert loss is None


def test_forward_loss_and_gradients_are_finite(config: TransformerConfig) -> None:
    """Check next-token cross-entropy and gradient flow to every parameter."""
    model = Transformer(config)
    sequence = torch.randint(config.vocab_size, (2, 7))
    tokens, targets = sequence[:, :-1], sequence[:, 1:]

    logits, loss = model(tokens, targets)

    assert torch.isfinite(logits).all()
    assert loss is not None and loss.ndim == 0 and torch.isfinite(loss)
    torch.testing.assert_close(loss, F.cross_entropy(logits.transpose(1, 2), targets))

    loss.backward()

    for name, parameter in model.named_parameters():
        assert parameter.grad is not None, name
        assert torch.isfinite(parameter.grad).all(), name


def test_future_tokens_do_not_affect_earlier_logits(config: TransformerConfig) -> None:
    """With dropout disabled, changing a suffix must leave prefix logits fixed."""
    model = Transformer(config)
    tokens = torch.randint(config.vocab_size, (2, config.context_length))
    prefix_length = 4
    changed = tokens.clone()
    changed[:, prefix_length:] = (changed[:, prefix_length:] + 1) % config.vocab_size

    with torch.inference_mode():
        logits, _ = model(tokens)
        changed_logits, _ = model(changed)

    torch.testing.assert_close(
        logits[:, :prefix_length], changed_logits[:, :prefix_length]
    )
    assert not torch.allclose(
        logits[:, prefix_length:], changed_logits[:, prefix_length:]
    )


@pytest.mark.parametrize(
    "overrides, message",
    [
        ({"vocab_size": 0}, "vocab_size"),
        ({"context_length": -1}, "context_length"),
        ({"n_layers": 0}, "n_layers"),
        ({"n_heads": 0}, "n_heads"),
        ({"d_model": 10, "n_heads": 3}, "divisible"),
        ({"mlp_ratio": 0}, "mlp_ratio"),
        ({"dropout": -0.1}, "dropout"),
        ({"dropout": 1.0}, "dropout"),
        ({"dropout": float("nan")}, "dropout"),
    ],
)
def test_invalid_config_values(overrides: dict[str, object], message: str) -> None:
    """Reject out-of-range settings and incompatible head dimensions."""
    with pytest.raises(ValueError, match=message):
        TransformerConfig(**overrides)


@pytest.mark.parametrize(
    "field, value",
    [("d_model", True), ("mlp_ratio", 2.5), ("dropout", "0.1"), ("tie_weights", "yes")],
)
def test_invalid_config_types(field: str, value: object) -> None:
    """Reject values of the wrong type before creating the model."""
    with pytest.raises(TypeError, match=field):
        TransformerConfig(**{field: value})


def test_repeated_batch_loss_decreases(config: TransformerConfig) -> None:
    """Fit a batch of two short sequences in a few optimizer steps."""
    model = Transformer(config)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
    sequence = torch.tensor([[1, 2, 3, 4, 5], [6, 7, 8, 9, 10]])
    tokens, targets = sequence[:, :-1], sequence[:, 1:]

    def batch_loss() -> torch.Tensor:
        """Return the scalar loss for the fixed batch."""
        _, loss = model(tokens, targets)
        assert loss is not None
        return loss

    with torch.no_grad():
        initial_loss = batch_loss().item()

    for _ in range(16):
        optimizer.zero_grad(set_to_none=True)
        batch_loss().backward()
        optimizer.step()

    with torch.no_grad():
        final_loss = batch_loss().item()
    assert final_loss < initial_loss * 0.5


@pytest.mark.parametrize(
    "tie_weights, expected_count", [(True, 957_184), (False, 1_088_256)]
)
def test_parameter_count_and_cpu(tie_weights: bool, expected_count: int) -> None:
    """Count unique parameters and run a CPU forward pass in both modes."""
    model = Transformer(TransformerConfig(tie_weights=tie_weights)).to("cpu")

    assert (model.token_embedding.weight is model.lm_head.weight) == tie_weights
    assert all(parameter.device.type == "cpu" for parameter in model.parameters())
    assert sum(parameter.numel() for parameter in model.parameters()) == expected_count

    with torch.inference_mode():
        logits, _ = model(torch.tensor([[1, 2, 3]], device="cpu"))
    assert logits.device.type == "cpu"
