"""A decoder-only language model with individually accessible projections."""

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn


@dataclass(frozen=True)
class TransformerConfig:
    """Dimensions and regularization for a decoder-only language model."""

    vocab_size: int = 1024
    context_length: int = 256
    n_layers: int = 4
    d_model: int = 128
    n_heads: int = 4
    mlp_ratio: int = 4
    dropout: float = 0.0
    tie_weights: bool = True

    def __post_init__(self) -> None:
        """Reject invalid dimensions and options before allocating parameters."""
        for name in (
            "vocab_size",
            "context_length",
            "n_layers",
            "d_model",
            "n_heads",
            "mlp_ratio",
        ):
            value = getattr(self, name)
            if type(value) is not int:
                raise TypeError(f"{name} must be an integer")
            if value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if self.d_model % self.n_heads:
            raise ValueError("d_model must be divisible by n_heads")
        if type(self.dropout) not in (int, float):
            raise TypeError("dropout must be a number")
        if not 0 <= self.dropout < 1:
            raise ValueError("dropout must be in [0, 1)")
        if not isinstance(self.tie_weights, bool):
            raise TypeError("tie_weights must be a boolean")


class CausalSelfAttention(nn.Module):
    """Multi-head self-attention with independent query, key, and value weights."""

    def __init__(self, config: TransformerConfig) -> None:
        super().__init__()
        self.n_heads = config.n_heads
        self.head_dim = config.d_model // config.n_heads
        self.dropout = config.dropout
        self.q_proj = nn.Linear(config.d_model, config.d_model)
        self.k_proj = nn.Linear(config.d_model, config.d_model)
        self.v_proj = nn.Linear(config.d_model, config.d_model)
        self.out_proj = nn.Linear(config.d_model, config.d_model)

    def _split_heads(self, x: Tensor) -> Tensor:
        """Move the head dimension before the sequence dimension."""
        return x.unflatten(-1, (self.n_heads, self.head_dim)).transpose(1, 2)

    def forward(self, x: Tensor) -> Tensor:
        """Attend to each token's current position and its preceding positions."""
        query = self._split_heads(self.q_proj(x))
        key = self._split_heads(self.k_proj(x))
        value = self._split_heads(self.v_proj(x))
        attended = F.scaled_dot_product_attention(
            query,
            key,
            value,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=True,
        )
        return self.out_proj(attended.transpose(1, 2).flatten(2))


class MLP(nn.Module):
    """Position-wise feedforward network with GELU and two projections."""

    def __init__(self, config: TransformerConfig) -> None:
        super().__init__()
        hidden_dim = config.d_model * config.mlp_ratio
        self.up_proj = nn.Linear(config.d_model, hidden_dim)
        self.down_proj = nn.Linear(hidden_dim, config.d_model)

    def forward(self, x: Tensor) -> Tensor:
        """Expand, activate, and project back to the model width."""
        return self.down_proj(F.gelu(self.up_proj(x)))


class TransformerBlock(nn.Module):
    """Pre-norm attention and feedforward sublayers with residual connections."""

    def __init__(self, config: TransformerConfig) -> None:
        super().__init__()
        self.attn_norm = nn.LayerNorm(config.d_model)
        self.attn = CausalSelfAttention(config)
        self.mlp_norm = nn.LayerNorm(config.d_model)
        self.mlp = MLP(config)
        self.residual_dropout = nn.Dropout(config.dropout)

    def forward(self, x: Tensor) -> Tensor:
        """Apply the attention and MLP residual updates in order."""
        x = x + self.residual_dropout(self.attn(self.attn_norm(x)))
        return x + self.residual_dropout(self.mlp(self.mlp_norm(x)))


class Transformer(nn.Module):
    """Predict next-token logits with a stack of causal decoder blocks."""

    def __init__(self, config: TransformerConfig) -> None:
        super().__init__()
        self.config = config
        self.token_embedding = nn.Embedding(config.vocab_size, config.d_model)
        self.position_embedding = nn.Embedding(config.context_length, config.d_model)
        self.embedding_dropout = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList(
            TransformerBlock(config) for _ in range(config.n_layers)
        )
        self.final_norm = nn.LayerNorm(config.d_model)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)

        self.apply(self._init_weights)
        if config.tie_weights:
            self.lm_head.weight = self.token_embedding.weight

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        """Use the same small initial scale for embeddings and linear weights."""
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, std=0.02)
        if isinstance(module, nn.Linear) and module.bias is not None:
            nn.init.zeros_(module.bias)

    def forward(
        self, input_ids: Tensor, targets: Tensor | None = None
    ) -> tuple[Tensor, Tensor | None]:
        """Return ``(logits, loss)`` with logits of shape ``[batch, seq, vocab]``.

        ``input_ids`` has shape ``[batch, seq]``. If supplied, ``targets`` must
        have the same shape and contain the desired next-token ID at each input
        position. The caller shifts the targets by one token. Without targets,
        the loss is ``None``.
        """
        if input_ids.ndim != 2 or input_ids.numel() == 0:
            raise ValueError("input_ids must have nonempty shape [batch, sequence]")
        sequence_length = input_ids.size(1)
        if sequence_length > self.config.context_length:
            raise ValueError("sequence length must not exceed context_length")
        if targets is not None and targets.shape != input_ids.shape:
            raise ValueError("targets must have the same shape as input_ids")

        positions = torch.arange(sequence_length, device=input_ids.device)
        x = self.embedding_dropout(
            self.token_embedding(input_ids) + self.position_embedding(positions)
        )
        for block in self.blocks:
            x = block(x)
        logits = self.lm_head(self.final_norm(x))

        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.flatten(0, 1), targets.reshape(-1))
        return logits, loss
