"""A small, GPT-style decoder-only Transformer implemented from scratch."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import torch
from torch import nn

from .config import ModelConfig


def _as_model_config(config: ModelConfig | Mapping[str, Any]) -> ModelConfig:
    if isinstance(config, ModelConfig):
        return config
    if isinstance(config, Mapping):
        return ModelConfig.from_dict(config)
    raise TypeError("config must be a ModelConfig or a mapping")


class MultiHeadAttention(nn.Module):
    """Causal multi-head self-attention."""

    def __init__(
        self,
        d_in: int,
        d_out: int,
        context_length: int,
        dropout: float,
        num_heads: int,
        qkv_bias: bool = False,
    ) -> None:
        super().__init__()
        if d_in < 1 or d_out < 1 or context_length < 1 or num_heads < 1:
            raise ValueError("d_in, d_out, context_length and num_heads must be positive")
        if d_out % num_heads != 0:
            raise ValueError("d_out must be divisible by num_heads")

        self.d_out = d_out
        self.num_heads = num_heads
        self.head_dim = d_out // num_heads
        self.context_length = context_length

        self.W_query = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_key = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_value = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.out_proj = nn.Linear(d_out, d_out)
        self.dropout = nn.Dropout(dropout)
        # Keep the buffer persistent so checkpoints made by earlier versions still load.
        self.register_buffer(
            "mask",
            torch.triu(
                torch.ones(context_length, context_length, dtype=torch.bool),
                diagonal=1,
            ),
        )

    def forward(
        self,
        x: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if x.ndim != 3:
            raise ValueError(f"Expected a 3-D input, got shape {tuple(x.shape)}")
        batch_size, num_tokens, _ = x.shape
        if not 1 <= num_tokens <= self.context_length:
            raise ValueError(
                f"Sequence length must be between 1 and {self.context_length}, got {num_tokens}"
            )
        if attention_mask is not None and attention_mask.shape != (batch_size, num_tokens):
            raise ValueError(
                "attention_mask must have shape "
                f"({batch_size}, {num_tokens}), got {tuple(attention_mask.shape)}"
            )

        keys = self.W_key(x)
        queries = self.W_query(x)
        values = self.W_value(x)

        keys = keys.view(batch_size, num_tokens, self.num_heads, self.head_dim)
        queries = queries.view(batch_size, num_tokens, self.num_heads, self.head_dim)
        values = values.view(batch_size, num_tokens, self.num_heads, self.head_dim)

        keys = keys.transpose(1, 2)
        queries = queries.transpose(1, 2)
        values = values.transpose(1, 2)

        attn_scores = queries @ keys.transpose(2, 3)
        causal_mask = self.mask[:num_tokens, :num_tokens]

        if attention_mask is not None:
            valid_keys = attention_mask.to(device=x.device, dtype=torch.bool)[:, None, None, :]
            key_padding_mask = ~valid_keys
            # A fully masked query row would make softmax produce NaNs. Let padding queries
            # attend to themselves; they are ignored by real queries because their keys stay
            # masked there.
            diagonal = torch.eye(num_tokens, dtype=torch.bool, device=x.device)[None, None, :, :]
            key_padding_mask = key_padding_mask & ~diagonal
            attn_mask = causal_mask | key_padding_mask
        else:
            attn_mask = causal_mask

        attn_scores = attn_scores.masked_fill(attn_mask, float("-inf"))
        attn_weights = torch.softmax(attn_scores / math.sqrt(self.head_dim), dim=-1)
        attn_weights = self.dropout(attn_weights)

        context_vec = (attn_weights @ values).transpose(1, 2)
        context_vec = context_vec.contiguous().view(batch_size, num_tokens, self.d_out)
        return self.out_proj(context_vec)


class FeedForwardNetwork(nn.Module):
    """Position-wise MLP used inside each Transformer block."""

    def __init__(self, config: ModelConfig | Mapping[str, Any]) -> None:
        super().__init__()
        config = _as_model_config(config)
        hidden_dim = 4 * config.emb_dim
        self.layers = nn.Sequential(
            nn.Linear(config.emb_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(config.drop_rate),
            nn.Linear(hidden_dim, config.emb_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


class TransformerBlock(nn.Module):
    """Pre-normalized Transformer block with residual connections."""

    def __init__(self, config: ModelConfig | Mapping[str, Any]) -> None:
        super().__init__()
        config = _as_model_config(config)
        self.att = MultiHeadAttention(
            d_in=config.emb_dim,
            d_out=config.emb_dim,
            context_length=config.context_length,
            dropout=config.drop_rate,
            num_heads=config.n_heads,
            qkv_bias=config.qkv_bias,
        )
        self.ffn = FeedForwardNetwork(config)
        self.layer_norm1 = nn.LayerNorm(config.emb_dim)
        self.layer_norm2 = nn.LayerNorm(config.emb_dim)
        self.drop_out = nn.Dropout(config.drop_rate)

    def forward(
        self,
        x: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        shortcut = x
        x = self.layer_norm1(x)
        x = self.att(x, attention_mask=attention_mask)
        x = self.drop_out(x)
        x = x + shortcut

        shortcut = x
        x = self.layer_norm2(x)
        x = self.ffn(x)
        x = self.drop_out(x)
        return x + shortcut


class GPTModel(nn.Module):
    """GPT-style decoder-only language model.

    Args:
        config: A :class:`ModelConfig` or a mapping with the same keys. Mappings are
            accepted for compatibility with checkpoints from earlier versions.
    """

    def __init__(self, config: ModelConfig | Mapping[str, Any]) -> None:
        super().__init__()
        config = _as_model_config(config)
        self.config = config
        self.tok_embedding = nn.Embedding(config.vocab_size, config.emb_dim)
        self.pos_embedding = nn.Embedding(config.context_length, config.emb_dim)
        self.dropout = nn.Dropout(config.drop_rate)
        self.trf_layers = nn.Sequential(*[TransformerBlock(config) for _ in range(config.n_layers)])
        self.final_norm = nn.LayerNorm(config.emb_dim)
        self.out_head = nn.Linear(config.emb_dim, config.vocab_size, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if x.ndim != 2:
            raise ValueError(
                f"Expected token ids with shape (batch, seq_len), got {tuple(x.shape)}"
            )
        _, seq_len = x.shape
        if not 1 <= seq_len <= self.config.context_length:
            raise ValueError(
                f"Sequence length must be between 1 and {self.config.context_length}, got {seq_len}"
            )

        token_embeds = self.tok_embedding(x)
        positions = torch.arange(seq_len, device=x.device)
        pos_embeds = self.pos_embedding(positions)
        x = self.dropout(token_embeds + pos_embeds)
        for block in self.trf_layers:
            x = block(x, attention_mask=attention_mask)
        x = self.final_norm(x)
        return self.out_head(x)
