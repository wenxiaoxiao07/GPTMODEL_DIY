"""Autoregressive sampling for a trained language model."""

from __future__ import annotations

import torch

from .model import GPTModel


@torch.no_grad()
def generate(
    model: GPTModel,
    idx: torch.Tensor,
    max_new_tokens: int = 50,
    context_size: int | None = None,
    temperature: float = 1.0,
    top_k: int | None = None,
) -> torch.Tensor:
    """Extend a ``(batch, tokens)`` prompt by ``max_new_tokens`` token IDs."""
    if max_new_tokens < 0:
        raise ValueError("max_new_tokens must be zero or positive")
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    if top_k is not None and top_k < 1:
        raise ValueError("top_k must be at least 1 or None")
    if context_size is None:
        context_size = model.config.context_length
    if not 1 <= context_size <= model.config.context_length:
        raise ValueError(f"context_size must be between 1 and {model.config.context_length}")
    if idx.ndim != 2 or idx.numel() == 0:
        raise ValueError("idx must be a non-empty (batch, tokens) tensor")

    was_training = model.training
    model.eval()
    try:
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -context_size:]
            logits = model(idx_cond)[:, -1, :] / temperature
            if top_k is not None:
                k = min(top_k, logits.size(-1))
                top_values, _ = torch.topk(logits, k)
                minimum = top_values[:, [-1]]
                logits = logits.masked_fill(logits < minimum, float("-inf"))
            probabilities = torch.softmax(logits, dim=-1)
            next_token = torch.multinomial(probabilities, num_samples=1)
            idx = torch.cat((idx, next_token), dim=1)
    finally:
        model.train(was_training)
    return idx
