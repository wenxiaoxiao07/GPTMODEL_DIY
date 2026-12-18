"""Checkpoint persistence with clear validation errors."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch import nn

from .config import ModelConfig
from .model import GPTModel


def save_checkpoint(path: str | Path, payload: dict[str, Any]) -> None:
    """Write ``payload`` and atomically replace any previous file at ``path``."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.tmp")
    try:
        torch.save(payload, temporary)
        temporary.replace(path)
    finally:
        if temporary.exists():
            temporary.unlink()


def load_checkpoint(path: str | Path, map_location: str | torch.device = "cpu") -> dict[str, Any]:
    """Load a checkpoint dictionary without executing arbitrary pickle code."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    try:
        checkpoint = torch.load(path, map_location=map_location, weights_only=True)
    except Exception as exc:  # torch raises several backend-specific exception types
        raise ValueError(f"Could not load a valid checkpoint from {path}: {exc}") from exc
    if not isinstance(checkpoint, dict) or "model_state_dict" not in checkpoint:
        raise ValueError(f"{path} is not a model checkpoint dictionary")
    return checkpoint


def load_language_model_checkpoint(
    checkpoint_path: str | Path, device: str | torch.device = "cpu"
) -> tuple[GPTModel, ModelConfig, dict[str, Any]]:
    """Restore a language model, including legacy checkpoints without a model type."""
    payload = load_checkpoint(checkpoint_path, map_location=device)
    model_type = payload.get("model_type")
    if model_type not in (None, "gpt_language_model"):
        raise ValueError(
            f"{checkpoint_path} is not a language-model checkpoint (model_type={model_type!r})"
        )
    try:
        if "model_config" in payload:
            model_config = ModelConfig.from_dict(payload["model_config"])
        else:
            model_config = ModelConfig()
        model = GPTModel(model_config)
        model.load_state_dict(payload["model_state_dict"], strict=True)
    except (TypeError, ValueError, RuntimeError) as exc:
        raise ValueError(f"{checkpoint_path} is incompatible with its model_config: {exc}") from exc
    model.to(device)
    model.eval()
    return model, model_config, payload


def load_binary_classifier_checkpoint(
    checkpoint_path: str | Path, device: str | torch.device = "cpu"
) -> tuple[GPTModel, ModelConfig, float, dict[str, Any]]:
    """Restore a binary classifier. Legacy checkpoints use default architecture settings."""
    payload = load_checkpoint(checkpoint_path, map_location=device)
    model_type = payload.get("model_type")
    if model_type not in (None, "gpt_binary_classifier"):
        raise ValueError(
            f"{checkpoint_path} is not a binary-classifier checkpoint (model_type={model_type!r})"
        )
    try:
        if "model_config" in payload:
            model_config = ModelConfig.from_dict(payload["model_config"])
        else:
            model_config = ModelConfig()
        state_dict = payload["model_state_dict"]
        if not isinstance(state_dict, dict):
            raise TypeError("model_state_dict must be a dictionary")
        head_weight = state_dict.get("out_head.weight")
        if (
            model_type is None
            and head_weight is not None
            and tuple(head_weight.shape)[0] == model_config.vocab_size
        ):
            raise ValueError(
                "this looks like a language-model checkpoint; fine-tune a classifier first"
            )
        model = GPTModel(model_config)
        if model.out_head.out_features != 1:
            model.out_head = nn.Linear(model_config.emb_dim, 1)
        model.load_state_dict(state_dict, strict=True)
        threshold = float(payload.get("threshold", 0.5))
    except (TypeError, ValueError, RuntimeError) as exc:
        raise ValueError(
            f"{checkpoint_path} is not a compatible classifier checkpoint: {exc}"
        ) from exc
    if not 0.0 <= threshold <= 1.0:
        raise ValueError(f"{checkpoint_path} contains an invalid threshold: {threshold}")
    model.to(device)
    model.eval()
    return model, model_config, threshold, payload
