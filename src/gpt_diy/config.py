"""Validated configuration objects used by the model and training loops."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class ModelConfig:
    """Architecture hyperparameters for :class:`gpt_diy.model.GPTModel`."""

    vocab_size: int = 50257
    emb_dim: int = 256
    context_length: int = 128
    drop_rate: float = 0.1
    n_layers: int = 4
    n_heads: int = 4
    qkv_bias: bool = True

    def __post_init__(self) -> None:
        if self.vocab_size < 1:
            raise ValueError("vocab_size must be at least 1")
        if self.emb_dim < 1:
            raise ValueError("emb_dim must be at least 1")
        if self.context_length < 1:
            raise ValueError("context_length must be at least 1")
        if not 0.0 <= self.drop_rate <= 1.0:
            raise ValueError("drop_rate must be between 0 and 1")
        if self.n_layers < 1:
            raise ValueError("n_layers must be at least 1")
        if self.n_heads < 1:
            raise ValueError("n_heads must be at least 1")
        if self.emb_dim % self.n_heads != 0:
            raise ValueError("emb_dim must be divisible by n_heads")
        if not isinstance(self.qkv_bias, bool):
            raise TypeError("qkv_bias must be a bool")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, values: Mapping[str, Any]) -> "ModelConfig":
        if not isinstance(values, Mapping):
            raise TypeError("model_config must be a mapping")
        allowed = set(cls.__dataclass_fields__)
        unknown = sorted(set(values) - allowed)
        if unknown:
            raise ValueError(f"Unknown model_config keys: {unknown}")
        return cls(**dict(values))


@dataclass(frozen=True)
class TrainingConfig:
    """Hyperparameters for causal language-model training."""

    batch_size: int = 8
    max_iters: int = 3000
    learning_rate: float = 3e-4
    min_lr: float = 1e-5
    weight_decay: float = 0.1
    grad_clip: float = 1.0
    warmup_iters: int = 200
    eval_interval: int = 250
    eval_iters: int = 20
    seed: int = 42

    def __post_init__(self) -> None:
        if self.batch_size < 1:
            raise ValueError("batch_size must be at least 1")
        if self.max_iters < 1:
            raise ValueError("max_iters must be at least 1")
        if self.learning_rate <= 0:
            raise ValueError("learning_rate must be positive")
        if not 0 <= self.min_lr <= self.learning_rate:
            raise ValueError("min_lr must be between 0 and learning_rate")
        if self.weight_decay < 0:
            raise ValueError("weight_decay cannot be negative")
        if self.grad_clip <= 0:
            raise ValueError("grad_clip must be positive")
        if not 0 <= self.warmup_iters <= self.max_iters:
            raise ValueError("warmup_iters must be between 0 and max_iters")
        if self.eval_interval < 1:
            raise ValueError("eval_interval must be at least 1")
        if self.eval_iters < 1:
            raise ValueError("eval_iters must be at least 1")
        if self.seed < 0:
            raise ValueError("seed cannot be negative")


@dataclass(frozen=True)
class ClassifierConfig:
    """Hyperparameters for binary classifier fine-tuning."""

    batch_size: int = 32
    epochs: int = 15
    learning_rate: float = 2e-4
    weight_decay: float = 0.01
    warmup_steps: int = 50
    early_stop_patience: int = 4
    grad_clip: float = 1.0
    seed: int = 42

    def __post_init__(self) -> None:
        if self.batch_size < 1:
            raise ValueError("batch_size must be at least 1")
        if self.epochs < 1:
            raise ValueError("epochs must be at least 1")
        if self.learning_rate <= 0:
            raise ValueError("learning_rate must be positive")
        if self.weight_decay < 0:
            raise ValueError("weight_decay cannot be negative")
        if self.warmup_steps < 0:
            raise ValueError("warmup_steps cannot be negative")
        if self.early_stop_patience < 0:
            raise ValueError("early_stop_patience cannot be negative")
        if self.grad_clip <= 0:
            raise ValueError("grad_clip must be positive")
        if self.seed < 0:
            raise ValueError("seed cannot be negative")
