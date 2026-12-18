"""Language-model training utilities: seeding, schedules, evaluation and loop."""

from __future__ import annotations

import json
import math
import random
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from .checkpoints import save_checkpoint
from .config import TrainingConfig
from .model import GPTModel


def set_seed(seed: int) -> None:
    """Seed Python and PyTorch random number generators."""
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(requested: str = "auto") -> torch.device:
    """Resolve ``auto`` to the best available backend and validate explicit choices."""
    if requested == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is not available")
    if device.type == "mps" and not torch.backends.mps.is_available():
        raise ValueError("MPS was requested but is not available")
    return device


def get_lr(
    iter_num: int,
    learning_rate: float,
    warmup_iters: int,
    max_iters: int,
    min_lr: float = 1e-5,
) -> float:
    """Linear warm-up followed by cosine decay, using zero-based iteration indices."""
    if learning_rate <= 0:
        raise ValueError("learning_rate must be positive")
    if max_iters < 1:
        raise ValueError("max_iters must be at least 1")
    if warmup_iters < 0 or warmup_iters > max_iters:
        raise ValueError("warmup_iters must be between 0 and max_iters")
    if not 0 <= min_lr <= learning_rate:
        raise ValueError("min_lr must be between 0 and learning_rate")
    if iter_num < 0:
        raise ValueError("iter_num cannot be negative")
    if warmup_iters > 0 and iter_num < warmup_iters:
        return learning_rate * (iter_num + 1) / warmup_iters
    decay_total = max(1, max_iters - warmup_iters)
    progress = min(1.0, max(0.0, (iter_num - warmup_iters) / decay_total))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr + (learning_rate - min_lr) * cosine


@torch.no_grad()
def estimate_loss(
    model: GPTModel,
    data_loader: DataLoader,
    device: torch.device | str,
    max_batches: int | None = None,
) -> float:
    """Return mean cross-entropy over ``max_batches`` batches without changing model mode."""
    if max_batches is not None and max_batches < 1:
        raise ValueError("max_batches must be at least 1 or None")
    was_training = model.training
    model.eval()
    losses: list[float] = []
    try:
        for batch_index, (input_ids, target_ids) in enumerate(data_loader):
            if max_batches is not None and batch_index >= max_batches:
                break
            input_ids = input_ids.to(device)
            target_ids = target_ids.to(device)
            logits = model(input_ids)
            loss = nn.functional.cross_entropy(
                logits.reshape(-1, logits.size(-1)), target_ids.reshape(-1)
            )
            losses.append(float(loss.item()))
    finally:
        model.train(was_training)
    if not losses:
        raise ValueError("Data loader produced no batches")
    return sum(losses) / len(losses)


def train_language_model(
    model: GPTModel,
    train_loader: DataLoader,
    val_loader: DataLoader,
    config: TrainingConfig,
    device: torch.device | str,
    checkpoint_dir: str | Path,
    tokenizer_name: str,
    log_path: str | Path | None = None,
    show_progress: bool = True,
) -> dict[str, Any]:
    """Fine-tune a causal language model and save its best and latest checkpoints."""
    if len(train_loader) == 0 or len(val_loader) == 0:
        raise ValueError("Training and validation data loaders must not be empty")

    set_seed(config.seed)
    device = torch.device(device)
    model.to(device)
    checkpoint_dir = Path(checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    best_path = checkpoint_dir / "best_model.pt"
    last_path = checkpoint_dir / "last_model.pt"
    log_file = None
    if log_path is not None:
        log_path = Path(log_path)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_file = log_path.open("w", encoding="utf-8")

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )
    best_val_loss = float("inf")
    last_val_loss: float | None = None
    history: list[dict[str, Any]] = []
    train_iter = iter(train_loader)
    start_time = time.perf_counter()

    def checkpoint_payload(step: int, val_loss: float | None) -> dict[str, Any]:
        return {
            "format_version": 1,
            "model_type": "gpt_language_model",
            "model_config": model.config.to_dict(),
            "model_state_dict": model.state_dict(),
            "training_config": asdict(config),
            "tokenizer": tokenizer_name,
            "step": step,
            "val_loss": val_loss,
        }

    progress = tqdm(total=config.max_iters, desc="Training LM", disable=not show_progress)
    model.train()
    try:
        for step_index in range(config.max_iters):
            try:
                input_ids, target_ids = next(train_iter)
            except StopIteration:
                train_iter = iter(train_loader)
                try:
                    input_ids, target_ids = next(train_iter)
                except StopIteration as exc:
                    raise RuntimeError("Training data loader is empty") from exc

            input_ids = input_ids.to(device)
            target_ids = target_ids.to(device)
            learning_rate = get_lr(
                step_index,
                config.learning_rate,
                config.warmup_iters,
                config.max_iters,
                config.min_lr,
            )
            for group in optimizer.param_groups:
                group["lr"] = learning_rate
            optimizer.zero_grad(set_to_none=True)

            logits = model(input_ids)
            loss = nn.functional.cross_entropy(
                logits.reshape(-1, logits.size(-1)), target_ids.reshape(-1)
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
            optimizer.step()

            step = step_index + 1
            progress.set_postfix({"loss": f"{loss.item():.4f}", "lr": f"{learning_rate:.2e}"})
            progress.update(1)

            if step % config.eval_interval == 0 or step == config.max_iters:
                train_loss = estimate_loss(model, train_loader, device, config.eval_iters)
                val_loss = estimate_loss(model, val_loader, device, config.eval_iters)
                last_val_loss = val_loss
                record = {
                    "step": step,
                    "elapsed_seconds": round(time.perf_counter() - start_time, 3),
                    "learning_rate": learning_rate,
                    "train_batch_loss": float(loss.item()),
                    "train_loss": train_loss,
                    "val_loss": val_loss,
                }
                history.append(record)
                progress.set_postfix(
                    {
                        "loss": f"{train_loss:.4f}",
                        "val_loss": f"{val_loss:.4f}",
                        "lr": f"{learning_rate:.2e}",
                    }
                )
                if log_file is not None:
                    log_file.write(json.dumps(record, ensure_ascii=False) + "\n")
                    log_file.flush()
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    save_checkpoint(best_path, checkpoint_payload(step, val_loss))

        save_checkpoint(last_path, checkpoint_payload(config.max_iters, last_val_loss))
    finally:
        progress.close()
        if log_file is not None:
            log_file.close()

    return {
        "best_checkpoint": str(best_path),
        "last_checkpoint": str(last_path),
        "best_val_loss": best_val_loss,
        "steps": config.max_iters,
        "history": history,
    }
