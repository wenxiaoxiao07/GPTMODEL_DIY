"""Binary sentiment classifier: partial fine-tuning, metrics and prediction."""

from __future__ import annotations

import json
import math
import time
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.utils.data import DataLoader, WeightedRandomSampler

from .checkpoints import save_checkpoint
from .config import ClassifierConfig
from .model import GPTModel
from .training import set_seed


def _normalise_predictions(probs: Any, labels: Any) -> tuple[torch.Tensor, torch.Tensor]:
    probabilities = torch.as_tensor(probs)
    targets = torch.as_tensor(labels)
    if probabilities.requires_grad:
        probabilities = probabilities.detach()
    probabilities = probabilities.to(device="cpu", dtype=torch.float64)
    targets = targets.to(device="cpu", dtype=torch.long)
    if probabilities.ndim != 1 or targets.ndim != 1:
        raise ValueError("probabilities and labels must be one-dimensional")
    if probabilities.numel() == 0:
        raise ValueError("probabilities and labels must not be empty")
    if probabilities.numel() != targets.numel():
        raise ValueError("probabilities and labels must have the same length")
    if not torch.isfinite(probabilities).all():
        raise ValueError("probabilities must be finite")
    if ((probabilities < 0.0) | (probabilities > 1.0)).any():
        raise ValueError("probabilities must be between 0 and 1")
    if not ((targets == 0) | (targets == 1)).all():
        raise ValueError("labels must contain only 0 and 1")
    return probabilities, targets


def _validate_threshold(threshold: float) -> float:
    threshold = float(threshold)
    if not math.isfinite(threshold):
        raise ValueError("threshold must be finite")
    return threshold


def binary_metrics_from_probs(
    probs: Sequence[float] | torch.Tensor,
    labels: Sequence[int] | torch.Tensor,
    threshold: float = 0.5,
) -> dict[str, float | int]:
    """Compute accuracy, precision, recall, F1 and confusion counts at a threshold."""
    probabilities, targets = _normalise_predictions(probs, labels)
    threshold = _validate_threshold(threshold)
    predictions = (probabilities >= threshold).long()
    tp = int(((predictions == 1) & (targets == 1)).sum().item())
    tn = int(((predictions == 0) & (targets == 0)).sum().item())
    fp = int(((predictions == 1) & (targets == 0)).sum().item())
    fn = int(((predictions == 0) & (targets == 1)).sum().item())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    accuracy = (tp + tn) / (tp + tn + fp + fn)
    return {
        "acc": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
    }


def roc_auc_score(
    probs: Sequence[float] | torch.Tensor,
    labels: Sequence[int] | torch.Tensor,
) -> float:
    """Compute ROC AUC with average ranks for tied scores."""
    probabilities, targets = _normalise_predictions(probs, labels)
    positives = int(targets.sum().item())
    negatives = targets.numel() - positives
    if positives == 0 or negatives == 0:
        raise ValueError("ROC AUC is undefined when only one class is present")
    order = torch.argsort(probabilities, stable=True)
    sorted_probs = probabilities[order]
    ranks = torch.empty(probabilities.numel(), dtype=torch.float64)
    start = 0
    total = probabilities.numel()
    while start < total:
        end = start + 1
        while end < total and sorted_probs[end] == sorted_probs[start]:
            end += 1
        average_rank = (start + 1 + end) / 2.0
        ranks[order[start:end]] = average_rank
        start = end
    rank_sum = float(ranks[targets == 1].sum().item())
    return (rank_sum - positives * (positives + 1) / 2.0) / (positives * negatives)


def search_best_threshold(
    probs: Sequence[float] | torch.Tensor,
    labels: Sequence[int] | torch.Tensor,
    thresholds: Sequence[float] | None = None,
) -> tuple[float, float]:
    """Search thresholds, maximising F1; ties go to the one closest to 0.5."""
    probabilities, targets = _normalise_predictions(probs, labels)
    candidates = (
        [0.1 + 0.01 * index for index in range(81)] if thresholds is None else list(thresholds)
    )
    if not candidates:
        raise ValueError("thresholds must not be empty")
    best_threshold: float | None = None
    best_f1 = -1.0
    best_distance = float("inf")
    for raw_threshold in candidates:
        threshold = _validate_threshold(raw_threshold)
        metrics = binary_metrics_from_probs(probabilities, targets, threshold)
        f1 = float(metrics["f1"])
        distance = abs(threshold - 0.5)
        if best_threshold is None or f1 > best_f1 or (f1 == best_f1 and distance < best_distance):
            best_threshold = threshold
            best_f1 = f1
            best_distance = distance
    assert best_threshold is not None
    return best_threshold, best_f1


def build_weighted_sampler(labels: Sequence[int]) -> tuple[torch.Tensor, WeightedRandomSampler]:
    """Create positive-class loss weight and an inverse-frequency batch sampler."""
    labels_list = [int(label) for label in labels]
    if not labels_list:
        raise ValueError("labels must not be empty")
    if any(label not in (0, 1) for label in labels_list):
        raise ValueError("labels must contain only 0 and 1")
    positives = sum(labels_list)
    negatives = len(labels_list) - positives
    if positives == 0 or negatives == 0:
        raise ValueError("Training labels must contain both classes 0 and 1")
    positive_weight = torch.tensor(negatives / positives, dtype=torch.float32)
    counts = [negatives, positives]
    sample_weights = torch.tensor(
        [1.0 / counts[label] for label in labels_list], dtype=torch.float64
    )
    sampler = WeightedRandomSampler(sample_weights, num_samples=len(labels_list), replacement=True)
    return positive_weight, sampler


def configure_trainable_parameters(model: GPTModel) -> list[nn.Parameter]:
    """Freeze the backbone and expose only the final block, final norm and task head."""
    if model.out_head.out_features != 1:
        raise ValueError("The classification head must have exactly one output")
    for parameter in model.parameters():
        parameter.requires_grad = False
    for module in (model.trf_layers[-1], model.final_norm, model.out_head):
        for parameter in module.parameters():
            parameter.requires_grad = True
    return [parameter for parameter in model.parameters() if parameter.requires_grad]


@torch.no_grad()
def collect_logits_and_labels(
    model: GPTModel, data_loader: DataLoader, device: torch.device | str
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run the classifier over a loader and return last-token logits and float labels."""
    model.eval()
    all_logits: list[torch.Tensor] = []
    all_labels: list[torch.Tensor] = []
    for batch in data_loader:
        if len(batch) != 3:
            raise ValueError("Classifier batches must contain input_ids, attention_mask and labels")
        input_ids, attention_mask, labels = batch
        input_ids = input_ids.to(device)
        attention_mask = attention_mask.to(device)
        logits = model(input_ids, attention_mask=attention_mask)[:, -1, :].squeeze(-1)
        all_logits.append(logits)
        all_labels.append(labels.to(device=device, dtype=torch.float32))
    if not all_logits:
        raise ValueError("Data loader produced no batches")
    return torch.cat(all_logits), torch.cat(all_labels)


def evaluate_binary_classifier(
    model: GPTModel,
    data_loader: DataLoader,
    device: torch.device | str,
    criterion: nn.Module,
    threshold: float = 0.5,
) -> tuple[dict[str, float], torch.Tensor, torch.Tensor]:
    """Return loss/metrics, probabilities and integer labels for a data loader."""
    threshold = _validate_threshold(threshold)
    logits, labels = collect_logits_and_labels(model, data_loader, device)
    loss = float(criterion(logits, labels).item())
    probabilities = torch.sigmoid(logits).detach().cpu()
    label_ids = labels.detach().cpu().long()
    try:
        metrics: dict[str, Any] = dict(
            binary_metrics_from_probs(probabilities, label_ids, threshold)
        )
        metrics["auc"] = roc_auc_score(probabilities, label_ids)
    except ValueError as exc:
        raise ValueError(f"Cannot evaluate binary classification metrics: {exc}") from exc
    metrics["loss"] = loss
    return metrics, probabilities, label_ids


def train_binary_classifier(
    model: GPTModel,
    train_dataset: Any,
    val_dataset: Any,
    config: ClassifierConfig,
    device: torch.device | str,
    checkpoint_path: str | Path,
    tokenizer_name: str,
    test_dataset: Any | None = None,
    log_path: str | Path | None = None,
    show_progress: bool = True,
) -> dict[str, Any]:
    """Fine-tune the last Transformer block for binary classification.

    The validation set is used for threshold selection and checkpoint selection. The test
    set is only evaluated once, after the best checkpoint has been restored.
    """
    set_seed(config.seed)
    device = torch.device(device)
    model.to(device)
    for parameter in model.parameters():
        parameter.requires_grad = False
    if model.out_head.out_features == model.config.vocab_size and model.out_head.out_features != 1:
        # A language-model head cannot produce a binary logit; keep the shared backbone.
        model.out_head = nn.Linear(model.config.emb_dim, 1)
    trainable = configure_trainable_parameters(model)

    labels = list(train_dataset.labels)
    positive_weight, sampler = build_weighted_sampler(labels)
    positive_weight = positive_weight.to(device)
    train_loader = DataLoader(train_dataset, batch_size=config.batch_size, sampler=sampler)
    train_eval_loader = DataLoader(train_dataset, batch_size=config.batch_size, shuffle=False)
    val_loader = DataLoader(val_dataset, batch_size=config.batch_size, shuffle=False)
    test_loader = (
        DataLoader(test_dataset, batch_size=config.batch_size, shuffle=False)
        if test_dataset is not None
        else None
    )

    optimizer = torch.optim.AdamW(
        trainable, lr=config.learning_rate, weight_decay=config.weight_decay
    )
    criterion = nn.BCEWithLogitsLoss(pos_weight=positive_weight)
    total_steps = max(1, len(train_loader) * config.epochs)
    warmup_steps = min(config.warmup_steps, total_steps)

    def lr_lambda(current_step: int) -> float:
        if warmup_steps > 0 and current_step < warmup_steps:
            return float(current_step + 1) / float(warmup_steps)
        decay_steps = total_steps - warmup_steps
        if decay_steps <= 0:
            return 1.0
        progress = min(1.0, max(0.0, (current_step - warmup_steps) / float(decay_steps)))
        return max(0.0, 1.0 - progress)

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    checkpoint_path = Path(checkpoint_path)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    log_file = None
    if log_path is not None:
        log_path = Path(log_path)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_file = log_path.open("w", encoding="utf-8")

    best_f1 = -1.0
    best_threshold = 0.5
    best_epoch = 0
    best_val_metrics: dict[str, float] | None = None
    best_state_dict: dict[str, torch.Tensor] | None = None
    no_improvement = 0
    global_step = 0
    history: list[dict[str, Any]] = []
    start_time = time.perf_counter()

    def save_best(epoch: int, metrics: dict[str, float], threshold: float) -> None:
        payload = {
            "format_version": 1,
            "model_type": "gpt_binary_classifier",
            "model_config": model.config.to_dict(),
            "model_state_dict": model.state_dict(),
            "training_config": asdict(config),
            "tokenizer": tokenizer_name,
            "epoch": epoch,
            "threshold": threshold,
            "val_metrics": metrics,
        }
        save_checkpoint(checkpoint_path, payload)

    try:
        for epoch in range(1, config.epochs + 1):
            model.train()
            running_loss = 0.0
            batch_count = 0
            for input_ids, attention_mask, batch_labels in train_loader:
                input_ids = input_ids.to(device)
                attention_mask = attention_mask.to(device)
                batch_labels = batch_labels.to(device=device, dtype=torch.float32)
                optimizer.zero_grad(set_to_none=True)
                logits = model(input_ids, attention_mask=attention_mask)[:, -1, :].squeeze(-1)
                loss = criterion(logits, batch_labels)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(trainable, config.grad_clip)
                optimizer.step()
                scheduler.step()
                running_loss += float(loss.item())
                batch_count += 1
                global_step += 1

            val_metrics_at_default, val_probs, val_labels = evaluate_binary_classifier(
                model, val_loader, device, criterion, threshold=0.5
            )
            epoch_threshold, _ = search_best_threshold(val_probs, val_labels)
            epoch_val_metrics: dict[str, Any] = dict(
                binary_metrics_from_probs(val_probs, val_labels, epoch_threshold)
            )
            epoch_val_metrics["auc"] = val_metrics_at_default["auc"]
            epoch_val_metrics["loss"] = val_metrics_at_default["loss"]
            record = {
                "epoch": epoch,
                "global_step": global_step,
                "elapsed_seconds": round(time.perf_counter() - start_time, 3),
                "learning_rate": float(optimizer.param_groups[0]["lr"]),
                "train_loss": running_loss / max(batch_count, 1),
                "threshold": epoch_threshold,
                "val_loss": epoch_val_metrics["loss"],
                "val_acc": epoch_val_metrics["acc"],
                "val_precision": epoch_val_metrics["precision"],
                "val_recall": epoch_val_metrics["recall"],
                "val_f1": epoch_val_metrics["f1"],
                "val_auc": epoch_val_metrics["auc"],
            }
            history.append(record)
            improved = float(epoch_val_metrics["f1"]) > best_f1
            record["improved"] = improved
            if improved:
                best_f1 = float(epoch_val_metrics["f1"])
                best_threshold = epoch_threshold
                best_epoch = epoch
                best_val_metrics = dict(epoch_val_metrics)
                best_state_dict = {
                    name: tensor.detach().cpu().clone()
                    for name, tensor in model.state_dict().items()
                }
                save_best(epoch, dict(epoch_val_metrics), epoch_threshold)
                no_improvement = 0
            else:
                no_improvement += 1
            stopping = (
                config.early_stop_patience > 0 and no_improvement >= config.early_stop_patience
            )
            record["early_stop"] = stopping
            if log_file is not None:
                log_file.write(json.dumps(record, ensure_ascii=False) + "\n")
                log_file.flush()
            if show_progress:
                print(
                    f"Epoch {epoch:02d}/{config.epochs} | lr {record['learning_rate']:.2e} "
                    f"| train loss {record['train_loss']:.4f} | val loss {record['val_loss']:.4f} "
                    f"| acc {epoch_val_metrics['acc']:.3f} | F1 {epoch_val_metrics['f1']:.3f} "
                    f"| AUC {epoch_val_metrics['auc']:.3f} | threshold {epoch_threshold:.2f}"
                )
            if stopping:
                if show_progress:
                    print(
                        f"Early stopping at epoch {epoch} "
                        f"(no improvement for {no_improvement} epochs)."
                    )
                break
    finally:
        if log_file is not None:
            log_file.close()

    if best_state_dict is None or best_val_metrics is None:
        raise RuntimeError("Training finished without producing a checkpoint")
    model.load_state_dict(best_state_dict, strict=True)
    model.to(device)
    model.eval()
    train_metrics, _, _ = evaluate_binary_classifier(
        model, train_eval_loader, device, criterion, threshold=best_threshold
    )
    val_metrics, _, _ = evaluate_binary_classifier(
        model, val_loader, device, criterion, threshold=best_threshold
    )
    test_metrics = None
    if test_loader is not None:
        test_metrics, _, _ = evaluate_binary_classifier(
            model, test_loader, device, criterion, threshold=best_threshold
        )
    return {
        "checkpoint": str(checkpoint_path),
        "best_epoch": best_epoch,
        "threshold": best_threshold,
        "best_val_metrics": best_val_metrics,
        "train_metrics": train_metrics,
        "val_metrics": val_metrics,
        "test_metrics": test_metrics,
        "history": history,
    }


@torch.no_grad()
def predict_text(
    model: GPTModel,
    tokenizer: Any,
    text: str,
    threshold: float = 0.5,
    device: str | torch.device = "cpu",
) -> tuple[int, float]:
    """Classify a single string. The threshold comes from validation, never from test."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError("text must be a non-empty string")
    threshold = _validate_threshold(threshold)
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("threshold must be between 0 and 1")

    padding_token_id = tokenizer.pad_token_id
    if padding_token_id is None:
        if tokenizer.eos_token_id is None:
            raise ValueError("Tokenizer has neither pad_token_id nor eos_token_id")
        padding_token_id = tokenizer.eos_token_id
    max_length = model.config.context_length
    token_ids = list(tokenizer.encode(text, truncation=True, max_length=max_length))[:max_length]
    if not token_ids:
        raise ValueError("Text produced no tokens")
    pad_count = max_length - len(token_ids)
    input_ids = torch.tensor(
        [[int(padding_token_id)] * pad_count + [int(token_id) for token_id in token_ids]],
        dtype=torch.long,
        device=device,
    )
    attention_mask = torch.tensor(
        [[0] * pad_count + [1] * len(token_ids)], dtype=torch.long, device=device
    )
    model.to(device)
    model.eval()
    logits = model(input_ids, attention_mask=attention_mask)[:, -1, :].squeeze(-1)
    probability = float(torch.sigmoid(logits).item())
    return int(probability >= threshold), probability
