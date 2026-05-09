import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, WeightedRandomSampler
from transformers import AutoTokenizer

import config
from GPTModel import GPTModel
from dataset_classifier import SimpleDataset


def set_seed(seed: int = 42) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def infer_label_column(dataset: SimpleDataset) -> str:
    for col in ["label", "labels", "target", "output", "y"]:
        if col in dataset.data.columns:
            return col
    raise ValueError("No label column found. Expected one of: label/labels/target/output/y")


def compute_pos_weight_and_sampler(dataset: SimpleDataset, label_col: str):
    labels = dataset.data[label_col].astype(int).tolist()
    num_pos = sum(labels)
    num_neg = len(labels) - num_pos

    if num_pos == 0 or num_neg == 0:
        raise ValueError("Training labels contain only one class. Binary classification requires both classes.")

    pos_weight = torch.tensor([num_neg / num_pos], dtype=torch.float)

    class_counts = np.bincount(np.array(labels), minlength=2)
    class_weights = 1.0 / np.maximum(class_counts, 1)
    sample_weights = [class_weights[l] for l in labels]
    sampler = WeightedRandomSampler(
        weights=torch.DoubleTensor(sample_weights),
        num_samples=len(sample_weights),
        replacement=True,
    )

    return pos_weight, sampler


@torch.no_grad()
def collect_logits_and_labels(model, data_loader, device):
    model.eval()
    all_logits = []
    all_labels = []
    for input_batch, target_batch in data_loader:
        input_batch = input_batch.to(device)
        target_batch = target_batch.to(device).float()
        logits = model(input_batch)[:, -1, :].squeeze(-1)
        all_logits.append(logits)
        all_labels.append(target_batch)

    logits = torch.cat(all_logits, dim=0)
    labels = torch.cat(all_labels, dim=0)
    return logits, labels


def binary_metrics_from_probs(probs, labels, threshold=0.5):
    preds = (probs >= threshold).long()
    labels_i = labels.long()

    tp = ((preds == 1) & (labels_i == 1)).sum().item()
    tn = ((preds == 0) & (labels_i == 0)).sum().item()
    fp = ((preds == 1) & (labels_i == 0)).sum().item()
    fn = ((preds == 0) & (labels_i == 1)).sum().item()

    total = max(tp + tn + fp + fn, 1)
    acc = (tp + tn) / total
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-12)

    return {
        "acc": acc,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
    }


def fast_auc(probs, labels):
    probs_np = probs.detach().cpu().numpy()
    labels_np = labels.detach().cpu().numpy().astype(int)

    n_pos = labels_np.sum()
    n_neg = len(labels_np) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")

    order = np.argsort(probs_np)
    ranks = np.empty_like(order, dtype=float)
    ranks[order] = np.arange(1, len(probs_np) + 1)
    pos_ranks_sum = ranks[labels_np == 1].sum()

    auc = (pos_ranks_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
    return float(auc)


def search_best_threshold(probs, labels):
    best_t = 0.5
    best_f1 = -1.0
    for t in np.linspace(0.1, 0.9, 81):
        m = binary_metrics_from_probs(probs, labels, threshold=float(t))
        if m["f1"] > best_f1:
            best_f1 = m["f1"]
            best_t = float(t)
    return best_t, best_f1


def evaluate(model, data_loader, device, criterion, threshold=0.5):
    logits, labels = collect_logits_and_labels(model, data_loader, device)
    loss = criterion(logits, labels).item()
    probs = torch.sigmoid(logits)
    metrics = binary_metrics_from_probs(probs, labels, threshold=threshold)
    metrics["auc"] = fast_auc(probs, labels)
    metrics["loss"] = loss
    return metrics, probs, labels


def freeze_and_unfreeze(model):
    for p in model.parameters():
        p.requires_grad = False

    for p in model.out_head.parameters():
        p.requires_grad = True

    for p in model.final_norm.parameters():
        p.requires_grad = True

    for p in model.trf_layers[-1].parameters():
        p.requires_grad = True


def main():
    set_seed(42)

    tokenizer = AutoTokenizer.from_pretrained(config.MODEL_ID)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
        tokenizer.pad_token = tokenizer.eos_token

    model = GPTModel(config=config.model_config)

    ckpt_path = config.MODELS_DIR / "gpt_best_model.pth"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])

    # Binary head: single logit.
    model.out_head = nn.Linear(config.model_config["emb_dim"], 1)
    freeze_and_unfreeze(model)
    model.to(device)

    train_dataset = SimpleDataset(
        data_file=config.PROCESSED_DATA_DIR / "train.jsonl",
        tokenizer=tokenizer,
        max_length=config.model_config["context_length"],
        padding_token_id=tokenizer.pad_token_id,
    )
    val_dataset = SimpleDataset(
        data_file=config.PROCESSED_DATA_DIR / "val.jsonl",
        tokenizer=tokenizer,
        max_length=config.model_config["context_length"],
        padding_token_id=tokenizer.pad_token_id,
    )

    label_col = infer_label_column(train_dataset)
    pos_weight, sampler = compute_pos_weight_and_sampler(train_dataset, label_col)
    pos_weight = pos_weight.to(device)

    batch_size = 32
    train_loader = DataLoader(train_dataset, batch_size=batch_size, sampler=sampler)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    trainable_params = [p for p in model.parameters() if p.requires_grad]

    base_lr = 2e-4
    weight_decay = 0.01
    epochs = 15
    warmup_steps = 50
    early_stop_patience = 4
    grad_clip = 1.0

    optimizer = torch.optim.AdamW(trainable_params, lr=base_lr, weight_decay=weight_decay)
    total_steps = max(len(train_loader) * epochs, 1)

    def lr_lambda(current_step):
        if current_step < warmup_steps:
            return float(current_step + 1) / float(max(1, warmup_steps))
        progress = (current_step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return max(0.0, 1.0 - progress)

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    best_f1 = -1.0
    best_state = None
    best_threshold = 0.5
    no_improve_epochs = 0

    start = time.time()
    global_step = 0

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0

        for input_batch, target_batch in train_loader:
            input_batch = input_batch.to(device)
            target_batch = target_batch.to(device).float()

            optimizer.zero_grad(set_to_none=True)
            logits = model(input_batch)[:, -1, :].squeeze(-1)
            loss = criterion(logits, target_batch)
            loss.backward()
            nn.utils.clip_grad_norm_(trainable_params, max_norm=grad_clip)
            optimizer.step()
            scheduler.step()

            running_loss += loss.item()
            global_step += 1

        train_loss = running_loss / max(len(train_loader), 1)

        val_metrics_raw, val_probs, val_labels = evaluate(
            model, val_loader, device, criterion, threshold=0.5
        )
        epoch_best_t, _ = search_best_threshold(val_probs, val_labels)
        val_metrics_best, _, _ = evaluate(
            model, val_loader, device, criterion, threshold=epoch_best_t
        )

        train_metrics, _, _ = evaluate(
            model, train_loader, device, criterion, threshold=epoch_best_t
        )

        current_f1 = val_metrics_best["f1"]
        if current_f1 > best_f1:
            best_f1 = current_f1
            best_threshold = epoch_best_t
            best_state = {
                "model_state_dict": model.state_dict(),
                "threshold": best_threshold,
                "epoch": epoch,
                "val_f1": best_f1,
            }
            no_improve_epochs = 0
        else:
            no_improve_epochs += 1

        current_lr = optimizer.param_groups[0]["lr"]
        print(
            f"Epoch {epoch}/{epochs} | lr={current_lr:.6g} | "
            f"Train loss={train_loss:.4f} | "
            f"Val loss={val_metrics_best['loss']:.4f} | "
            f"Val acc={val_metrics_best['acc']:.4f} | "
            f"Val F1={val_metrics_best['f1']:.4f} | "
            f"Val AUC={val_metrics_best['auc']:.4f} | "
            f"Best threshold={epoch_best_t:.2f}"
        )

        if no_improve_epochs >= early_stop_patience:
            print(f"Early stopping triggered at epoch {epoch}.")
            break

    elapsed_min = (time.time() - start) / 60.0

    if best_state is None:
        raise RuntimeError("No best model state was captured during training.")

    save_path = config.MODELS_DIR / "gpt_binary_classifier_optimized.pth"
    torch.save(best_state, save_path)

    model.load_state_dict(best_state["model_state_dict"])
    final_val_metrics, _, _ = evaluate(
        model, val_loader, device, criterion, threshold=best_state["threshold"]
    )
    final_train_metrics, _, _ = evaluate(
        model, train_loader, device, criterion, threshold=best_state["threshold"]
    )

    print("=" * 70)
    print(f"Best epoch: {best_state['epoch']} | Best threshold: {best_state['threshold']:.2f}")
    print(
        "Train -> "
        f"acc={final_train_metrics['acc']:.4f}, "
        f"precision={final_train_metrics['precision']:.4f}, "
        f"recall={final_train_metrics['recall']:.4f}, "
        f"f1={final_train_metrics['f1']:.4f}, "
        f"auc={final_train_metrics['auc']:.4f}"
    )
    print(
        "Val   -> "
        f"acc={final_val_metrics['acc']:.4f}, "
        f"precision={final_val_metrics['precision']:.4f}, "
        f"recall={final_val_metrics['recall']:.4f}, "
        f"f1={final_val_metrics['f1']:.4f}, "
        f"auc={final_val_metrics['auc']:.4f}, "
        f"TP={final_val_metrics['tp']}, TN={final_val_metrics['tn']}, "
        f"FP={final_val_metrics['fp']}, FN={final_val_metrics['fn']}"
    )
    print(f"Saved best model to: {save_path}")
    print(f"Training completed in {elapsed_min:.2f} minutes.")


if __name__ == "__main__":
    main()
