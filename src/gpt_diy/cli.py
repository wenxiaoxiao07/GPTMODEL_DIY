"""Command-line interface for preprocessing, training, generation and prediction."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Sequence

from . import __version__
from .config import ClassifierConfig, ModelConfig, TrainingConfig


def _model_config_from_args(args: argparse.Namespace, vocab_size: int) -> ModelConfig:
    return ModelConfig(
        vocab_size=vocab_size,
        emb_dim=args.emb_dim,
        context_length=args.context_length,
        drop_rate=args.drop_rate,
        n_layers=args.n_layers,
        n_heads=args.n_heads,
        qkv_bias=args.qkv_bias,
    )


def _add_model_arguments(parser: argparse.ArgumentParser) -> None:
    defaults = ModelConfig()
    group = parser.add_argument_group("model architecture")
    group.add_argument(
        "--vocab-size",
        type=int,
        default=None,
        help=(
            "Vocabulary size. Defaults to the tokenizer size for new models, "
            "or the checkpoint value."
        ),
    )
    group.add_argument("--emb-dim", type=int, default=defaults.emb_dim)
    group.add_argument("--context-length", type=int, default=defaults.context_length)
    group.add_argument("--drop-rate", type=float, default=defaults.drop_rate)
    group.add_argument("--n-layers", type=int, default=defaults.n_layers)
    group.add_argument("--n-heads", type=int, default=defaults.n_heads)
    group.add_argument(
        "--qkv-bias",
        action=argparse.BooleanOptionalAction,
        default=defaults.qkv_bias,
        help="Use bias terms in the query/key/value projections.",
    )


def _add_device_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda", "mps"),
        default="auto",
        help="Compute device. 'auto' uses CUDA, then MPS, then CPU.",
    )


def cmd_prepare_data(args: argparse.Namespace) -> int:
    from .preprocess import preprocess_data, split_processed_data

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    processed_path = output_dir / "processed.jsonl"
    stats = preprocess_data(args.raw_data, processed_path, format_type=args.format_type)
    split = split_processed_data(processed_path, output_dir, seed=args.seed)
    summary = {
        "processed_file": str(processed_path),
        "label_counts": stats,
        "seed": split["seed"],
        "splits": split["splits"],
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


def cmd_train_lm(args: argparse.Namespace) -> int:
    from torch.utils.data import DataLoader

    from .datasets import build_lm_datasets
    from .model import GPTModel
    from .tokenization import load_tokenizer
    from .training import resolve_device, set_seed, train_language_model

    tokenizer = load_tokenizer(args.tokenizer)
    vocab_size = args.vocab_size if args.vocab_size is not None else len(tokenizer)
    model_config = _model_config_from_args(args, vocab_size)
    training_config = TrainingConfig(
        batch_size=args.batch_size,
        max_iters=args.max_iters,
        learning_rate=args.learning_rate,
        min_lr=args.min_lr,
        weight_decay=args.weight_decay,
        grad_clip=args.grad_clip,
        warmup_iters=args.warmup_iters,
        eval_interval=args.eval_interval,
        eval_iters=args.eval_iters,
        seed=args.seed,
    )
    if args.warmup_iters > training_config.max_iters:
        raise ValueError("--warmup-iters must not exceed --max-iters")

    train_dataset, val_dataset = build_lm_datasets(
        args.train_file,
        tokenizer,
        model_config.context_length,
        val_file=args.val_file,
        validation_fraction=args.validation_fraction,
    )
    set_seed(training_config.seed)
    model = GPTModel(model_config)
    device = resolve_device(args.device)
    model.to(device)
    train_loader = DataLoader(
        train_dataset, batch_size=training_config.batch_size, shuffle=True, drop_last=False
    )
    val_loader = DataLoader(
        val_dataset, batch_size=training_config.batch_size, shuffle=False, drop_last=False
    )

    output_dir = Path(args.checkpoint_dir)
    log_path = Path(args.log_file) if args.log_file else output_dir / "train_log.jsonl"
    print(f"Model parameters: {sum(parameter.numel() for parameter in model.parameters()):,}")
    print(
        f"Training windows: train={len(train_dataset):,}, val={len(val_dataset):,}; device={device}"
    )
    summary = train_language_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        config=training_config,
        device=device,
        checkpoint_dir=output_dir,
        tokenizer_name=args.tokenizer,
        log_path=log_path,
        show_progress=not args.quiet,
    )
    public_summary = {key: value for key, value in summary.items() if key != "history"}
    public_summary["log_file"] = str(log_path)
    print(json.dumps(public_summary, ensure_ascii=False, indent=2))
    return 0


def cmd_generate(args: argparse.Namespace) -> int:
    import torch

    from .checkpoints import load_language_model_checkpoint
    from .inference import generate
    from .model import GPTModel
    from .tokenization import load_tokenizer
    from .training import resolve_device, set_seed

    tokenizer = load_tokenizer(args.tokenizer)
    device = resolve_device(args.device)
    set_seed(args.seed)
    if args.checkpoint:
        model, _, _ = load_language_model_checkpoint(args.checkpoint, device=device)
    else:
        vocab_size = args.vocab_size if args.vocab_size is not None else len(tokenizer)
        model = GPTModel(_model_config_from_args(args, vocab_size)).to(device)
        model.eval()

    if args.prompt_file:
        prompt = Path(args.prompt_file).read_text(encoding="utf-8")
    else:
        prompt = args.prompt
    token_ids = tokenizer.encode(prompt)
    if not token_ids:
        raise ValueError("The prompt produced no tokens")
    input_tensor = torch.tensor(token_ids, dtype=torch.long, device=device).unsqueeze(0)
    output = generate(
        model,
        input_tensor,
        max_new_tokens=args.max_new_tokens,
        context_size=model.config.context_length,
        temperature=args.temperature,
        top_k=args.top_k,
    )
    print(tokenizer.decode(output[0].tolist(), skip_special_tokens=True))
    return 0


def cmd_train_classifier(args: argparse.Namespace) -> int:
    from torch import nn

    from .checkpoints import (
        load_binary_classifier_checkpoint,
        load_checkpoint,
        load_language_model_checkpoint,
    )
    from .classifier import train_binary_classifier
    from .datasets import ClassificationDataset
    from .model import GPTModel
    from .tokenization import load_tokenizer
    from .training import resolve_device, set_seed

    tokenizer = load_tokenizer(args.tokenizer)
    device = resolve_device(args.device)
    config = ClassifierConfig(
        batch_size=args.batch_size,
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        warmup_steps=args.warmup_steps,
        early_stop_patience=args.early_stop_patience,
        grad_clip=args.grad_clip,
        seed=args.seed,
    )
    set_seed(config.seed)

    initialized_from_classifier = False
    if args.checkpoint:
        inspected = load_checkpoint(args.checkpoint, map_location="cpu")
        state_dict = inspected["model_state_dict"]
        classifier_type = inspected.get("model_type") == "gpt_binary_classifier"
        old_classifier = (
            inspected.get("model_type") is None
            and state_dict.get("out_head.weight") is not None
            and tuple(state_dict["out_head.weight"].shape)[0] == 1
        )
        if classifier_type or old_classifier:
            model, _, _, _ = load_binary_classifier_checkpoint(args.checkpoint, device="cpu")
            initialized_from_classifier = True
        else:
            model, _, _ = load_language_model_checkpoint(args.checkpoint, device="cpu")
            model.out_head = nn.Linear(model.config.emb_dim, 1)
        model.to(device)
    else:
        vocab_size = args.vocab_size if args.vocab_size is not None else len(tokenizer)
        model = GPTModel(_model_config_from_args(args, vocab_size))
        model.out_head = nn.Linear(model.config.emb_dim, 1)
        model.to(device)

    max_length = args.max_length if args.max_length is not None else model.config.context_length
    if max_length > model.config.context_length:
        raise ValueError(
            f"--max-length cannot exceed the model's context length ({model.config.context_length})"
        )

    def load_dataset(path: str) -> Any:
        return ClassificationDataset(
            path,
            tokenizer,
            max_length=max_length,
            padding_token_id=tokenizer.pad_token_id,
            text_column=args.text_column,
            label_column=args.label_column,
        )

    train_dataset = load_dataset(args.train_file)
    val_dataset = load_dataset(args.val_file)
    test_dataset = load_dataset(args.test_file) if args.test_file else None
    output_dir = Path(args.checkpoint_dir)
    checkpoint_path = output_dir / "best_classifier.pt"
    log_path = Path(args.log_file) if args.log_file else output_dir / "classifier_log.jsonl"
    print(
        f"Classification examples: train={len(train_dataset)}, val={len(val_dataset)}, "
        f"test={len(test_dataset) if test_dataset is not None else 0}; "
        f"max_length={max_length}; device={device}"
    )
    if initialized_from_classifier:
        print("Initialized from an existing binary classifier checkpoint.")
    summary = train_binary_classifier(
        model=model,
        train_dataset=train_dataset,
        val_dataset=val_dataset,
        config=config,
        device=device,
        checkpoint_path=checkpoint_path,
        tokenizer_name=args.tokenizer,
        test_dataset=test_dataset,
        log_path=log_path,
        show_progress=not args.quiet,
    )
    public_summary = {key: value for key, value in summary.items() if key != "history"}
    public_summary["log_file"] = str(log_path)
    public_summary["dataset_sizes"] = {
        "train": len(train_dataset),
        "val": len(val_dataset),
        "test": len(test_dataset) if test_dataset is not None else None,
    }
    print(json.dumps(public_summary, ensure_ascii=False, indent=2))
    return 0


def cmd_predict(args: argparse.Namespace) -> int:
    from .checkpoints import load_binary_classifier_checkpoint
    from .classifier import predict_text
    from .tokenization import load_tokenizer
    from .training import resolve_device

    tokenizer = load_tokenizer(args.tokenizer)
    device = resolve_device(args.device)
    model, _, stored_threshold, _ = load_binary_classifier_checkpoint(
        args.checkpoint, device=device
    )
    threshold = stored_threshold if args.threshold is None else args.threshold
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("threshold must be between 0 and 1")

    if args.text is not None:
        prediction, probability = predict_text(
            model, tokenizer, args.text, threshold=threshold, device=device
        )
        print(
            json.dumps(
                {
                    "text": args.text,
                    "prediction": prediction,
                    "probability": probability,
                    "threshold": threshold,
                },
                ensure_ascii=False,
            )
        )
        return 0

    lines = [
        line
        for line in Path(args.input_file).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not lines:
        raise ValueError("The input file contains no non-empty lines")
    for line in lines:
        prediction, probability = predict_text(
            model, tokenizer, line, threshold=threshold, device=device
        )
        print(
            json.dumps(
                {"text": line, "prediction": prediction, "probability": probability},
                ensure_ascii=False,
            )
        )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="gpt-diy",
        description="Build, train and use a small GPT-style language model and binary classifier.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    subparsers = parser.add_subparsers(dest="command", required=True)

    prepare = subparsers.add_parser(
        "prepare-data", help="Clean a sentiment CSV and create train/val/test JSONL splits"
    )
    prepare.add_argument("raw_data", help="CSV with label in column 1 and text in column 2")
    prepare.add_argument("--output-dir", default="data/processed")
    prepare.add_argument("--format-type", choices=("BERT", "GPT", "bert", "gpt"), default="BERT")
    prepare.add_argument("--seed", type=int, default=42)
    prepare.set_defaults(handler=cmd_prepare_data)

    train_lm = subparsers.add_parser("train-lm", help="Pretrain a causal language model from text")
    train_lm.add_argument("--train-file", required=True)
    train_lm.add_argument("--val-file", default=None)
    train_lm.add_argument(
        "--validation-fraction",
        type=float,
        default=0.1,
        help="Tail-token fraction used for validation when --val-file is omitted.",
    )
    train_lm.add_argument("--tokenizer", default="gpt2")
    train_lm.add_argument("--checkpoint-dir", default="checkpoints/lm")
    train_lm.add_argument("--log-file", default=None)
    train_lm.add_argument("--quiet", action="store_true", help="Disable the progress bar")
    _add_model_arguments(train_lm)
    _add_device_argument(train_lm)
    training_defaults = TrainingConfig()
    train_lm.add_argument("--batch-size", type=int, default=training_defaults.batch_size)
    train_lm.add_argument("--max-iters", type=int, default=training_defaults.max_iters)
    train_lm.add_argument("--learning-rate", type=float, default=training_defaults.learning_rate)
    train_lm.add_argument("--min-lr", type=float, default=training_defaults.min_lr)
    train_lm.add_argument("--weight-decay", type=float, default=training_defaults.weight_decay)
    train_lm.add_argument("--grad-clip", type=float, default=training_defaults.grad_clip)
    train_lm.add_argument("--warmup-iters", type=int, default=training_defaults.warmup_iters)
    train_lm.add_argument("--eval-interval", type=int, default=training_defaults.eval_interval)
    train_lm.add_argument("--eval-iters", type=int, default=training_defaults.eval_iters)
    train_lm.add_argument("--seed", type=int, default=training_defaults.seed)
    train_lm.set_defaults(handler=cmd_train_lm)

    generate = subparsers.add_parser(
        "generate", help="Continue a prompt with a trained or freshly initialized model"
    )
    generate.add_argument("--checkpoint", default=None)
    generate.add_argument("--tokenizer", default="gpt2")
    prompt_group = generate.add_mutually_exclusive_group(required=True)
    prompt_group.add_argument("--prompt", default=None)
    prompt_group.add_argument("--prompt-file", default=None)
    generate.add_argument("--max-new-tokens", type=int, default=100)
    generate.add_argument("--temperature", type=float, default=1.0)
    generate.add_argument("--top-k", type=int, default=None)
    generate.add_argument("--seed", type=int, default=42)
    _add_model_arguments(generate)
    _add_device_argument(generate)
    generate.set_defaults(handler=cmd_generate)

    train_classifier = subparsers.add_parser(
        "train-classifier", help="Fine-tune the last block as a binary classifier"
    )
    train_classifier.add_argument("--train-file", required=True)
    train_classifier.add_argument("--val-file", required=True)
    train_classifier.add_argument("--test-file", default=None)
    train_classifier.add_argument(
        "--checkpoint",
        default=None,
        help="Optional LM checkpoint for initialization, or a classifier checkpoint to continue.",
    )
    train_classifier.add_argument("--tokenizer", default="gpt2")
    train_classifier.add_argument("--checkpoint-dir", default="checkpoints/classifier")
    train_classifier.add_argument("--log-file", default=None)
    train_classifier.add_argument("--max-length", type=int, default=None)
    train_classifier.add_argument("--text-column", default=None)
    train_classifier.add_argument("--label-column", default=None)
    train_classifier.add_argument("--quiet", action="store_true", help="Disable epoch summaries")
    _add_model_arguments(train_classifier)
    _add_device_argument(train_classifier)
    classifier_defaults = ClassifierConfig()
    train_classifier.add_argument("--batch-size", type=int, default=classifier_defaults.batch_size)
    train_classifier.add_argument("--epochs", type=int, default=classifier_defaults.epochs)
    train_classifier.add_argument(
        "--learning-rate", type=float, default=classifier_defaults.learning_rate
    )
    train_classifier.add_argument(
        "--weight-decay", type=float, default=classifier_defaults.weight_decay
    )
    train_classifier.add_argument(
        "--warmup-steps", type=int, default=classifier_defaults.warmup_steps
    )
    train_classifier.add_argument(
        "--early-stop-patience",
        type=int,
        default=classifier_defaults.early_stop_patience,
    )
    train_classifier.add_argument("--grad-clip", type=float, default=classifier_defaults.grad_clip)
    train_classifier.add_argument("--seed", type=int, default=classifier_defaults.seed)
    train_classifier.set_defaults(handler=cmd_train_classifier)

    predict = subparsers.add_parser(
        "predict", help="Predict binary sentiment with a fine-tuned classifier checkpoint"
    )
    predict.add_argument("--checkpoint", required=True)
    predict.add_argument("--tokenizer", default="gpt2")
    predict.add_argument("--threshold", type=float, default=None)
    predict_input = predict.add_mutually_exclusive_group(required=True)
    predict_input.add_argument("--text", default=None)
    predict_input.add_argument("--input-file", default=None)
    _add_device_argument(predict)
    predict.set_defaults(handler=cmd_predict)

    return parser


def _configure_output_streams() -> None:
    """Avoid crashing when generated text contains characters the console cannot encode."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            reconfigure(errors="replace")


def main(argv: Sequence[str] | None = None) -> int:
    _configure_output_streams()
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.handler(args))
    except ModuleNotFoundError as exc:
        print(
            f"error: missing dependency {exc.name!r}. Install project dependencies first "
            "(for example: pip install -e .).",
            file=sys.stderr,
        )
        return 2
    except (ValueError, RuntimeError, FileNotFoundError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
