import argparse
from pathlib import Path

import torch
from transformers import AutoTokenizer

import config
from GPTModel import GPTModel


def load_model_and_tokenizer(device):
    tokenizer = AutoTokenizer.from_pretrained(config.MODEL_ID)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
        tokenizer.pad_token = tokenizer.eos_token

    model = GPTModel(config=config.model_config)
    model.out_head = torch.nn.Linear(config.model_config["emb_dim"], 1)

    ckpt_path = config.MODELS_DIR / "gpt_binary_classifier_optimized.pth"
    checkpoint = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()

    threshold = float(checkpoint.get("threshold", 0.5))
    return model, tokenizer, threshold, ckpt_path


def preprocess_text(tokenizer, text, max_length):
    encoded = tokenizer.encode(text, truncation=True, max_length=max_length)
    pad_id = tokenizer.pad_token_id

    if len(encoded) < max_length:
        encoded = [pad_id] * (max_length - len(encoded)) + encoded

    return torch.tensor(encoded, dtype=torch.long).unsqueeze(0)


@torch.no_grad()
def predict_one(model, tokenizer, device, text, threshold):
    input_ids = preprocess_text(tokenizer, text, config.model_config["context_length"]).to(device)
    logit = model(input_ids)[:, -1, :].squeeze(-1)
    prob = torch.sigmoid(logit).item()
    pred = 1 if prob >= threshold else 0
    return pred, prob


def main():
    parser = argparse.ArgumentParser(description="Predict with optimized GPT binary classifier")
    parser.add_argument("--text", type=str, default=None, help="Single input text for prediction")
    parser.add_argument("--input_file", type=str, default=None, help="Text file path; one sample per line")
    parser.add_argument("--threshold", type=float, default=None, help="Override checkpoint threshold")
    args = parser.parse_args()

    if not args.text and not args.input_file:
        raise ValueError("Please provide --text or --input_file")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, tokenizer, ckpt_threshold, ckpt_path = load_model_and_tokenizer(device)
    threshold = ckpt_threshold if args.threshold is None else float(args.threshold)

    print(f"Loaded checkpoint: {ckpt_path}")
    print(f"Using threshold: {threshold:.4f}")

    if args.text:
        pred, prob = predict_one(model, tokenizer, device, args.text, threshold)
        print("-" * 60)
        print(f"text: {args.text}")
        print(f"prediction: {pred} | probability(class=1): {prob:.6f}")

    if args.input_file:
        file_path = Path(args.input_file)
        if not file_path.exists():
            raise FileNotFoundError(f"Input file not found: {file_path}")

        lines = [line.strip() for line in file_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        print("-" * 60)
        for idx, text in enumerate(lines, start=1):
            pred, prob = predict_one(model, tokenizer, device, text, threshold)
            print(f"[{idx}] prediction: {pred} | probability(class=1): {prob:.6f} | text: {text}")


if __name__ == "__main__":
    main()
