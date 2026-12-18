"""Hugging Face tokenizer loading with a consistent padding token."""

from __future__ import annotations

from transformers import AutoTokenizer


def load_tokenizer(name_or_path: str):
    """Load a tokenizer and give it a pad token when the vocabulary lacks one."""
    tokenizer = AutoTokenizer.from_pretrained(name_or_path)
    if tokenizer.pad_token_id is None:
        if tokenizer.eos_token_id is None:
            raise ValueError(f"Tokenizer {name_or_path!r} has neither a pad token nor an EOS token")
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer
