"""Small shared test doubles."""

from __future__ import annotations

from typing import Sequence


class FakeTokenizer:
    """Whitespace tokenizer whose tokens are integers, sufficient for unit tests."""

    def __init__(self, pad_token_id: int = 0, eos_token_id: int = 0) -> None:
        self.pad_token_id = pad_token_id
        self.eos_token_id = eos_token_id

    def encode(
        self,
        text: str,
        truncation: bool = False,
        max_length: int | None = None,
    ) -> list[int]:
        ids = [int(token) for token in text.split()]
        if truncation and max_length is not None:
            return ids[:max_length]
        return ids

    def decode(self, token_ids: Sequence[int], skip_special_tokens: bool = False) -> str:
        del skip_special_tokens
        return " ".join(str(int(token_id)) for token_id in token_ids)


def token_text(tokens: Sequence[int]) -> str:
    return " ".join(str(int(token)) for token in tokens)
