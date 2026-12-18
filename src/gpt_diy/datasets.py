"""Dataset helpers for language-model pretraining and binary classification."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Sequence

import torch
from torch.utils.data import Dataset

TEXT_COLUMN_CANDIDATES = ("input", "text", "sentence", "content")
LABEL_COLUMN_CANDIDATES = ("output", "label", "labels", "target", "y")


def _percentile(values: Sequence[int], percentile: float) -> float:
    if not values:
        raise ValueError("Cannot compute a percentile of an empty sequence")
    ordered = sorted(values)
    rank = (len(ordered) - 1) * percentile / 100.0
    lower = math.floor(rank)
    upper = math.ceil(rank)
    if lower == upper:
        return float(ordered[lower])
    weight = rank - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def pad_classifier_input(
    token_ids: Sequence[int],
    max_length: int,
    padding_token_id: int,
) -> tuple[list[int], list[int]]:
    """Truncate on the right and left-pad so the last token is always real."""
    if max_length < 1:
        raise ValueError("max_length must be at least 1")
    clipped = [int(token_id) for token_id in token_ids[:max_length]]
    if not clipped:
        raise ValueError("Text produced no tokens")
    pad_count = max_length - len(clipped)
    ids = [int(padding_token_id)] * pad_count + clipped
    mask = [0] * pad_count + [1] * len(clipped)
    return ids, mask


def _parse_binary_label(value: Any, record_number: int) -> int:
    if isinstance(value, bool):
        raise ValueError(f"Record {record_number}: label must be 0 or 1, got {value!r}")
    if isinstance(value, str):
        stripped = value.strip()
        if stripped in {"0", "1"}:
            return int(stripped)
    elif isinstance(value, (int, float)) and not isinstance(value, bool):
        if value in (0, 1):
            return int(value)
    raise ValueError(f"Record {record_number}: label must be 0 or 1, got {value!r}")


class GPTDataset(Dataset):
    """Non-overlapping next-token prediction windows from a UTF-8 text file."""

    def __init__(self, file_path: str | Path, tokenizer: Any, max_length: int = 1024) -> None:
        raw_text = Path(file_path).read_text(encoding="utf-8")
        self._setup(tokenizer.encode(raw_text), max_length)

    @classmethod
    def from_tokens(cls, token_ids: Sequence[int], max_length: int) -> "GPTDataset":
        dataset = cls.__new__(cls)
        dataset._setup(token_ids, max_length)
        return dataset

    def _setup(self, token_ids: Sequence[int], max_length: int) -> None:
        if not isinstance(max_length, int) or isinstance(max_length, bool) or max_length < 1:
            raise ValueError("max_length must be a positive integer")
        tokens = [int(token_id) for token_id in token_ids]
        minimum = max_length + 1
        if len(tokens) < minimum:
            raise ValueError(
                f"Not enough tokens for one training window: got {len(tokens)}, "
                f"need at least {minimum}"
            )
        self.max_length = max_length
        self.tokens = torch.tensor(tokens, dtype=torch.long)
        self._num_samples = (len(tokens) - 1) // max_length

    def __len__(self) -> int:
        return self._num_samples

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        length = len(self)
        if index < 0:
            index += length
        if not 0 <= index < length:
            raise IndexError("GPTDataset index out of range")
        start = index * self.max_length
        chunk = self.tokens[start : start + self.max_length + 1]
        return chunk[:-1], chunk[1:]


def build_lm_datasets(
    train_file: str | Path,
    tokenizer: Any,
    block_size: int,
    val_file: str | Path | None = None,
    validation_fraction: float = 0.1,
) -> tuple[GPTDataset, GPTDataset]:
    """Build train/validation datasets, optionally splitting one text file by tokens."""
    if not 0 < validation_fraction < 1:
        raise ValueError("validation_fraction must be between 0 and 1")
    train_tokens = [
        int(token_id) for token_id in tokenizer.encode(Path(train_file).read_text(encoding="utf-8"))
    ]

    if val_file is not None:
        val_tokens = [
            int(token_id)
            for token_id in tokenizer.encode(Path(val_file).read_text(encoding="utf-8"))
        ]
    else:
        val_count = max(block_size + 1, int(len(train_tokens) * validation_fraction))
        if len(train_tokens) - val_count < block_size + 1:
            raise ValueError(
                "Not enough tokens for train and validation windows. "
                f"Got {len(train_tokens)} tokens with block_size={block_size}; "
                "provide more text, a separate --val-file, or a smaller --context-length."
            )
        val_tokens = train_tokens[-val_count:]
        train_tokens = train_tokens[:-val_count]

    return (
        GPTDataset.from_tokens(train_tokens, block_size),
        GPTDataset.from_tokens(val_tokens, block_size),
    )


def _read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                record = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number}: invalid JSON: {exc.msg}") from exc
            if not isinstance(record, dict):
                raise ValueError(f"{path}:{line_number}: expected a JSON object")
            records.append(record)
    if not records:
        raise ValueError(f"{path}: no records found")
    return records


def _find_column(
    records: Sequence[dict[str, Any]],
    candidates: Sequence[str],
    explicit: str | None,
    kind: str,
    path: str | Path,
) -> str:
    if explicit is not None:
        missing = [index + 1 for index, record in enumerate(records) if explicit not in record]
        if missing:
            raise ValueError(
                f"{path}: record {missing[0]} is missing the {kind} column {explicit!r}"
            )
        return explicit
    first = records[0]
    for candidate in candidates:
        if candidate in first:
            return candidate
    raise ValueError(
        f"{path}: could not infer a {kind} column; expected one of {', '.join(candidates)}"
    )


class ClassificationDataset(Dataset):
    """Binary text-classification records stored as JSON Lines.

    IDs are truncated on the right and left-padded to a fixed length. Each item returns
    ``(input_ids, attention_mask, label)``.
    """

    def __init__(
        self,
        data_file: str | Path,
        tokenizer: Any,
        max_length: int | None = None,
        padding_token_id: int | None = None,
        text_column: str | None = None,
        label_column: str | None = None,
    ) -> None:
        records = _read_jsonl(data_file)
        text_column = _find_column(records, TEXT_COLUMN_CANDIDATES, text_column, "text", data_file)
        label_column = _find_column(
            records, LABEL_COLUMN_CANDIDATES, label_column, "label", data_file
        )
        if max_length is not None and (
            not isinstance(max_length, int) or isinstance(max_length, bool) or max_length < 1
        ):
            raise ValueError("max_length must be a positive integer or None")
        if padding_token_id is None:
            padding_token_id = getattr(tokenizer, "pad_token_id", None)
        if padding_token_id is None:
            raise ValueError(
                "padding_token_id is required when the tokenizer does not define pad_token_id"
            )

        texts: list[str] = []
        labels: list[int] = []
        for index, record in enumerate(records, start=1):
            text = record[text_column]
            if not isinstance(text, str) or not text.strip():
                raise ValueError(f"{data_file}: record {index} has an empty or non-string text")
            texts.append(text)
            labels.append(_parse_binary_label(record[label_column], index))

        if max_length is None:
            raw_encodings = [list(tokenizer.encode(text)) for text in texts]
            lengths = [len(encoding) for encoding in raw_encodings]
            computed = int(_percentile(lengths, 90))
            self.max_length = max(computed, 1)
            encodings = [encoding[: self.max_length] for encoding in raw_encodings]
        else:
            self.max_length = max_length
            encodings = [
                list(tokenizer.encode(text, truncation=True, max_length=self.max_length))
                for text in texts
            ]

        self.records = records
        self.labels = labels
        self.text_column = text_column
        self.label_column = label_column
        self.encoded_datas: list[list[int]] = []
        self.attention_masks: list[list[int]] = []
        for index, encoding in enumerate(encodings, start=1):
            try:
                ids, mask = pad_classifier_input(encoding, self.max_length, padding_token_id)
            except ValueError as exc:
                raise ValueError(f"{data_file}: record {index}: {exc}") from exc
            self.encoded_datas.append(ids)
            self.attention_masks.append(mask)

    def __len__(self) -> int:
        return len(self.encoded_datas)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return (
            torch.tensor(self.encoded_datas[index], dtype=torch.long),
            torch.tensor(self.attention_masks[index], dtype=torch.long),
            torch.tensor(self.labels[index], dtype=torch.long),
        )


# Backwards-compatible alias for the name used by earlier scripts.
SimpleDataset = ClassificationDataset
