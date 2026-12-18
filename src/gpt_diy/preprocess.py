"""Prepare sentiment CSV files for binary GPT classification."""

from __future__ import annotations

import csv
import json
import random
from pathlib import Path


def _allocate_counts(total: int, ratios: tuple[float, float, float]) -> list[int]:
    if total < 1:
        raise ValueError("Cannot split an empty dataset")
    if any(ratio <= 0 for ratio in ratios):
        raise ValueError("All split ratios must be positive so every split is non-empty")
    if abs(sum(ratios) - 1.0) > 1e-6:
        raise ValueError("Split ratios must add up to 1.0")
    raw = [total * ratio for ratio in ratios]
    counts = [int(value) for value in raw]
    remainder = total - sum(counts)
    order = sorted(range(len(ratios)), key=lambda index: raw[index] - counts[index], reverse=True)
    for index in order[:remainder]:
        counts[index] += 1
    if min(counts) < 1:
        raise ValueError(
            "Dataset is too small to create non-empty train, validation and test splits"
        )
    return counts


def preprocess_data(
    raw_data_path: str | Path,
    output_path: str | Path,
    format_type: str = "BERT",
) -> dict[str, int]:
    """Convert ``label,text`` CSV rows into cleaned JSONL records.

    Rows with a missing/extra field, a label other than 0/1, or empty text are skipped.
    The first row may be a header. The first CSV field must be the label and the second
    the text; the original preprocessing only supported that layout.
    """
    normalized_format = format_type.upper()
    if normalized_format not in {"GPT", "BERT"}:
        raise ValueError("format_type must be 'GPT' or 'BERT'")

    raw_path = Path(raw_data_path)
    output_file = Path(output_path)
    if raw_path.resolve() == output_file.resolve():
        raise ValueError("raw_data_path and output_path must be different files")

    stats = {"total": 0, "positive": 0, "negative": 0, "skipped": 0}
    output_lines: list[str] = []
    first_row = True

    with raw_path.open("r", encoding="utf-8-sig", newline="") as handle:
        for row in csv.reader(handle):
            if not row or all(not cell.strip() for cell in row):
                continue
            first_cell = row[0].strip()
            if first_row:
                first_row = False
                # Known headers and arbitrary non-binary first labels are treated as a header.
                if first_cell not in {"0", "1"} and len(row) >= 2:
                    continue
            if len(row) != 2:
                stats["skipped"] += 1
                continue
            label = first_cell
            # BERT-formatted exports use [SEP] as a separator; GPT rows may contain newlines.
            text = row[1].strip()
            if normalized_format == "BERT":
                text = text.replace("[SEP]", " ")
            text = " ".join(text.replace("\n", " ").split())
            if label not in {"0", "1"} or not text:
                stats["skipped"] += 1
                continue

            score = int(label)
            output_lines.append(json.dumps({"text": text, "label": score}, ensure_ascii=False))
            stats["total"] += 1
            stats["positive" if score == 1 else "negative"] += 1

    if not output_lines:
        raise ValueError(
            f"No valid rows found in {raw_path}. Expected two CSV fields: label (0/1), text."
        )

    output_file.parent.mkdir(parents=True, exist_ok=True)
    output_file.write_text("\n".join(output_lines) + "\n", encoding="utf-8")
    return stats


def split_processed_data(
    processed_data_path: str | Path,
    output_dir: str | Path,
    ratios: tuple[float, float, float] = (0.8, 0.1, 0.1),
    seed: int = 42,
) -> dict[str, object]:
    """Shuffle and write deterministic train/validation/test JSONL splits."""
    input_file = Path(processed_data_path)
    lines = [
        line.strip() for line in input_file.read_text(encoding="utf-8").splitlines() if line.strip()
    ]
    if not lines:
        raise ValueError(f"{input_file} contains no records")

    counts = _allocate_counts(len(lines), ratios)
    shuffled = list(lines)
    random.Random(seed).shuffle(shuffled)

    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    splits: dict[str, dict[str, object]] = {}
    start = 0
    for name, ratio, count in zip(("train", "val", "test"), ratios, counts):
        part = shuffled[start : start + count]
        start += count
        path = destination / f"{name}.jsonl"
        path.write_text("\n".join(part) + "\n", encoding="utf-8")
        splits[name] = {"path": str(path), "count": count, "ratio": ratio}

    return {"total": len(lines), "seed": seed, "splits": splits}
