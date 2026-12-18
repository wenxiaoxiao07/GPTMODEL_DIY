from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from gpt_diy.datasets import (
    ClassificationDataset,
    GPTDataset,
    build_lm_datasets,
    pad_classifier_input,
)
from gpt_diy.preprocess import preprocess_data, split_processed_data
from support import FakeTokenizer, token_text


class LanguageDataTests(unittest.TestCase):
    def setUp(self):
        self.tokenizer = FakeTokenizer()

    def test_gpt_dataset_builds_non_overlapping_next_token_windows(self):
        dataset = GPTDataset.from_tokens(list(range(10)), max_length=4)
        self.assertEqual(len(dataset), 2)
        first_input, first_target = dataset[0]
        second_input, second_target = dataset[1]
        self.assertEqual(first_input.tolist(), [0, 1, 2, 3])
        self.assertEqual(first_target.tolist(), [1, 2, 3, 4])
        self.assertEqual(second_input.tolist(), [4, 5, 6, 7])
        self.assertEqual(second_target.tolist(), [5, 6, 7, 8])
        with self.assertRaises(IndexError):
            _ = dataset[2]

    def test_gpt_dataset_rejects_too_few_tokens_or_invalid_window(self):
        with self.assertRaises(ValueError):
            GPTDataset.from_tokens([1, 2, 3, 4], max_length=4)
        with self.assertRaises(ValueError):
            GPTDataset.from_tokens([1, 2, 3], max_length=0)

    def test_build_lm_datasets_splits_single_file_without_overlap(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "train.txt"
            path.write_text(token_text(range(60)), encoding="utf-8")
            train, val = build_lm_datasets(
                path, self.tokenizer, block_size=4, validation_fraction=0.1
            )
        self.assertEqual(len(train), 13)
        self.assertEqual(len(val), 1)
        train_tokens = train.tokens.tolist()
        val_tokens = val.tokens.tolist()
        self.assertFalse(set(train_tokens) & set(val_tokens))
        self.assertEqual(train.tokens.numel() + val.tokens.numel(), 60)
        self.assertEqual(val[0][1].tolist(), [55, 56, 57, 58])

    def test_build_lm_datasets_accepts_separate_validation_file(self):
        with tempfile.TemporaryDirectory() as directory:
            train_path = Path(directory) / "train.txt"
            val_path = Path(directory) / "validation.txt"
            train_path.write_text(token_text(range(20)), encoding="utf-8")
            val_path.write_text(token_text(range(10)), encoding="utf-8")
            train, val = build_lm_datasets(
                train_path, self.tokenizer, block_size=4, val_file=val_path
            )
        self.assertEqual(train.tokens.numel(), 20)
        self.assertEqual(val.tokens.numel(), 10)

    def test_build_lm_datasets_rejects_tiny_corpus_and_bad_fraction(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "tiny.txt"
            path.write_text(token_text(range(7)), encoding="utf-8")
            with self.assertRaises(ValueError):
                build_lm_datasets(path, self.tokenizer, block_size=4)
            path.write_text(token_text(range(30)), encoding="utf-8")
            with self.assertRaises(ValueError):
                build_lm_datasets(path, self.tokenizer, block_size=4, validation_fraction=0)
            with self.assertRaises(ValueError):
                build_lm_datasets(path, self.tokenizer, block_size=4, validation_fraction=1)


class ClassificationDataTests(unittest.TestCase):
    def setUp(self):
        self.tokenizer = FakeTokenizer()
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name) / "data.jsonl"

    def write_records(self, records):
        self.path.write_text(
            "\n".join(json.dumps(record, ensure_ascii=False) for record in records) + "\n",
            encoding="utf-8",
        )

    def test_padding_and_truncation_keep_last_real_token(self):
        ids, mask = pad_classifier_input([1, 2, 3, 4], max_length=3, padding_token_id=0)
        self.assertEqual(ids, [1, 2, 3])
        self.assertEqual(mask, [1, 1, 1])
        ids, mask = pad_classifier_input([7], max_length=4, padding_token_id=0)
        self.assertEqual(ids, [0, 0, 0, 7])
        self.assertEqual(mask, [0, 0, 0, 1])
        with self.assertRaises(ValueError):
            pad_classifier_input([], max_length=3, padding_token_id=0)

    def test_dataset_fixed_length_and_binary_labels(self):
        self.write_records(
            [
                {"input": "2 3 4 5", "output": 1},
                {"input": "2", "output": "0"},
                {"input": "7 8 9", "output": 1.0},
            ]
        )
        dataset = ClassificationDataset(self.path, self.tokenizer, max_length=3, padding_token_id=0)
        self.assertEqual(len(dataset), 3)
        self.assertEqual(dataset.labels, [1, 0, 1])
        first_ids, first_mask, first_label = dataset[0]
        second_ids, second_mask, second_label = dataset[1]
        self.assertEqual(first_ids.tolist(), [2, 3, 4])
        self.assertEqual(first_mask.tolist(), [1, 1, 1])
        self.assertEqual(first_label.item(), 1)
        self.assertEqual(second_ids.tolist(), [0, 0, 2])
        self.assertEqual(second_mask.tolist(), [0, 0, 1])
        self.assertEqual(second_label.item(), 0)

    def test_dataset_infers_aliases_and_auto_length(self):
        self.write_records(
            [
                {"text": "1 2", "label": 0},
                {"text": "1 2 3 4 5 6", "label": 1},
            ]
        )
        dataset = ClassificationDataset(self.path, self.tokenizer, padding_token_id=0)
        self.assertGreaterEqual(dataset.max_length, 1)
        self.assertEqual(len(dataset), 2)
        self.assertTrue(all(len(ids) == dataset.max_length for ids in dataset.encoded_datas))
        self.assertTrue(all(len(mask) == dataset.max_length for mask in dataset.attention_masks))

    def test_explicit_custom_columns_are_supported(self):
        self.write_records([{"review": "1 2 3", "polarity": 1}, {"review": "4 5", "polarity": 0}])
        dataset = ClassificationDataset(
            self.path,
            self.tokenizer,
            max_length=3,
            padding_token_id=0,
            text_column="review",
            label_column="polarity",
        )
        self.assertEqual(dataset.labels, [1, 0])
        self.assertEqual(dataset[0][0].tolist(), [1, 2, 3])

    def test_dataset_reports_invalid_records(self):
        cases = [
            ([{"text": "1 2", "label": 2}], {}),
            ([{"text": "1 2", "label": 1}], {"label_column": "missing"}),
            ([{"review": "1 2", "label": 1}], {}),
            ([{"text": "1 2", "label": 1}], {"text_column": "missing"}),
            ([{"text": " ", "label": 1}], {}),
        ]
        for records, kwargs in cases:
            self.write_records(records)
            with self.subTest(records=records, kwargs=kwargs):
                with self.assertRaises(ValueError):
                    ClassificationDataset(
                        self.path,
                        self.tokenizer,
                        max_length=3,
                        padding_token_id=0,
                        **kwargs,
                    )

    def test_dataset_rejects_malformed_or_empty_files(self):
        self.path.write_text("{not json}\n", encoding="utf-8")
        with self.assertRaises(ValueError):
            ClassificationDataset(self.path, self.tokenizer, max_length=3, padding_token_id=0)
        self.path.write_text("\n", encoding="utf-8")
        with self.assertRaises(ValueError):
            ClassificationDataset(self.path, self.tokenizer, max_length=3, padding_token_id=0)
        self.write_records([{"text": "1 2", "label": 1}])
        self.tokenizer.pad_token_id = None
        with self.assertRaises(ValueError):
            ClassificationDataset(self.path, self.tokenizer, max_length=3)


class PreprocessTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)

    def test_preprocess_cleans_csv_and_reports_counts(self):
        raw = self.root / "raw.csv"
        raw.write_text(
            "label,text\n"
            '1,"很好, 非常满意"\n'
            "0, [SEP] 一般 [SEP]\n"
            "2,无效标签\n"
            "1, \n"
            "0,缺少引号,的字段\n"
            '1,"第一行\n第二行"\n',
            encoding="utf-8",
        )
        output = self.root / "processed" / "processed.jsonl"
        stats = preprocess_data(raw, output, format_type="BERT")
        records = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
        self.assertEqual(stats, {"total": 3, "positive": 2, "negative": 1, "skipped": 3})
        self.assertEqual(records[0], {"text": "很好, 非常满意", "label": 1})
        self.assertEqual(records[1], {"text": "一般", "label": 0})
        self.assertEqual(records[2], {"text": "第一行 第二行", "label": 1})

    def test_preprocess_rejects_invalid_format_same_path_and_empty_output(self):
        raw = self.root / "raw.csv"
        raw.write_text("label,text\n1,hello\n", encoding="utf-8")
        with self.assertRaises(ValueError):
            preprocess_data(raw, self.root / "out.jsonl", format_type="other")
        with self.assertRaises(ValueError):
            preprocess_data(raw, raw)
        invalid = self.root / "invalid.csv"
        invalid.write_text("label,text\n1,\n", encoding="utf-8")
        with self.assertRaises(ValueError):
            preprocess_data(invalid, self.root / "out.jsonl")

    def test_split_is_deterministic_balanced_and_preserves_records(self):
        processed = self.root / "processed.jsonl"
        lines = [
            json.dumps({"text": f"example {index}", "label": index % 2}, ensure_ascii=False)
            for index in range(100)
        ]
        processed.write_text("\n".join(lines) + "\n", encoding="utf-8")
        first = split_processed_data(processed, self.root / "first", seed=42)
        second = split_processed_data(processed, self.root / "second", seed=42)
        self.assertEqual(
            {name: info["count"] for name, info in first["splits"].items()},
            {"train": 80, "val": 10, "test": 10},
        )
        self.assertEqual(first["total"], 100)
        for name in ("train", "val", "test"):
            first_lines = (
                Path(first["splits"][name]["path"]).read_text(encoding="utf-8").splitlines()
            )
            second_lines = (
                Path(second["splits"][name]["path"]).read_text(encoding="utf-8").splitlines()
            )
            self.assertEqual(first_lines, second_lines)
        combined = []
        for name in ("train", "val", "test"):
            combined.extend(
                Path(first["splits"][name]["path"]).read_text(encoding="utf-8").splitlines()
            )
        self.assertCountEqual(combined, lines)

    def test_split_rejects_bad_ratios_or_dataset_size(self):
        processed = self.root / "processed.jsonl"
        processed.write_text(
            "\n".join(json.dumps({"text": str(index), "label": index % 2}) for index in range(10))
            + "\n",
            encoding="utf-8",
        )
        with self.assertRaises(ValueError):
            split_processed_data(processed, self.root / "bad", ratios=(0.8, 0.2, 0.1))
        with self.assertRaises(ValueError):
            split_processed_data(processed, self.root / "bad", ratios=(0.8, 0.2, 0.0))
        two = self.root / "two.jsonl"
        two.write_text('{"text":"1","label":0}\n{"text":"2","label":1}\n', encoding="utf-8")
        with self.assertRaises(ValueError):
            split_processed_data(two, self.root / "too-small")


if __name__ == "__main__":
    unittest.main()
