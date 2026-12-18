from __future__ import annotations

import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from gpt_diy import __version__
from gpt_diy.cli import _configure_output_streams, main
from support import FakeTokenizer, token_text


def _run_cli(arguments: list[str]) -> tuple[int, str, str]:
    stdout = io.StringIO()
    stderr = io.StringIO()
    with redirect_stdout(stdout), redirect_stderr(stderr):
        code = main(arguments)
    return code, stdout.getvalue(), stderr.getvalue()


def _write_jsonl(path: Path, records: list[dict[str, object]]) -> None:
    lines = [json.dumps(record, ensure_ascii=False) for record in records]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


class CliTests(unittest.TestCase):
    def test_console_streams_replace_unencodable_generated_text(self):
        class ReconfigurableStream(io.StringIO):
            errors = None

            def reconfigure(self, *, errors: str) -> None:
                self.errors = errors

        stdout = ReconfigurableStream()
        stderr = ReconfigurableStream()
        with patch("sys.stdout", stdout), patch("sys.stderr", stderr):
            _configure_output_streams()
        self.assertEqual(stdout.errors, "replace")
        self.assertEqual(stderr.errors, "replace")

    def test_version_option(self):
        stdout = io.StringIO()
        with self.assertRaises(SystemExit) as raised, redirect_stdout(stdout):
            main(["--version"])
        self.assertEqual(raised.exception.code, 0)
        self.assertEqual(stdout.getvalue().strip(), f"gpt-diy {__version__}")

    def test_offline_pipeline_from_language_model_to_prediction(self):
        tokenizer = FakeTokenizer()
        with (
            tempfile.TemporaryDirectory() as directory,
            patch("gpt_diy.tokenization.load_tokenizer", return_value=tokenizer),
        ):
            root = Path(directory)
            corpus = root / "corpus.txt"
            corpus.write_text(token_text([1 + index % 15 for index in range(64)]), encoding="utf-8")
            lm_directory = root / "lm"
            code, _, stderr = _run_cli(
                [
                    "train-lm",
                    "--train-file",
                    str(corpus),
                    "--tokenizer",
                    "fake-tokenizer",
                    "--checkpoint-dir",
                    str(lm_directory),
                    "--context-length",
                    "4",
                    "--validation-fraction",
                    "0.25",
                    "--vocab-size",
                    "16",
                    "--emb-dim",
                    "8",
                    "--n-layers",
                    "1",
                    "--n-heads",
                    "2",
                    "--max-iters",
                    "2",
                    "--batch-size",
                    "2",
                    "--warmup-iters",
                    "1",
                    "--eval-interval",
                    "1",
                    "--eval-iters",
                    "1",
                    "--device",
                    "cpu",
                    "--seed",
                    "7",
                    "--quiet",
                ]
            )
            self.assertEqual(code, 0, stderr)
            lm_checkpoint = lm_directory / "best_model.pt"
            self.assertTrue(lm_checkpoint.is_file())
            self.assertTrue((lm_directory / "last_model.pt").is_file())
            self.assertTrue((lm_directory / "train_log.jsonl").is_file())

            code, stdout, stderr = _run_cli(
                [
                    "generate",
                    "--checkpoint",
                    str(lm_checkpoint),
                    "--tokenizer",
                    "fake-tokenizer",
                    "--prompt",
                    "1 2 3",
                    "--max-new-tokens",
                    "3",
                    "--temperature",
                    "0.8",
                    "--top-k",
                    "5",
                    "--device",
                    "cpu",
                    "--seed",
                    "11",
                ]
            )
            self.assertEqual(code, 0, stderr)
            self.assertEqual(len(stdout.split()), 6)

            train_file = root / "train.jsonl"
            val_file = root / "val.jsonl"
            test_file = root / "test.jsonl"
            _write_jsonl(
                train_file,
                [
                    {"text": "1 2 3 4", "label": 1},
                    {"text": "5 6 7 8", "label": 0},
                    {"text": "1 3 4 5", "label": 1},
                    {"text": "6 7 8 9", "label": 0},
                ],
            )
            _write_jsonl(
                val_file,
                [
                    {"text": "2 3 4 5", "label": 1},
                    {"text": "7 8 9 10", "label": 0},
                ],
            )
            _write_jsonl(
                test_file,
                [
                    {"text": "3 4 5 6", "label": 1},
                    {"text": "8 9 10 11", "label": 0},
                ],
            )
            classifier_directory = root / "classifier"
            code, stdout, stderr = _run_cli(
                [
                    "train-classifier",
                    "--checkpoint",
                    str(lm_checkpoint),
                    "--tokenizer",
                    "fake-tokenizer",
                    "--train-file",
                    str(train_file),
                    "--val-file",
                    str(val_file),
                    "--test-file",
                    str(test_file),
                    "--checkpoint-dir",
                    str(classifier_directory),
                    "--epochs",
                    "2",
                    "--batch-size",
                    "2",
                    "--warmup-steps",
                    "0",
                    "--early-stop-patience",
                    "0",
                    "--device",
                    "cpu",
                    "--seed",
                    "3",
                    "--quiet",
                ]
            )
            self.assertEqual(code, 0, stderr)
            summary = json.loads(stdout[stdout.index("{") :])
            self.assertEqual(summary["dataset_sizes"], {"train": 4, "val": 2, "test": 2})
            self.assertIn("f1", summary["test_metrics"])
            classifier_checkpoint = classifier_directory / "best_classifier.pt"
            self.assertTrue(classifier_checkpoint.is_file())
            self.assertTrue((classifier_directory / "classifier_log.jsonl").is_file())

            code, stdout, stderr = _run_cli(
                [
                    "predict",
                    "--checkpoint",
                    str(classifier_checkpoint),
                    "--tokenizer",
                    "fake-tokenizer",
                    "--text",
                    "1 2 3 4",
                    "--device",
                    "cpu",
                ]
            )
            self.assertEqual(code, 0, stderr)
            prediction = json.loads(stdout)
            self.assertIn(prediction["prediction"], (0, 1))
            self.assertEqual(prediction["text"], "1 2 3 4")
            self.assertTrue(0.0 <= prediction["probability"] <= 1.0)
            self.assertTrue(0.0 <= prediction["threshold"] <= 1.0)

    def test_invalid_inference_parameters_return_actionable_error(self):
        tokenizer = FakeTokenizer()
        with patch("gpt_diy.tokenization.load_tokenizer", return_value=tokenizer):
            code, _, stderr = _run_cli(
                [
                    "generate",
                    "--tokenizer",
                    "fake-tokenizer",
                    "--prompt",
                    "1 2",
                    "--vocab-size",
                    "16",
                    "--emb-dim",
                    "8",
                    "--context-length",
                    "4",
                    "--n-layers",
                    "1",
                    "--n-heads",
                    "2",
                    "--temperature",
                    "0",
                    "--device",
                    "cpu",
                ]
            )
            self.assertEqual(code, 2)
            self.assertIn("temperature must be positive", stderr)

            missing = Path(tempfile.gettempdir()) / "gpt_diy_checkpoint_that_does_not_exist.pt"
            code, _, stderr = _run_cli(
                [
                    "predict",
                    "--checkpoint",
                    str(missing),
                    "--tokenizer",
                    "fake-tokenizer",
                    "--text",
                    "1 2",
                    "--device",
                    "cpu",
                ]
            )
            self.assertEqual(code, 2)
            self.assertIn("Checkpoint not found", stderr)


if __name__ == "__main__":
    unittest.main()
