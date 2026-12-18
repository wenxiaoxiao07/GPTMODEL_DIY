from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import torch
from torch.utils.data import DataLoader, TensorDataset

from gpt_diy.checkpoints import load_checkpoint, load_language_model_checkpoint, save_checkpoint
from gpt_diy.config import ModelConfig, TrainingConfig
from gpt_diy.datasets import GPTDataset
from gpt_diy.model import GPTModel
from gpt_diy.training import estimate_loss, get_lr, train_language_model


def tiny_model_config():
    return ModelConfig(
        vocab_size=64,
        emb_dim=8,
        context_length=4,
        drop_rate=0.0,
        n_layers=1,
        n_heads=2,
        qkv_bias=True,
    )


class LearningRateTests(unittest.TestCase):
    def test_warmup_cosine_schedule(self):
        kwargs = {"learning_rate": 1e-3, "warmup_iters": 5, "max_iters": 25, "min_lr": 1e-5}
        self.assertAlmostEqual(get_lr(0, **kwargs), 1e-3 * 1 / 5)
        self.assertAlmostEqual(get_lr(4, **kwargs), 1e-3)
        self.assertAlmostEqual(get_lr(5, **kwargs), 1e-3)
        values = [get_lr(step, **kwargs) for step in range(5, 25)]
        self.assertTrue(all(left >= right for left, right in zip(values, values[1:])))
        self.assertGreater(values[-1], 1e-5)
        self.assertAlmostEqual(
            get_lr(0, learning_rate=1e-3, warmup_iters=0, max_iters=1, min_lr=1e-5), 1e-3
        )
        self.assertAlmostEqual(get_lr(100, **kwargs), 1e-5, places=12)

    def test_schedule_rejects_invalid_values(self):
        with self.assertRaises(ValueError):
            get_lr(0, 1e-3, 0, 0)
        with self.assertRaises(ValueError):
            get_lr(-1, 1e-3, 0, 5)
        with self.assertRaises(ValueError):
            get_lr(0, 1e-3, 6, 5)
        with self.assertRaises(ValueError):
            get_lr(0, 1e-3, 0, 5, min_lr=1e-2)


class LanguageModelTrainingTests(unittest.TestCase):
    def test_estimate_loss_restores_training_mode(self):
        config = tiny_model_config()
        model = GPTModel(config)
        model.train()
        generator = torch.Generator().manual_seed(0)
        inputs = torch.randint(
            0, config.vocab_size, (6, config.context_length), generator=generator
        )
        targets = torch.randint(
            0, config.vocab_size, (6, config.context_length), generator=generator
        )
        loader = DataLoader(TensorDataset(inputs, targets), batch_size=2)
        loss = estimate_loss(model, loader, "cpu", max_batches=2)
        self.assertTrue(model.training)
        self.assertGreater(loss, 0)
        with self.assertRaises(ValueError):
            estimate_loss(
                model, DataLoader(TensorDataset(inputs[:0], targets[:0]), batch_size=2), "cpu", 1
            )

    def test_training_saves_best_and_last_with_checkpoint_metadata(self):
        config = tiny_model_config()
        model = GPTModel(config)
        train_dataset = GPTDataset.from_tokens(list(range(60)), max_length=4)
        val_dataset = GPTDataset.from_tokens(list(range(20)), max_length=4)
        training_config = TrainingConfig(
            batch_size=2,
            max_iters=4,
            learning_rate=1e-2,
            min_lr=1e-3,
            weight_decay=0.0,
            grad_clip=1.0,
            warmup_iters=1,
            eval_interval=2,
            eval_iters=1,
            seed=7,
        )
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            log_path = root / "run.jsonl"
            summary = train_language_model(
                model=model,
                train_loader=DataLoader(train_dataset, batch_size=2, shuffle=True),
                val_loader=DataLoader(val_dataset, batch_size=2, shuffle=False),
                config=training_config,
                device="cpu",
                checkpoint_dir=root / "checkpoints",
                tokenizer_name="fake-tokenizer",
                log_path=log_path,
                show_progress=False,
            )
            best_path = Path(summary["best_checkpoint"])
            last_path = Path(summary["last_checkpoint"])
            self.assertTrue(best_path.is_file())
            self.assertTrue(last_path.is_file())
            log_records = [
                json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()
            ]
            self.assertEqual([record["step"] for record in log_records], [2, 4])
            self.assertEqual([record["step"] for record in summary["history"]], [2, 4])
            best_record = min(summary["history"], key=lambda record: record["val_loss"])
            best_payload = load_checkpoint(best_path)
            self.assertEqual(best_payload["step"], best_record["step"])
            self.assertEqual(best_payload["model_type"], "gpt_language_model")
            self.assertEqual(best_payload["tokenizer"], "fake-tokenizer")
            self.assertEqual(best_payload["training_config"]["max_iters"], 4)
            self.assertAlmostEqual(summary["best_val_loss"], best_record["val_loss"])
            loaded_model, loaded_config, loaded_payload = load_language_model_checkpoint(best_path)
            self.assertEqual(loaded_config, config)
            self.assertFalse(loaded_model.training)
            self.assertEqual(loaded_payload["format_version"], 1)
            torch.testing.assert_close(
                loaded_model.state_dict()["out_head.weight"],
                best_payload["model_state_dict"]["out_head.weight"],
            )

    def test_checkpoint_loader_rejects_missing_or_wrong_payload(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "checkpoint.pt"
            with self.assertRaises(FileNotFoundError):
                load_checkpoint(path)
            save_checkpoint(path, {"other": 1})
            with self.assertRaises(ValueError):
                load_checkpoint(path)
            path.write_text("not a checkpoint", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_checkpoint(path)
            config = tiny_model_config()
            save_checkpoint(
                path,
                {
                    "model_state_dict": GPTModel(config).state_dict(),
                    "model_type": "gpt_language_model",
                },
            )
            with self.assertRaises(ValueError):
                load_language_model_checkpoint(path)
            save_checkpoint(
                path,
                {
                    "model_type": "gpt_language_model",
                    "model_config": {**config.to_dict(), "emb_dim": 16},
                    "model_state_dict": GPTModel(config).state_dict(),
                },
            )
            with self.assertRaises(ValueError):
                load_language_model_checkpoint(path)


if __name__ == "__main__":
    unittest.main()
