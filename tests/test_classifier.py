from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import Dataset

from gpt_diy.checkpoints import (
    load_binary_classifier_checkpoint,
    load_language_model_checkpoint,
    save_checkpoint,
)
from gpt_diy.classifier import (
    binary_metrics_from_probs,
    build_weighted_sampler,
    configure_trainable_parameters,
    predict_text,
    roc_auc_score,
    search_best_threshold,
    train_binary_classifier,
)
from gpt_diy.config import ClassifierConfig, ModelConfig
from gpt_diy.model import GPTModel
from support import FakeTokenizer, token_text


class MetricsTests(unittest.TestCase):
    def test_binary_metrics_at_multiple_thresholds(self):
        labels = [1, 1, 0, 0]
        probabilities = [0.9, 0.8, 0.2, 0.1]
        perfect = binary_metrics_from_probs(probabilities, labels)
        self.assertEqual(perfect["acc"], 1.0)
        self.assertEqual(perfect["precision"], 1.0)
        self.assertEqual(perfect["recall"], 1.0)
        self.assertEqual(perfect["f1"], 1.0)
        self.assertEqual((perfect["tp"], perfect["tn"], perfect["fp"], perfect["fn"]), (2, 2, 0, 0))
        strict = binary_metrics_from_probs(probabilities, labels, threshold=0.85)
        self.assertAlmostEqual(strict["acc"], 0.75)
        self.assertAlmostEqual(strict["precision"], 1.0)
        self.assertAlmostEqual(strict["recall"], 0.5)
        self.assertAlmostEqual(strict["f1"], 2 / 3)
        all_positive = binary_metrics_from_probs([0.1, 0.2], [1, 1], threshold=0.5)
        self.assertEqual(all_positive["f1"], 0.0)
        self.assertEqual(all_positive["fn"], 2)

    def test_metrics_validate_inputs(self):
        with self.assertRaises(ValueError):
            binary_metrics_from_probs([0.5], [0, 1])
        with self.assertRaises(ValueError):
            binary_metrics_from_probs([float("nan")], [1])
        with self.assertRaises(ValueError):
            binary_metrics_from_probs([1.2], [1])
        with self.assertRaises(ValueError):
            binary_metrics_from_probs([0.5], [2])
        with self.assertRaises(ValueError):
            binary_metrics_from_probs([], [])
        with self.assertRaises(ValueError):
            binary_metrics_from_probs([0.5], [1], threshold=float("inf"))

    def test_roc_auc_perfect_reverse_ties_and_partial(self):
        self.assertEqual(roc_auc_score([0.9, 0.8, 0.2, 0.1], [1, 1, 0, 0]), 1.0)
        self.assertEqual(roc_auc_score([0.1, 0.2, 0.8, 0.9], [1, 1, 0, 0]), 0.0)
        self.assertEqual(roc_auc_score([0.5, 0.5, 0.5, 0.5], [1, 0, 1, 0]), 0.5)
        self.assertAlmostEqual(roc_auc_score([0.9, 0.4, 0.8, 0.1], [1, 1, 0, 0]), 0.75)
        with self.assertRaises(ValueError):
            roc_auc_score([0.5, 0.4], [1, 1])

    def test_threshold_search_maximises_f1_with_sensible_ties(self):
        threshold, f1 = search_best_threshold([0.9, 0.8, 0.2, 0.1], [1, 1, 0, 0])
        self.assertEqual(f1, 1.0)
        self.assertAlmostEqual(threshold, 0.5)
        threshold, f1 = search_best_threshold(
            [0.2, 0.3, 0.7, 0.8], [0, 0, 1, 1], thresholds=[0.95, 0.5, 0.1]
        )
        self.assertEqual(threshold, 0.5)
        self.assertEqual(f1, 1.0)
        with self.assertRaises(ValueError):
            search_best_threshold([0.5], [1], thresholds=[])
        with self.assertRaises(ValueError):
            search_best_threshold([0.5], [1], thresholds=[float("nan")])

    def test_weighted_sampler_balances_classes(self):
        pos_weight, sampler = build_weighted_sampler([0, 0, 0, 1])
        self.assertEqual(pos_weight.item(), 3.0)
        self.assertEqual(sampler.num_samples, 4)
        torch.testing.assert_close(
            sampler.weights, torch.tensor([1 / 3, 1 / 3, 1 / 3, 1.0], dtype=torch.float64)
        )
        with self.assertRaises(ValueError):
            build_weighted_sampler([0, 0])
        with self.assertRaises(ValueError):
            build_weighted_sampler([])
        with self.assertRaises(ValueError):
            build_weighted_sampler([0, 2])

    def test_only_last_block_norm_and_head_are_trainable(self):
        config = ModelConfig(
            vocab_size=17, emb_dim=8, context_length=4, drop_rate=0.1, n_layers=2, n_heads=2
        )
        model = GPTModel(config)
        model.out_head = nn.Linear(config.emb_dim, 1)
        trainable = configure_trainable_parameters(model)
        self.assertGreater(len(trainable), 0)
        frozen_names = [
            name for name, parameter in model.named_parameters() if not parameter.requires_grad
        ]
        trainable_names = {id(parameter) for parameter in trainable}
        self.assertIn("trf_layers.0.att.W_query.weight", frozen_names)
        self.assertIn("tok_embedding.weight", frozen_names)
        for name in (
            "trf_layers.1.att.W_query.weight",
            "trf_layers.1.ffn.layers.0.weight",
            "final_norm.weight",
            "out_head.weight",
            "out_head.bias",
        ):
            parameter = dict(model.named_parameters())[name]
            self.assertIn(id(parameter), trainable_names)
            self.assertTrue(parameter.requires_grad)
        all_parameters = set(model.state_dict())
        self.assertTrue(all_parameters)


class SyntheticClassificationDataset(Dataset):
    def __init__(self, labels, input_ids, attention_masks):
        self.labels = list(labels)
        self.input_ids = input_ids
        self.attention_masks = attention_masks

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        return (
            self.input_ids[index],
            self.attention_masks[index],
            torch.tensor(self.labels[index], dtype=torch.long),
        )


def make_synthetic_dataset(size: int, sequence_length: int = 6):
    generator = torch.Generator().manual_seed(123)
    labels = [index % 2 for index in range(size)]
    input_ids = torch.randint(1, 12, (size, sequence_length), generator=generator)
    input_ids[:, -1] = torch.tensor([3 if label == 0 else 7 for label in labels])
    attention_masks = torch.ones((size, sequence_length), dtype=torch.long)
    return SyntheticClassificationDataset(labels, input_ids, attention_masks)


class ClassifierTrainingTests(unittest.TestCase):
    def test_predict_text_uses_left_padding_mask_without_crashing(self):
        config = ModelConfig(
            vocab_size=13, emb_dim=8, context_length=6, drop_rate=0.0, n_layers=1, n_heads=2
        )
        model = GPTModel(config)
        model.out_head = nn.Linear(config.emb_dim, 1)
        model.eval()
        tokenizer = FakeTokenizer()
        prediction, probability = predict_text(model, tokenizer, "2 3", threshold=0.5)
        self.assertIn(prediction, (0, 1))
        self.assertGreaterEqual(probability, 0.0)
        self.assertLessEqual(probability, 1.0)
        with self.assertRaises(ValueError):
            predict_text(model, tokenizer, "  ")
        with self.assertRaises(ValueError):
            predict_text(model, tokenizer, "1 2", threshold=float("nan"))

    def test_fine_tuning_end_to_end_reports_validation_and_test_metrics(self):
        torch.manual_seed(0)
        config = ModelConfig(
            vocab_size=13, emb_dim=8, context_length=6, drop_rate=0.0, n_layers=2, n_heads=2
        )
        model = GPTModel(config)
        model.out_head = nn.Linear(config.emb_dim, 1)
        train_dataset = make_synthetic_dataset(48)
        val_dataset = make_synthetic_dataset(16)
        test_dataset = make_synthetic_dataset(16)
        training_config = ClassifierConfig(
            batch_size=8,
            epochs=8,
            learning_rate=5e-3,
            weight_decay=0.0,
            warmup_steps=2,
            early_stop_patience=0,
            grad_clip=1.0,
            seed=42,
        )
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint_path = root / "checkpoints" / "best_classifier.pt"
            log_path = root / "classifier_log.jsonl"
            summary = train_binary_classifier(
                model=model,
                train_dataset=train_dataset,
                val_dataset=val_dataset,
                config=training_config,
                device="cpu",
                checkpoint_path=checkpoint_path,
                tokenizer_name="fake-tokenizer",
                test_dataset=test_dataset,
                log_path=log_path,
                show_progress=False,
            )
            self.assertTrue(checkpoint_path.is_file())
            self.assertTrue(log_path.is_file())
            self.assertGreaterEqual(summary["best_epoch"], 1)
            self.assertLessEqual(summary["best_epoch"], 8)
            self.assertEqual(len(summary["history"]), 8)
            self.assertTrue(0.0 <= summary["threshold"] <= 1.0)
            for key in ("acc", "precision", "recall", "f1", "auc", "loss"):
                self.assertIn(key, summary["train_metrics"])
                self.assertIn(key, summary["val_metrics"])
                self.assertIn(key, summary["test_metrics"])
            self.assertGreater(summary["test_metrics"]["acc"], 0.8)
            log_records = [
                json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()
            ]
            self.assertEqual(len(log_records), 8)
            self.assertIn("val_f1", log_records[0])
            loaded_model, loaded_config, threshold, payload = load_binary_classifier_checkpoint(
                checkpoint_path
            )
            self.assertEqual(loaded_config, config)
            self.assertEqual(threshold, summary["threshold"])
            self.assertEqual(payload["tokenizer"], "fake-tokenizer")
            self.assertEqual(payload["model_type"], "gpt_binary_classifier")
            self.assertFalse(loaded_model.training)
            tokenizer = FakeTokenizer()
            positive_prediction, positive_probability = predict_text(
                loaded_model, tokenizer, token_text(test_dataset.input_ids[1]), threshold=threshold
            )
            negative_prediction, negative_probability = predict_text(
                loaded_model, tokenizer, token_text(test_dataset.input_ids[0]), threshold=threshold
            )
            self.assertEqual(positive_prediction, 1)
            self.assertEqual(negative_prediction, 0)
            self.assertGreater(positive_probability, negative_probability)
            with self.assertRaises(ValueError):
                load_language_model_checkpoint(checkpoint_path)

    def test_language_checkpoint_can_initialize_classifier_and_early_stop(self):
        torch.manual_seed(0)
        config = ModelConfig(
            vocab_size=13, emb_dim=8, context_length=6, drop_rate=0.0, n_layers=1, n_heads=2
        )
        language_model = GPTModel(config)
        train_dataset = make_synthetic_dataset(16)
        val_dataset = make_synthetic_dataset(8)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            language_path = root / "language.pt"
            save_checkpoint(
                language_path,
                {
                    "format_version": 1,
                    "model_config": config.to_dict(),
                    "model_state_dict": language_model.state_dict(),
                    "tokenizer": "fake-tokenizer",
                },
            )
            loaded_lm, loaded_config, _ = load_language_model_checkpoint(language_path)
            self.assertEqual(loaded_config, config)
            model = GPTModel(loaded_config)
            model.out_head = nn.Linear(loaded_config.emb_dim, 1)
            # A language checkpoint has a vocabulary-sized head; only the backbone is shared.
            backbone_state = {
                name: tensor
                for name, tensor in loaded_lm.state_dict().items()
                if not name.startswith("out_head.")
            }
            model.load_state_dict(backbone_state, strict=False)
            training_config = ClassifierConfig(
                batch_size=4,
                epochs=10,
                learning_rate=1e-5,
                weight_decay=0.0,
                warmup_steps=0,
                early_stop_patience=2,
                seed=3,
            )
            checkpoint_path = root / "classifier.pt"
            summary = train_binary_classifier(
                model=model,
                train_dataset=train_dataset,
                val_dataset=val_dataset,
                config=training_config,
                device="cpu",
                checkpoint_path=checkpoint_path,
                tokenizer_name="fake-tokenizer",
                show_progress=False,
            )
            self.assertLess(len(summary["history"]), 10)
            self.assertTrue(summary["history"][-1]["early_stop"])
            self.assertIsNone(summary["test_metrics"])


if __name__ == "__main__":
    unittest.main()
