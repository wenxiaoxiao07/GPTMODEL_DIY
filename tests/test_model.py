from __future__ import annotations

import unittest

import torch

from gpt_diy.config import ModelConfig
from gpt_diy.inference import generate
from gpt_diy.model import GPTModel


def tiny_config(**overrides):
    values = {
        "vocab_size": 13,
        "emb_dim": 8,
        "context_length": 6,
        "drop_rate": 0.0,
        "n_layers": 2,
        "n_heads": 2,
        "qkv_bias": True,
    }
    values.update(overrides)
    return ModelConfig(**values)


class ModelTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)

    def test_forward_shape_and_future_tokens_do_not_leak(self):
        config = tiny_config()
        model = GPTModel(config).eval()
        tokens = torch.randint(0, config.vocab_size, (2, config.context_length))
        with torch.no_grad():
            logits = model(tokens)
            changed = tokens.clone()
            changed[:, 3:] = (changed[:, 3:] + 1) % config.vocab_size
            changed_logits = model(changed)
        self.assertEqual(tuple(logits.shape), (2, config.context_length, config.vocab_size))
        torch.testing.assert_close(logits[:, :3], changed_logits[:, :3])
        self.assertFalse(torch.allclose(logits[:, 3:], changed_logits[:, 3:]))

    def test_padding_tokens_are_ignored_and_do_not_produce_nans(self):
        config = tiny_config()
        model = GPTModel(config).eval()
        real = torch.tensor([2, 3, 4])
        first = torch.tensor([[0, 0, 2, 3, 4]])
        second = torch.tensor([[1, 5, 2, 3, 4]])
        mask = torch.tensor([[0, 0, 1, 1, 1]])
        with torch.no_grad():
            logits_first = model(first, attention_mask=mask)
            logits_second = model(second, attention_mask=mask)
            all_padding = torch.zeros((1, 3), dtype=torch.long)
            padding_logits = model(
                all_padding, attention_mask=torch.zeros((1, 3), dtype=torch.long)
            )
        torch.testing.assert_close(logits_first[:, 2:], logits_second[:, 2:])
        self.assertTrue(torch.isfinite(padding_logits).all())
        self.assertFalse(torch.isnan(logits_first).any())
        self.assertEqual(real.tolist(), [2, 3, 4])

    def test_right_padding_does_not_change_real_last_token_logit(self):
        config = tiny_config()
        model = GPTModel(config).eval()
        real = torch.tensor([[2, 3, 4]])
        padded = torch.tensor([[2, 3, 4, 0, 0]])
        mask = torch.tensor([[1, 1, 1, 0, 0]])
        with torch.no_grad():
            real_logits = model(real)[:, -1, :]
            padded_logits = model(padded, attention_mask=mask)[:, 2, :]
        torch.testing.assert_close(real_logits, padded_logits)

    def test_legacy_parameter_and_buffer_names_are_preserved(self):
        state = GPTModel(tiny_config(n_layers=1)).state_dict()
        for key in (
            "tok_embedding.weight",
            "pos_embedding.weight",
            "trf_layers.0.att.W_query.weight",
            "trf_layers.0.att.W_key.weight",
            "trf_layers.0.att.W_value.weight",
            "trf_layers.0.att.out_proj.weight",
            "trf_layers.0.att.mask",
            "trf_layers.0.ffn.layers.0.weight",
            "trf_layers.0.layer_norm1.weight",
            "trf_layers.0.layer_norm2.weight",
            "final_norm.weight",
            "out_head.weight",
        ):
            self.assertIn(key, state)
        self.assertEqual(tuple(state["trf_layers.0.att.mask"].shape), (6, 6))
        self.assertNotIn("out_head.bias", state)

    def test_attention_mask_shape_and_context_length_are_validated(self):
        config = tiny_config()
        model = GPTModel(config).eval()
        with self.assertRaises(ValueError):
            model(torch.zeros((1, config.context_length + 1), dtype=torch.long))
        with self.assertRaises(ValueError):
            model(torch.zeros((1, 3), dtype=torch.long), attention_mask=torch.ones((2, 3)))
        with self.assertRaises(ValueError):
            model(torch.zeros((3,), dtype=torch.long))

    def test_config_validation_and_mapping_compatibility(self):
        with self.assertRaises(ValueError):
            ModelConfig(emb_dim=10, n_heads=3)
        with self.assertRaises(ValueError):
            ModelConfig(context_length=0)
        with self.assertRaises(ValueError):
            ModelConfig.from_dict({"unknown_key": 1})
        config = tiny_config()
        from_dict = GPTModel(config.to_dict()).eval()
        direct = GPTModel(config).eval()
        direct.load_state_dict(from_dict.state_dict())
        tokens = torch.randint(0, config.vocab_size, (1, config.context_length))
        with torch.no_grad():
            torch.testing.assert_close(direct(tokens), from_dict(tokens))


class GenerateTests(unittest.TestCase):
    def test_generation_prefix_shape_and_vocabulary(self):
        torch.manual_seed(1)
        config = tiny_config(vocab_size=9, context_length=4)
        model = GPTModel(config).eval()
        prompt = torch.tensor([[1, 2, 3, 4, 5]], dtype=torch.long)
        output = generate(model, prompt, max_new_tokens=3, temperature=0.9, top_k=4)
        self.assertEqual(tuple(output.shape), (1, 8))
        torch.testing.assert_close(output[:, :5], prompt)
        self.assertGreaterEqual(int(output.min()), 0)
        self.assertLess(int(output.max()), config.vocab_size)

    def test_zero_new_tokens_and_argument_validation(self):
        config = tiny_config()
        model = GPTModel(config).eval()
        prompt = torch.tensor([[1, 2]], dtype=torch.long)
        self.assertTrue(torch.equal(generate(model, prompt, max_new_tokens=0), prompt))
        with self.assertRaises(ValueError):
            generate(model, prompt, max_new_tokens=1, temperature=0)
        with self.assertRaises(ValueError):
            generate(model, prompt, max_new_tokens=1, top_k=0)
        with self.assertRaises(ValueError):
            generate(model, prompt, max_new_tokens=1, context_size=0)


if __name__ == "__main__":
    unittest.main()
