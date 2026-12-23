import unittest
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from lens.ops import Ops
from lens.qwen import Qwen, generate


class TinyQwenTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        torch.manual_seed(12)
        hfconfig = Qwen3Config(
            vocab_size=101,
            hidden_size=32,
            intermediate_size=64,
            num_attention_heads=4,
            num_key_value_heads=2,
            num_hidden_layers=3,
            head_dim=16,
            max_position_embeddings=64,
            rope_theta=1000000.0,
            tie_word_embeddings=True,
            attn_implementation="eager",
        )
        cls.hf = Qwen3ForCausalLM(hfconfig).eval()
        cls.model = Qwen(hfconfig.to_dict(), cls.hf.state_dict(), limit=32).eval()
        cls.ids = torch.randint(0, 101, (2, 9))
        cls.ops = Ops()

    @torch.inference_mode()
    def test_hf_reference(self):
        expected = self.hf(self.ids, use_cache=False).logits[:, -1]
        actual, cache, taps = self.model(self.ids, self.ops, trace=True)
        torch.testing.assert_close(actual, expected, atol=2e-6, rtol=1e-5)
        self.assertEqual(len(taps), 3)
        self.assertEqual(len(cache), 3)
        for k, v in cache:
            self.assertEqual(k.shape, (2, 2, 9, 16))
            self.assertEqual(k.shape, v.shape)
            self.assertEqual(v.untyped_storage().nbytes(), v.numel() * v.element_size())

    @torch.inference_mode()
    def test_cached_single_and_chunk_decode(self):
        cache = None
        for a, b in [(0, 4), (4, 5), (5, 9)]:
            actual, cache, _ = self.model(self.ids[:, a:b], self.ops, cache)
            full = self.hf(self.ids[:, :b], use_cache=False).logits[:, -1]
            torch.testing.assert_close(actual, full, atol=2e-6, rtol=1e-5)
            self.assertEqual(cache[0][0].size(2), b)

    @torch.inference_mode()
    def test_invalid_context(self):
        for ids in (torch.ones(1, 33, dtype=torch.long), self.ids[:, :0], self.ids[0]):
            with self.assertRaises(ValueError):
                self.model(ids, self.ops)
        with self.assertRaises(ValueError):
            self.model(self.ids, self.ops, ())

    @torch.inference_mode()
    def test_greedy_stop(self):
        ids = self.ids[:1]
        first = self.hf(ids).logits[0, -1].argmax().item()
        self.assertEqual(list(generate(self.model, ids, self.ops, 3, {first})), [])
        self.assertEqual(len(list(generate(self.model, ids, self.ops, 3, set()))), 3)
