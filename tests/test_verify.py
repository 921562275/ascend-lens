import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from lens.fetch import snapshot
from lens.ops import Ops
from lens.qwen import Qwen
from lens.verify import compare, reference, replay, summarize


class GateTests(unittest.TestCase):
    def test_trace_and_cache_replay(self):
        torch.set_num_threads(1)
        torch.manual_seed(10)
        cfg = Qwen3Config(
            vocab_size=32,
            hidden_size=16,
            intermediate_size=32,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=16,
            num_hidden_layers=2,
            tie_word_embeddings=True,
            attn_implementation="eager",
        )
        hf = Qwen3ForCausalLM(cfg).eval()
        x = torch.tensor([[1, 2, 3, 4]])
        with torch.inference_mode():
            ref = reference(hf, x)
            self.assertEqual(len(hf.model.layers[0]._forward_hooks), 0)
            model = Qwen(cfg.to_dict(), hf.state_dict())
            logits, _, taps = model(x, Ops(), trace=True)
            result = compare(ref, (logits, torch.cat(taps)))
            summary = summarize([result], "cpu")
            self.assertTrue(summary["passed"])
            self.assertEqual(len(summary["max_layer_rel_l2"]), 2)
            trial = replay(model, Ops(), x, steps=3, rounds=2)
            self.assertTrue(trial["passed"])
            self.assertEqual(len(trial["cached_ms"]), 6)
            self.assertEqual(trial["kv_bytes_per_token"], 2 * 2 * 16 * 4)

    def test_reject_bad_prediction_and_nonfinite(self):
        ref = torch.arange(12.0).reshape(1, 12)
        taps = torch.ones(2, 3)
        diff = compare((ref, taps), (ref.flip(-1), taps))
        self.assertFalse(summarize([diff], "cpu")["passed"])
        self.assertFalse(summarize([diff], "npu")["passed"])
        with self.assertRaises(ValueError):
            compare((ref, taps), (ref, taps * float("nan")))

    def test_drift_localization(self):
        ref = torch.arange(12.0).reshape(1, 12)
        taps = torch.ones(3, 2)
        corrupt = taps.clone()
        corrupt[1] *= 2
        diff = compare((ref, taps), (ref, corrupt))
        self.assertEqual(diff["worst_layer"], 2)
        self.assertEqual(diff["layer_rel_l2"], [0.0, 1.0, 0.0])

    def test_snapshot_mismatch_and_no_network(self):
        digest = hashlib.sha256(b"known").hexdigest()
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch("lens.fetch.FILES", {"tiny": digest}),
            patch("lens.fetch.urlopen") as remote,
        ):
            root = Path(tmp)
            with self.assertRaises(FileNotFoundError):
                snapshot(root)
            (root / "tiny").write_bytes(b"other")
            with self.assertRaises(ValueError):
                snapshot(root, "ms")
            (root / "tiny").write_bytes(b"known")
            snapshot(root)
            remote.assert_not_called()
            (root / "secret.bin").touch()
            with self.assertRaises(ValueError):
                snapshot(root)
