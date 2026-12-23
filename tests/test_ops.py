import json
import unittest
from unittest.mock import Mock, patch

import torch

from lens.ops import Ops, _compare, _measure, benchmark_ops, profile_npu


class ReferenceOpTests(unittest.TestCase):
    def test_rms_norm_uses_per_token_and_per_head_statistics(self):
        ops = Ops()
        self.assertFalse(ops.fused)
        x = torch.tensor([[[[3.0, 4.0], [0.0, 0.0]], [[1.0, 1.0], [-2.0, 2.0]]]])
        weight = torch.tensor([2.0, -1.0])
        eps = 0.5
        expected = weight * x / (x.square().sum(-1, keepdim=True) / 2 + eps).sqrt()
        torch.testing.assert_close(ops.rms_norm(x, weight, eps), expected)

    def test_rms_norm_reduces_in_fp32_then_casts_before_scaling(self):
        x = torch.tensor([[600, 1, 1200], [0, 0, 0]], dtype=torch.float16)
        weight = torch.tensor([0.75, 2.0, 1.25], dtype=x.dtype)
        xf = x.float()
        expected = (xf / (xf.square().mean(-1, keepdim=True) + 1e-6).sqrt()).half() * weight
        torch.testing.assert_close(Ops().rms_norm(x, weight, 1e-6), expected, rtol=0, atol=0)

    def test_swiglu_preserves_gate_order_on_strided_input(self):
        x = torch.arange(-8, 8, dtype=torch.float32).reshape(4, 4).T
        gate, up = x[:, :2], x[:, 2:]
        torch.testing.assert_close(Ops().swiglu(x), gate * gate.sigmoid() * up)

    def test_input_shapes(self):
        for shape in ((2, 3), (1, 0), ()):
            with self.subTest(shape=shape), self.assertRaises(ValueError):
                Ops().swiglu(torch.empty(shape))
        with self.assertRaises(ValueError):
            Ops().rms_norm(torch.ones(3, 4), torch.ones(1, 4), 1e-6)


class NPUContractTests(unittest.TestCase):
    def test_fused_never_accepts_cpu_inputs(self):
        with patch("lens.ops._load_npu") as backend:
            ops = Ops(fused=True)
            with self.assertRaisesRegex(RuntimeError, "NPU"):
                ops.rms_norm(torch.ones(1, 2), torch.ones(2), 1e-6)
            with self.assertRaisesRegex(RuntimeError, "NPU"):
                ops.swiglu(torch.ones(1, 2))
            backend.return_value.npu_rms_norm.assert_not_called()
            backend.return_value.npu_swiglu.assert_not_called()

    def test_missing_kernel_is_an_error(self):
        with patch("lens.ops._load_npu") as backend:
            backend.return_value.npu_swiglu = None
            with self.assertRaisesRegex(RuntimeError, "npu_swiglu"):
                Ops(fused=True)

    def test_reject_cpu_benchmark_and_invalid_settings(self):
        with self.assertRaises(ValueError):
            benchmark_ops("cpu", torch.float32)
        with self.assertRaises(ValueError):
            benchmark_ops("npu:0", torch.float32, iterations=0)
        with self.assertRaises(ValueError):
            benchmark_ops("npu:0", torch.float64)

    def test_nonfinite_and_broadcasted_outputs_cannot_pass(self):
        reference = torch.ones(2)
        report = _compare(reference, torch.tensor([1.0, float("nan")]))
        self.assertFalse(report["passed"])
        self.assertIsNone(report["max_abs_error"])
        json.dumps(report, allow_nan=False)
        extreme = torch.full_like(reference, torch.finfo(torch.float32).max)
        json.dumps(_compare(reference, extreme), allow_nan=False)
        with self.assertRaises(RuntimeError):
            _compare(reference, torch.ones(1, 2))

    def test_pair_timing_synchronizes_and_hides_speedup_on_error(self):
        sync = Mock()
        result = _measure(lambda: torch.ones(2), lambda: torch.zeros(2), sync, iterations=2)
        self.assertEqual(sync.call_count, 2 * 2 * 2)
        self.assertFalse(result["passed"])
        self.assertIsNone(result["speedup"])
        self.assertEqual(result["max_abs_error"], 1.0)

    def test_trace_schedule(self):
        step = Mock()
        with patch("lens.ops._load_npu") as backend:
            profile_npu(step, "traces")
            profiler = backend.return_value.profiler
            profiler.schedule.assert_called_once_with(wait=0, warmup=1, active=2, repeat=1)
            profiler.tensorboard_trace_handler.assert_called_once_with("traces")
            self.assertEqual(
                profiler.profile.return_value.__enter__.return_value.step.call_count, 3
            )
            self.assertEqual(step.call_count, 3)
