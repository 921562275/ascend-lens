"""Qwen3 reference operators, explicit CANN dispatch and paired NPU measurements."""

from collections.abc import Callable
from functools import partial
from statistics import median
from time import perf_counter_ns
from types import ModuleType

import torch
from torch.nn import functional as F


def _load_npu() -> ModuleType:
    try:
        import torch_npu
    except (ImportError, OSError) as exc:
        raise RuntimeError(
            "Cannot load torch_npu. Check the PyTorch and CANN environment."
        ) from exc
    if not torch_npu.npu.is_available():
        raise RuntimeError("No Ascend NPU is available to torch_npu.")
    return torch_npu


class Ops:
    """Choose one implementation for the entire forward pass. No automatic fallback."""

    def __init__(self, fused: bool = False):
        self._backend = _load_npu() if fused else None
        if self._backend is not None:
            for name in ("npu_rms_norm", "npu_swiglu"):
                if not callable(getattr(self._backend, name, None)):
                    raise RuntimeError(f"Missing torch_npu.{name} in this build.")

    @property
    def fused(self) -> bool:
        return self._backend is not None

    def rms_norm(self, x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
        if x.ndim == 0 or weight.shape != x.shape[-1:]:
            raise ValueError("RMSNorm requires a weight vector matching the last dimension.")
        if self._backend is None:
            # Match Transformers' Qwen3RMSNorm rounding order, including the cast
            # before the affine multiplication.
            xf = x.float()
            inv_rms = torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps)
            return weight * (xf * inv_rms).to(x.dtype)
        if x.device.type != "npu" or x.device != weight.device:
            raise RuntimeError("Fused RMSNorm requires x and weight on the same NPU.")
        if x.dtype != weight.dtype:
            raise ValueError("Fused RMSNorm requires x and weight to have the same dtype.")
        y, _ = self._backend.npu_rms_norm(x.contiguous(), weight.contiguous(), epsilon=eps)
        return y

    def swiglu(self, gate_up: torch.Tensor) -> torch.Tensor:
        """The first half contains gate projections and the second half up projections."""
        if gate_up.numel() == 0 or gate_up.ndim == 0 or gate_up.shape[-1] % 2:
            raise ValueError("SwiGLU needs a nonempty input with an even final dimension.")
        if self._backend is None:
            gate, up = gate_up.chunk(2, dim=-1)
            return F.silu(gate) * up
        if gate_up.device.type != "npu":
            raise RuntimeError("Fused SwiGLU requires NPU input.")
        return self._backend.npu_swiglu(gate_up.contiguous(), dim=-1)


# Project thresholds (rtol, atol) for individual operators, not model logits.
# Reduced precision kernels can defer rounding until after multiplication.
_TOLERANCES = {
    torch.float32: (1e-4, 1e-5),
    torch.float16: (2e-3, 5e-4),
    torch.bfloat16: (1.6e-2, 3e-3),
}
_WARMUP = 3


def _compare(native: torch.Tensor, fused: torch.Tensor) -> dict:
    if (native.shape, native.dtype, native.device) != (
        fused.shape,
        fused.dtype,
        fused.device,
    ):
        raise RuntimeError("Native and fused output metadata differ.")
    rtol, atol = _TOLERANCES[native.dtype]
    reference, actual = native.cpu().float(), fused.cpu().float()
    error = (actual - reference).abs()
    finite = bool(torch.isfinite(error).all())
    return {
        "passed": finite and torch.allclose(actual, reference, rtol=rtol, atol=atol),
        "max_abs_error": error.max().item() if finite else None,
        "mean_abs_error": error.mean(dtype=torch.float64).item() if finite else None,
        "rtol": rtol,
        "atol": atol,
    }


def _measure(
    native: Callable[[], torch.Tensor],
    fused: Callable[[], torch.Tensor],
    synchronize: Callable[[], None],
    iterations: int,
) -> dict:
    check = _compare(native(), fused())
    for _ in range(_WARMUP):
        native()
        fused()
    samples = ([], [])
    calls = (native, fused)
    for i in range(iterations):
        # Alternate launch order to avoid always measuring the same path first.
        for idx in (i % 2, 1 - i % 2):
            synchronize()
            start = perf_counter_ns()
            output = calls[idx]()
            synchronize()
            samples[idx].append((perf_counter_ns() - start) / 1_000)
            del output
    native_us, fused_us = map(median, samples)
    return {
        **check,
        "native_median_us": native_us,
        "fused_median_us": fused_us,
        "speedup": native_us / fused_us if check["passed"] and fused_us > 0 else None,
    }


@torch.inference_mode()
def benchmark_ops(device: str, dtype: torch.dtype, iterations: int = 20) -> dict:
    """Time isolated Qwen3-0.6B ops on one NPU, including host dispatch and sync."""
    if device.partition(":")[0] != "npu":
        raise ValueError("Operator benchmarks require an Ascend NPU.")
    if dtype not in _TOLERANCES or iterations < 1:
        raise ValueError("Use fp32, fp16 or bf16 and at least one iteration.")
    npu = _load_npu().npu
    native, fused = Ops(), Ops(fused=True)
    rng = torch.Generator().manual_seed(42)

    def sample(*shape: int) -> torch.Tensor:
        return torch.randn(*shape, generator=rng, device="cpu").to(device=device, dtype=dtype)

    cases = []
    with npu.device(torch.device(device)):
        for phase, tokens in (("prefill", 128), ("decode", 1)):
            for shape in ((1, tokens, 1024), (1, tokens, 16, 128), (1, tokens, 6144)):
                x = sample(*shape)
                if shape[-1] == 6144:
                    op = "swiglu"
                    args = (x,)
                else:
                    op = "rms_norm"
                    args = (x, sample(shape[-1]), 1e-6)
                result = _measure(
                    partial(getattr(native, op), *args),
                    partial(getattr(fused, op), *args),
                    npu.synchronize,
                    iterations,
                )
                cases.append({"op": op, "phase": phase, "shape": list(shape), **result})
    return {
        "passed": all(case["passed"] for case in cases),
        "device": device,
        "dtype": str(dtype).removeprefix("torch."),
        "iterations": iterations,
        "warmup": _WARMUP,
        "cases": cases,
    }


@torch.inference_mode()
def profile_npu(step: Callable, path: str) -> None:
    """Run one warmup and two recorded forwards outside the latency benchmark."""
    p = _load_npu().profiler
    with p.profile(
        activities=[p.ProfilerActivity.CPU, p.ProfilerActivity.NPU],
        schedule=p.schedule(wait=0, warmup=1, active=2, repeat=1),
        on_trace_ready=p.tensorboard_trace_handler(str(path)),
        record_shapes=True,
    ) as prof:
        for _ in range(3):
            step()
            prof.step()
