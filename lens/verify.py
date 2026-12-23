"""Trace Qwen3 through Transformers, packed PyTorch, optional CANN and incremental decoding."""

import argparse
import json
import platform
import statistics
import time
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import torch
from torch.nn.functional import cosine_similarity

from .fetch import DEFAULT_DIR, MODEL, REVISION, WEIGHTS_SHA256, snapshot
from .ops import Ops, benchmark_ops, profile_npu
from .qwen import Qwen, encode, generate, load_reference

# Fixed before measurement. All comparisons use the same tokenized input.
PROMPTS = {
    "extract": "记录：设备为 Atlas A2，任务编号为 NPU-042，状态为完成。只输出任务编号。",
    "translate": "Translate to French. Return only the translation: Good morning.",
    "math": "17 + 25 等于多少？只输出数字。",
    "code": "What does Python print for print(len([3, 1, 4]))? Reply with the number.",
    "json": "将「模型 Qwen3，卡数 1」转换成 JSON，键名使用 model 和 cards。不要解释。",
    "short": "你好！",
    "english": "In one short sentence, why cache keys and values during decoding?",
    "sort": "按升序排列 12, 5, 8, 1。仅用英文逗号分隔答案。",
    "logic": "甲比乙高，乙比丙高。三人中最高的是谁？只回答名字。",
    "context": (
        "请阅读推理服务的交接记录。第一台机器负责预处理，第二台机器运行推理。"
        "周一有人把测试流量发到了预处理服务，周二已经修复。"
        "本周部署版本保持不变，值班人员需要检查推理服务器上的健康接口和模型名称。"
        "推理服务使用端口 8000，监控使用端口 9090。"
        "问题：推理服务使用哪个端口？只回答数字。"
    ),
}


def reference(model, ids):
    taps = []

    def capture(module, inputs, out):
        x = out[0] if isinstance(out, tuple) else out
        taps.append(x[:, -1].detach().float().cpu().clone())

    handles = [block.register_forward_hook(capture) for block in model.model.layers]
    try:
        logits = model(input_ids=ids, use_cache=False, logits_to_keep=1).logits[:, -1]
    finally:
        for h in handles:
            h.remove()
    if len(taps) != len(handles):
        raise RuntimeError("Missing reference layer outputs")
    return logits.float().cpu(), torch.cat(taps)


def compare(expected, actual):
    a, b = expected
    x, y = actual
    if x.shape != a.shape or y.shape != b.shape or not y.size(0):
        raise ValueError("inconsistent trace dimensions")
    if not all(torch.isfinite(t).all() for t in (a, b, x, y)):
        raise ValueError("non-finite scores or layer outputs")
    top = a[0].topk(5).indices.tolist()
    picked = x[0].argmax().item()
    # One relative L2 error for the last hidden vector of each block.
    drift = (y - b).norm(dim=-1) / b.norm(dim=-1).clamp_min(1e-12)
    return {
        "top1": picked == top[0],
        "top5": picked in top,
        "expected_id": top[0],
        "actual_id": picked,
        "max_abs": (x - a).abs().max().item(),
        "cosine": cosine_similarity(a.double(), x.double()).clamp(-1, 1).item(),
        "layer_rel_l2": drift.tolist(),
        "worst_layer": drift.argmax().item() + 1,
    }


def summarize(rows, backend):
    n = len(rows)
    top1 = sum(r["top1"] for r in rows)
    top5 = sum(r["top5"] for r in rows)
    cosine = min(r["cosine"] for r in rows)
    max_abs = max(r["max_abs"] for r in rows)
    limits = (
        {"min_top1": 1.0, "min_cosine": 0.99999, "max_abs": 0.002}
        if backend == "cpu"
        else {"min_top1": 0.90, "min_cosine": 0.98, "max_abs": None}
    )
    return {
        "count": n,
        "top1": top1,
        "top5": top5,
        "min_cosine": cosine,
        "max_abs": max_abs,
        "max_layer_rel_l2": [
            max(col) for col in zip(*(r["layer_rel_l2"] for r in rows), strict=True)
        ],
        "thresholds": limits,
        "passed": top5 == n
        and top1 / n >= limits["min_top1"]
        and cosine >= limits["min_cosine"]
        and (limits["max_abs"] is None or max_abs <= limits["max_abs"]),
    }


def replay(model, ops, ids, steps, rounds):
    """Compare identical teacher-forced decode steps. Never time tokenization or prefill."""

    def sync():
        if ids.device.type == "npu":
            torch.npu.synchronize()

    def timed(seq, cache):
        sync()
        begin = time.perf_counter_ns()
        scores, past, _ = model(seq, ops, cache)
        sync()
        return scores, past, (time.perf_counter_ns() - begin) / 1e6

    # Collect fixed next-token inputs greedily. Continue for the requested
    # length even after EOS, as in an ignore_eos throughput workload.
    prefix = ids
    for _ in range(steps):
        scores, _, _ = model(prefix, ops)
        prefix = torch.cat([prefix, scores.argmax(-1, keepdim=True)], dim=1)
    n = ids.shape[1]
    full, cached = [], []
    hits = 0
    peak = 0.0
    for cycle in range(rounds + 1):
        _, past, _ = model(ids, ops)
        for pos in range(n, n + steps):
            # Alternate order. Both paths see the same fixed prefix.
            if (cycle + pos) % 2:
                a, _, ms_full = timed(prefix[:, : pos + 1], None)
                b, past, ms_cache = timed(prefix[:, pos : pos + 1], past)
            else:
                b, past, ms_cache = timed(prefix[:, pos : pos + 1], past)
                a, _, ms_full = timed(prefix[:, : pos + 1], None)
            if cycle == 0:
                continue
            gap = (a.float() - b.float()).abs().max()
            if not torch.isfinite(gap):
                raise ValueError("non-finite replay logits")
            peak = max(peak, gap.item())
            hits += int(a.argmax().item() == b.argmax().item())
            full.append(ms_full)
            cached.append(ms_cache)
    cached_ms, full_ms = statistics.median(cached), statistics.median(full)
    ok = hits == len(full) and (ids.device.type != "cpu" or peak <= 0.002)
    return {
        "passed": ok,
        "input_tokens": n,
        "step_input_ids": prefix[0, n:].tolist(),
        "rounds": rounds,
        "warmup_rounds": 1,
        "steps": steps,
        "matches": hits,
        "max_abs": peak,
        "kv_bytes_per_token": sum(t.numel() * t.element_size() for pair in past for t in pair)
        // (n + steps),
        "full_ms": full,
        "cached_ms": cached,
        "full_median_ms": full_ms,
        "cached_median_ms": cached_ms,
        "median_ratio": full_ms / cached_ms if ok else None,
    }


def hardware(backend):
    env = {
        "os": platform.system(),
        "arch": platform.machine(),
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "transformers": version("transformers"),
        "threads": torch.get_num_threads(),
    }
    if backend == "npu":
        import torch_npu

        if not torch_npu.npu.is_available():
            raise RuntimeError("Requested Ascend NPU but none is visible")
        torch.npu.set_device(0)
        env.update(device=torch.npu.get_device_name(0), torch_npu=version("torch-npu"))
        if hasattr(torch.npu, "get_cann_version"):
            env["cann"] = str(torch.npu.get_cann_version())
    return env


@torch.inference_mode()
def run(args):
    torch.set_num_threads(args.threads)
    is_npu = args.backend == "npu"
    device, dtype = ("npu:0", torch.bfloat16) if is_npu else ("cpu", torch.float32)
    env = hardware(args.backend)
    snapshot(args.model_dir)
    print(f"{MODEL} | {device} | {dtype} | {len(PROMPTS)} prompts", flush=True)
    hf, tokenizer = load_reference(args.model_dir)
    inputs = {k: encode(tokenizer, p) for k, p in PROMPTS.items()}
    refs = {k: reference(hf, ids) for k, ids in inputs.items()}
    model = Qwen.from_hf(args.model_dir, hf).eval()
    del hf
    model.to(device=device, dtype=dtype)
    plain = Ops()
    target = Ops(fused=is_npu)
    report = {
        "started_at": args.started_at,
        "model": MODEL,
        "revision": REVISION,
        "weights_sha256": WEIGHTS_SHA256,
        "backend": args.backend,
        "dtype": str(dtype).split(".")[-1],
        "environment": env,
        "reference": "Transformers eager FP32 CPU",
        "thinking": False,
        "blocks": len(model.blocks),
        "cases": [],
    }

    def trace(ids, ops):
        scores, _, taps = model(ids, ops, trace=True)
        if scores.device.type != args.backend:
            raise RuntimeError("unexpected output device")
        return scores.float().cpu(), torch.cat(taps).float().cpu()

    for key, ids in inputs.items():
        print(f"  {key:10} {ids.shape[1]:3} input tokens", flush=True)
        seq = ids.to(device)
        actual = trace(seq, target)
        checks = {"hf_to_target": compare(refs[key], actual)}
        if is_npu:
            native = trace(seq, plain)
            checks.update(
                hf_to_native=compare(refs[key], native),
                native_to_fused=compare(native, actual),
            )
        top = actual[0][0].topk(5)
        report["cases"].append(
            {
                "id": key,
                "prompt": PROMPTS[key],
                "input_ids": ids[0].tolist(),
                "top_ids": top.indices.tolist(),
                "top_logits": top.values.tolist(),
                "checks": checks,
            }
        )
    report["summary"] = {
        name: summarize([r["checks"][name] for r in report["cases"]], args.backend)
        for name in report["cases"][0]["checks"]
    }
    for key in ("extract", "math", "json"):
        tokens = list(generate(model, inputs[key].to(device), target, 32, {151645, 151643}))
        report.setdefault("examples", []).append(
            {"id": key, "text": tokenizer.decode(tokens), "token_ids": tokens}
        )
    print("  replay     full prefix vs KV cache", flush=True)
    context = inputs["context"].to(device)
    report["cache"] = replay(model, target, context, args.steps, args.rounds)
    if is_npu:
        report["operators"] = benchmark_ops(device, dtype)
        if args.profile:
            profile_npu(lambda: model(context, target), str(args.out.parent / "profile"))
    report["passed"] = all(c["passed"] for c in report["summary"].values()) and (
        report["cache"]["passed"] and (not is_npu or report["operators"]["passed"])
    )
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("cpu", "npu"), default="cpu")
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_DIR)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--steps", type=int, default=6)
    parser.add_argument("--profile", action="store_true")
    args = parser.parse_args(argv)
    if min(args.threads, args.rounds, args.steps) < 1 or args.steps > 128:
        parser.error("Use positive values and 1 to 128 decode steps")
    if args.profile and args.backend != "npu":
        parser.error("--profile requires --backend npu")
    args.out = args.out or Path(f"artifacts/{args.backend}.json")
    if args.out.suffix != ".json" or args.out.resolve().is_relative_to(
        args.model_dir.resolve()
    ):
        parser.error("Choose an output .json outside the model directory")
    args.started_at = datetime.now(timezone.utc).isoformat()
    try:
        report = run(args)
    except (ImportError, OSError, RuntimeError, ValueError) as exc:
        parser.error(str(exc))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_suffix(".json.tmp")
    tmp.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    tmp.replace(args.out)
    for k, v in report["summary"].items():
        print(
            f"{k} | top1 {v['top1']}/{v['count']} | max abs {v['max_abs']:.6g} | cosine ≥ {v['min_cosine']:.8f}"
        )
    print("KV cache median ratio", report["cache"]["median_ratio"])
    for ex in report["examples"]:
        print(ex["id"], ex["text"])
    print("PASS" if report["passed"] else "FAIL", args.out)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
