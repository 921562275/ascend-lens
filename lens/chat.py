"""Run a single greedy completion using the packed decoder, entirely offline."""

import argparse
from pathlib import Path

import torch

from .fetch import DEFAULT_DIR, snapshot
from .ops import Ops
from .qwen import Qwen, encode, generate, load_reference


@torch.inference_mode()
def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("prompt")
    p.add_argument("--backend", choices=["cpu", "npu", "cann"], default="cpu")
    p.add_argument("--model-dir", type=Path, default=DEFAULT_DIR)
    p.add_argument("--max-tokens", type=int, default=48)
    args = p.parse_args(argv)
    if not args.prompt.strip() or args.max_tokens < 1:
        p.error("Provide a prompt and positive token limit")
    device, dtype = "cpu", torch.float32
    try:
        if args.backend != "cpu":
            import torch_npu

            if not torch_npu.npu.is_available():
                p.error("NPU requested but unavailable")
            device, dtype = "npu:0", torch.bfloat16
        snapshot(args.model_dir)
        hf, tokenizer = load_reference(args.model_dir)
        ids = encode(tokenizer, args.prompt).to(device)
        model = Qwen.from_hf(args.model_dir, hf).eval().to(device=device, dtype=dtype)
        del hf
        if ids.shape[1] + args.max_tokens > model.limit:
            p.error("Reduce prompt or token limit to fit 4096 tokens")
        ops = Ops(fused=args.backend == "cann")
        result = list(generate(model, ids, ops, args.max_tokens, {151645, 151643}))
        print(tokenizer.decode(result, skip_special_tokens=True))
    except (ImportError, RuntimeError, ValueError, OSError) as e:
        p.error(str(e))


if __name__ == "__main__":
    main()
