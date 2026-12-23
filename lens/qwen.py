"""Inference-only dense Qwen3, with explicit projections, GQA, RoPE and a compact KV cache."""

import json
from pathlib import Path

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .ops import Ops

KV = tuple[Tensor, Tensor]
Cache = tuple[KV, ...]


def rotary(x, cos, sin):
    left, right = x.chunk(2, dim=-1)
    return x * cos + torch.cat((-right, left), dim=-1) * sin


class Decoder(nn.Module):
    def __init__(self, config, state, prefix):
        super().__init__()
        self.head = config["head_dim"]  # independent of hidden_size / num_attention_heads
        self.q_heads = config["num_attention_heads"]
        self.kv_heads = config["num_key_value_heads"]
        self.eps = config["rms_norm_eps"]
        if self.q_heads % self.kv_heads or self.head % 2:
            raise ValueError("GQA needs integral groups and RoPE needs even head_dim")

        def take(name):
            return state[prefix + name + ".weight"].detach()

        # Pack once at load time. No concatenation of projections during generation.
        self.register_buffer("qkv", torch.cat([take(f"self_attn.{s}_proj") for s in "qkv"]))
        self.register_buffer(
            "gate_up", torch.cat([take(f"mlp.{s}_proj") for s in ("gate", "up")])
        )
        self.register_buffer("output", take("self_attn.o_proj"))
        self.register_buffer("down", take("mlp.down_proj"))
        self.register_buffer("q_scale", take("self_attn.q_norm"))
        self.register_buffer("k_scale", take("self_attn.k_norm"))
        self.register_buffer("before_attn", take("input_layernorm"))
        self.register_buffer("before_mlp", take("post_attention_layernorm"))

    def forward(self, x, cos, sin, mask, past: KV | None, ops: Ops):
        b, t, _ = x.shape
        norm = ops.rms_norm(x, self.before_attn, self.eps)
        kv_width = self.kv_heads * self.head
        q, k, v = F.linear(norm, self.qkv).split(
            (self.q_heads * self.head, kv_width, kv_width), dim=-1
        )
        q = ops.rms_norm(q.view(b, t, -1, self.head), self.q_scale, self.eps)
        k = ops.rms_norm(k.view(b, t, -1, self.head), self.k_scale, self.eps)
        q = rotary(q.transpose(1, 2), cos, sin)
        k = rotary(k.transpose(1, 2), cos, sin)
        # A narrow view of packed QKV would retain the entire QKV allocation.
        v = (
            v.view(b, t, -1, self.head)
            .transpose(1, 2)
            .clone(memory_format=torch.contiguous_format)
        )
        if past is not None:
            k = torch.cat([past[0], k], dim=2)
            v = torch.cat([past[1], v], dim=2)
        cache = (k, v)
        groups = self.q_heads // self.kv_heads
        k = k.repeat_interleave(groups, dim=1)
        v = v.repeat_interleave(groups, dim=1)
        logits = (q @ k.transpose(-1, -2)) * (self.head**-0.5)
        if mask is not None:
            logits = logits.masked_fill(mask, torch.finfo(logits.dtype).min)
        attn = F.softmax(logits, dim=-1, dtype=torch.float32).to(q.dtype) @ v
        x = x + F.linear(attn.transpose(1, 2).reshape(b, t, -1), self.output)
        hidden = ops.rms_norm(x, self.before_mlp, self.eps)
        x = x + F.linear(ops.swiglu(F.linear(hidden, self.gate_up)), self.down)
        return x, cache


class Qwen(nn.Module):
    """Single unpadded sequence or equal-length batch. Returns next-token logits only."""

    def __init__(self, config, state, limit=4096):
        super().__init__()
        if (
            config["model_type"] != "qwen3"
            or config.get("attention_bias")
            or config.get("use_sliding_window")
            or config.get("rope_scaling")
            or not config["tie_word_embeddings"]
        ):
            raise ValueError("Expected dense Qwen3 with tied embeddings and default RoPE")
        self.eps = config["rms_norm_eps"]
        self.limit = min(limit, config["max_position_embeddings"])
        self.register_buffer("embed", state["model.embed_tokens.weight"].detach())
        self.register_buffer("scale", state["model.norm.weight"].detach())
        self.blocks = nn.ModuleList(
            Decoder(config, state, f"model.layers.{i}.")
            for i in range(config["num_hidden_layers"])
        )
        d = config["head_dim"]
        inv = 1.0 / (config["rope_theta"] ** (torch.arange(0, d, 2).float() / d))
        angles = torch.outer(torch.arange(self.limit).float(), inv).repeat(1, 2)
        self.register_buffer("cos", angles.cos(), persistent=False)
        self.register_buffer("sin", angles.sin(), persistent=False)

    @classmethod
    def from_hf(cls, root: Path, hf):
        return cls(json.loads((root / "config.json").read_text()), hf.state_dict())

    def forward(self, ids: Tensor, ops: Ops, cache: Cache | None = None, *, trace=False):
        if ids.ndim != 2 or ids.shape[1] == 0:
            raise ValueError("input_ids must be [batch, length>0]")
        if cache is not None and len(cache) != len(self.blocks):
            raise ValueError("KV cache must contain one entry per layer")
        start = cache[0][0].size(2) if cache else 0
        end = start + ids.shape[1]
        if end > self.limit:
            raise ValueError(f"Context exceeds {self.limit} tokens")
        cos, sin = self.cos[start:end], self.sin[start:end]
        mask = None
        if ids.shape[1] > 1:
            positions = torch.arange(end, device=ids.device)
            mask = positions[None, :] > positions[start:, None]
        x = F.embedding(ids, self.embed)
        next_cache, taps = [], []
        for i, layer in enumerate(self.blocks):
            x, pair = layer(x, cos, sin, mask, cache[i] if cache else None, ops)
            next_cache.append(pair)
            if trace:
                taps.append(x[:, -1].clone())
        final = ops.rms_norm(x[:, -1].contiguous(), self.scale, self.eps)
        return F.linear(final, self.embed), tuple(next_cache), taps


def load_reference(root):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        root, local_files_only=True, trust_remote_code=False
    )
    model = AutoModelForCausalLM.from_pretrained(
        root,
        dtype=torch.float32,
        attn_implementation="eager",
        use_safetensors=True,
        local_files_only=True,
        trust_remote_code=False,
    )
    return model.eval(), tokenizer


def encode(tokenizer, prompt):
    data = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=True,
        add_generation_prompt=True,
        enable_thinking=False,
        return_dict=True,
        return_tensors="pt",
    )
    return data["input_ids"]


def generate(model, ids, ops, limit, stop):
    cache = None
    for _ in range(limit):
        scores, cache, _ = model(ids, ops, cache)
        ids = scores.argmax(-1, keepdim=True)
        token = ids.item()
        if token in stop:
            break
        yield token
