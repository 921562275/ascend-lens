"""Check raw token parity and benchmark a vLLM completions endpoint."""

import argparse
import json
import math
import os
import secrets
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from datetime import datetime, timezone
from http.client import HTTPConnection, HTTPException, HTTPSConnection
from io import TextIOWrapper
from pathlib import Path
from time import perf_counter
from urllib.parse import urlsplit

REFERENCE_FIELDS = ("backend", "model", "revision", "weights_sha256")
MIN_TOP1 = 0.9
MIN_SLO = 0.9


def token_ids(value):
    if not isinstance(value, list) or any(type(t) is not int or t < 0 for t in value):
        raise ValueError("expected a list of nonnegative integer token IDs")
    return value


def load_reference(path):
    ref = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(ref, dict) or ref.get("passed") is not True:
        raise ValueError("reference must have passed its own checks")
    if any(not ref.get(key) for key in REFERENCE_FIELDS) or ref["backend"] not in (
        "cpu",
        "npu",
    ):
        raise ValueError(
            "reference needs backend (cpu/npu), model, revision and weights_sha256"
        )
    if not isinstance(ref.get("cases"), list) or not ref["cases"]:
        raise ValueError("empty reference cases")
    seen = set()
    for case in ref["cases"]:
        if (
            not isinstance(case, dict)
            or not isinstance(case.get("id"), str)
            or not case["id"]
        ):
            raise ValueError("missing case ID")
        if case["id"] in seen or not token_ids(case.get("input_ids")):
            raise ValueError("duplicate case ID or empty prompt")
        seen.add(case["id"])
        top = token_ids(case.get("top_ids"))[:5]
        if len(set(top)) != 5:
            raise ValueError("each case needs at least five distinct ranked token IDs")
    return ref


def events(lines):
    """Parse the data fields of a UTF-8 text/event-stream, one event at a time."""
    data = []
    for raw in lines:
        line = raw.rstrip("\r\n")
        if not line:
            if data:
                yield "\n".join(data)
                data.clear()
            continue
        field, _, value = line.partition(":")
        if field == "data":
            data.append(value.removeprefix(" "))
    raise ValueError("stream ended before [DONE]")


def choices(frame, model):
    if not isinstance(frame, dict) or "error" in frame:
        raise ValueError("server error or malformed response")
    if frame.get("model") != model:
        raise ValueError("unexpected served model")
    items = frame.get("choices")
    if (
        not isinstance(items, list)
        or len(items) > 1
        or (items and not isinstance(items[0], dict))
    ):
        raise ValueError("malformed choices")
    return items


def measure(lines, start, model, prompt_len, limit):
    first = last = None
    count = first_size = 0
    finish = usage = None
    for data in events(lines):
        if data == "[DONE]":
            break
        frame = json.loads(data)
        items = choices(frame, model)
        if not items:
            if not finish or usage is not None:
                raise ValueError("unexpected usage event")
            usage = frame.get("usage")
            continue
        if finish:
            raise ValueError("tokens after finish_reason")
        item = items[0]
        chunk = token_ids(item.get("token_ids", []))
        if chunk:
            last = perf_counter()
            if first is None:
                first, first_size = last, len(chunk)
            count += len(chunk)
        finish = item.get("finish_reason")
    if not count or count > limit or finish not in ("stop", "length"):
        raise ValueError("empty, oversized or unfinished generation")
    if (
        not isinstance(usage, dict)
        or type(usage.get("completion_tokens")) is not int
        or type(usage.get("prompt_tokens")) is not int
        or usage.get("completion_tokens") != count
        or usage.get("prompt_tokens") != prompt_len
    ):
        raise ValueError("missing usage or token count mismatch")
    # A single event can carry multiple IDs. No per-token interval is
    # observable if the entire output arrived in the first event.
    remaining = count - first_size
    return {
        "tokens": count,
        "first_chunk_tokens": first_size,
        "ttft_ms": (first - start) * 1000,
        "e2e_ms": (last - start) * 1000,
        "tpot_ms": (last - first) * 1000 / remaining if remaining else None,
    }


def check_first(frame, model, case):
    items = choices(frame, model)
    if not items or items[0].get("finish_reason") not in ("stop", "length"):
        raise ValueError("missing completion")
    prompt = token_ids(items[0].get("prompt_token_ids"))
    output = token_ids(items[0].get("token_ids"))
    if len(output) != 1:
        raise ValueError("expected one output token")
    top = case["top_ids"][:5]
    return {
        "prompt": prompt == case["input_ids"],
        "expected": top[0],
        "actual": output[0],
        "top1": output[0] == top[0],
        "top5": output[0] in top,
    }


def request(args, case, *, stream):
    url = urlsplit(args.base_url)
    connection = HTTPSConnection if url.scheme == "https" else HTTPConnection
    headers = {"Content-Type": "application/json"}
    if key := os.environ.get("VLLM_API_KEY"):
        headers["Authorization"] = f"Bearer {key}"
    body = {
        "model": args.model,
        "prompt": case["input_ids"],
        "temperature": 0,
        "add_special_tokens": False,
        "return_token_ids": True,
        "max_tokens": args.max_tokens if stream else 1,
        "stream": stream,
        "cache_salt": secrets.token_urlsafe(32),
    }
    if stream:
        body.update(stream_options={"include_usage": True}, ignore_eos=True)
    payload = json.dumps(body).encode()
    sample = {"id": case["id"], "input_tokens": len(body["prompt"])}
    start = perf_counter()
    try:
        with closing(connection(url.hostname, url.port, timeout=args.timeout)) as client:
            client.request("POST", url.path.rstrip("/") + "/completions", payload, headers)
            with client.getresponse() as response:
                if response.status != 200:
                    raise ValueError(f"HTTP {response.status}")
                if stream:
                    if response.headers.get_content_type() != "text/event-stream":
                        raise ValueError("expected text/event-stream")
                    with TextIOWrapper(response, encoding="utf-8-sig") as lines:
                        result = measure(
                            lines,
                            start,
                            args.model,
                            sample["input_tokens"],
                            args.max_tokens,
                        )
                    result["met_slo"] = (
                        result["ttft_ms"] <= args.ttft_ms
                        and result["tpot_ms"] is not None
                        and result["tpot_ms"] <= args.tpot_ms
                    )
                else:
                    result = check_first(json.load(response), args.model, case)
                sample.update(result)
    except (HTTPException, OSError, ValueError) as exc:
        message = f"{type(exc).__name__}: {exc}"
        sample["error"] = message.replace(key, "[redacted]") if key else message
    sample["elapsed_ms"] = (perf_counter() - start) * 1000
    return sample


def percentiles(values):
    ordered = sorted(v for v in values if v is not None)
    return {
        f"p{p}": ordered[math.ceil(p * len(ordered) / 100) - 1] if ordered else None
        for p in (50, 95)
    }


def benchmark(args, cases, concurrency):
    def worker(i):
        return request(args, cases[i % len(cases)], stream=True)

    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        warmup = list(pool.map(worker, range(args.warmup)))
        start = perf_counter()
        samples = list(pool.map(worker, range(args.requests)))
        seconds = perf_counter() - start
    ok = [r for r in samples if "error" not in r]
    good = sum(r["met_slo"] for r in ok)
    warmup_failed = any("error" in r for r in warmup)
    return {
        "concurrency": concurrency,
        "duration_s": seconds,
        "successful": len(ok),
        "failed": len(samples) - len(ok),
        "output_tokens_per_s": sum(r["tokens"] for r in ok) / seconds,
        "requests_per_s": len(ok) / seconds,
        "goodput_rps": good / seconds,
        "slo_rate": good / len(samples),
        **{key: percentiles(r[key] for r in ok) for key in ("ttft_ms", "tpot_ms", "e2e_ms")},
        "passed": not warmup_failed
        and len(ok) == len(samples)
        and good / len(samples) >= MIN_SLO,
        "warmup": warmup,
        "samples": samples,
    }


def evaluate(args, ref):
    report = {
        "started_at": datetime.now(timezone.utc).isoformat(),
        "model": args.model,
        "reference": {k: ref[k] for k in REFERENCE_FIELDS},
        "settings": {
            k: getattr(args, k)
            for k in (
                "requests",
                "concurrency",
                "warmup",
                "max_tokens",
                "timeout",
                "ttft_ms",
                "tpot_ms",
            )
        },
        "thresholds": {
            "prompt": 1,
            "top1": MIN_TOP1,
            "top5": 1,
            "slo_rate": MIN_SLO,
            "errors": 0,
        },
    }
    cases = ref["cases"]
    checks = [request(args, case, stream=False) for case in cases]
    rates = {
        f"{key}_rate": sum(c.get(key, False) for c in checks) / len(checks)
        for key in ("prompt", "top1", "top5")
    }
    aligned = (
        rates["prompt_rate"] == rates["top5_rate"] == 1 and rates["top1_rate"] >= MIN_TOP1
    )
    report["alignment"] = {**rates, "cases": checks, "passed": aligned}
    runs = [benchmark(args, cases, c) for c in args.concurrency] if aligned else []
    report["runs"] = runs
    report["passed"] = aligned and all(run["passed"] for run in runs)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--model", default="ascend-lens")
    parser.add_argument(
        "--concurrency", default="1,4", type=lambda s: [int(i) for i in s.split(",")]
    )
    parser.add_argument("--requests", type=int, default=12)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--max-tokens", type=int, default=32)
    parser.add_argument(
        "--timeout", type=float, default=120, help="Socket timeout in seconds"
    )
    parser.add_argument("--ttft-ms", type=float, default=1000, help="First-token SLO")
    parser.add_argument("--tpot-ms", type=float, default=100, help="Decode SLO")
    args = parser.parse_args(argv)
    if (
        args.warmup < 0
        or args.max_tokens < 2
        or not all(1 <= c <= args.requests for c in args.concurrency)
    ):
        parser.error("require warmup >= 0, max-tokens >= 2 and 1 <= concurrency <= requests")
    if any(
        not math.isfinite(n) or n <= 0 for n in (args.ttft_ms, args.tpot_ms, args.timeout)
    ):
        parser.error("latency targets and timeout must be positive finite numbers")
    if args.reference.resolve() == args.out.resolve():
        parser.error("output must differ from reference")
    try:
        url = urlsplit(args.base_url)
        if (
            url.scheme not in ("http", "https")
            or not url.hostname
            or url.username is not None
            or url.query
            or url.fragment
        ):
            parser.error(
                "expected an HTTP(S) base URL without credentials, query or fragment"
            )
        report = evaluate(args, load_reference(args.reference))
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    alignment = report["alignment"]
    print(
        f"Top-1 {alignment['top1_rate']:.1%} | Top-5 {alignment['top5_rate']:.1%} "
        f"| prompt {alignment['prompt_rate']:.1%}"
    )
    for check in alignment["cases"]:
        if "error" in check:
            print(f"{check['id']}  {check['error']}")
    for row in report["runs"]:
        tail = []
        for metric in ("ttft", "tpot", "e2e"):
            value = row[f"{metric}_ms"]["p95"]
            label = "N/A" if value is None else f"{value:.2f} ms"
            tail.append(f"{metric.upper()} {label}")
        print(
            f"c={row['concurrency']}  {row['output_tokens_per_s']:.2f} tok/s  "
            f"{row['goodput_rps']:.2f} good req/s  SLO {row['slo_rate']:.1%}  "
            f"errors {row['failed']}\n    p95  " + "  ".join(tail)
        )
    print("PASS" if report["passed"] else "FAIL", args.out)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
