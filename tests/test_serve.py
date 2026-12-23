"""Protocol fixtures only. No model, NPU or vLLM installation required."""

import io
import json
import os
import tempfile
import threading
import unittest
from contextlib import redirect_stdout
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

from lens import serve

CASE = {"id": "demo", "input_ids": [1, 9], "top_ids": [8, 1, 2, 3, 4]}
MODEL = "ascend-lens"


def event(chunk, finish=None):
    choice = {"text": "", "index": 0, "token_ids": chunk, "finish_reason": finish}
    return "data: " + json.dumps({"model": MODEL, "choices": [choice]}) + "\r\n\r\n"


def trailer(tokens=4):
    usage = {"prompt_tokens": 2, "completion_tokens": tokens}
    meta = {"model": MODEL, "choices": [], "usage": usage}
    return "data: " + json.dumps(meta) + "\n\ndata: [DONE]\n\n"


class MetricTests(unittest.TestCase):
    def test_multi_token_chunks_and_empty_keepalive(self):
        data = (
            ": heartbeat\n\n"
            + event([])
            + event([8, 9])
            + event([2, 3], "length")
            + trailer()
        )
        with patch.object(serve, "perf_counter", side_effect=[1.20, 1.26]):
            m = serve.measure(io.StringIO(data), 1, MODEL, 2, 4)
        self.assertAlmostEqual(m["ttft_ms"], 200)
        self.assertAlmostEqual(m["tpot_ms"], 30)
        self.assertAlmostEqual(m["e2e_ms"], 260)
        self.assertEqual(m["tokens"], 4)

    def test_single_event_has_no_observable_decode_interval(self):
        s = io.StringIO(event([8, 9], "stop") + trailer(2))
        self.assertIsNone(serve.measure(s, 0, MODEL, 2, 4)["tpot_ms"])
        self.assertEqual(serve.percentiles([None, None]), {"p50": None, "p95": None})
        self.assertEqual(serve.percentiles([None, 9, 3, 5]), {"p50": 5, "p95": 9})

    def test_error_truncation_and_bad_counts(self):
        valid = event([8, 9], "stop")
        for data in (
            valid + "data: [DONE]\n\n",
            valid + trailer(2).split("[DONE]")[0],
            valid + trailer(3),
            'data: {"error":{"message":"oops"}}\n\ndata: [DONE]\n\n',
            event([1, 2], "error") + trailer(2),
        ):
            with self.subTest(data=data), self.assertRaises(ValueError):
                serve.measure(io.StringIO(data), 0, MODEL, 2, 4)

    def test_top5_can_match_while_top1_differs(self):
        item = {"prompt_token_ids": [1, 9], "token_ids": [4], "finish_reason": "length"}
        check = serve.check_first({"model": MODEL, "choices": [item]}, MODEL, CASE)
        self.assertTrue(check["top5"])
        self.assertFalse(check["top1"])


class FixtureHandler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.requests.append((self.path, req))
        if req["stream"]:
            data = event([8]) + event([7, 6, 5], "length") + trailer()
            if self.server.truncate:
                data = data.split("data: [DONE]")[0]
            mime = "text/event-stream; charset=utf-8"
        else:
            choice = {
                "prompt_token_ids": self.server.prompt,
                "token_ids": [8],
                "index": 0,
                "finish_reason": "length",
            }
            data = json.dumps({"model": MODEL, "choices": [choice]})
            mime = "application/json"
        self.send_response(200)
        self.send_header("Content-Type", mime)
        self.end_headers()
        self.wfile.write(data.encode())


class EndpointTests(unittest.TestCase):
    def setUp(self):
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), FixtureHandler)
        self.server.requests = []
        self.server.prompt = CASE["input_ids"]
        self.server.truncate = False
        thread = threading.Thread(target=self.server.serve_forever, args=(0.01,))
        thread.start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(thread.join)
        self.addCleanup(self.server.shutdown)

    def invoke(self, *extra):
        with tempfile.TemporaryDirectory() as d:
            ref, out = Path(d) / "cpu.json", Path(d) / "artifacts/serve.json"
            ref.write_text(
                json.dumps(
                    {
                        "model": "Qwen/Qwen3-0.6B",
                        "revision": "test",
                        "weights_sha256": "0" * 64,
                        "backend": "cpu",
                        "passed": True,
                        "cases": [CASE],
                    }
                ),
                encoding="utf-8",
            )
            argv = [
                "--reference",
                str(ref),
                "--out",
                str(out),
                "--base-url",
                f"http://127.0.0.1:{self.server.server_port}/v1/",
                "--concurrency",
                "1,2",
                "--requests",
                "2",
                "--warmup",
                "1",
                "--max-tokens",
                "4",
                "--tpot-ms",
                "5000",
                "--ttft-ms",
                "5000",
                *extra,
            ]
            with (
                patch.dict(os.environ, VLLM_API_KEY="fixture"),
                redirect_stdout(io.StringIO()),
            ):
                rc = serve.main(argv)
            return rc, json.loads(out.read_text(encoding="utf-8"))

    def test_protocol_and_warmup_exclusion(self):
        rc, report = self.invoke()
        self.assertEqual(rc, 0, report)
        self.assertEqual(report["reference"]["backend"], "cpu")
        self.assertEqual(len(self.server.requests), 7)
        self.assertEqual(len({r["cache_salt"] for _, r in self.server.requests}), 7)
        for path, req in self.server.requests:
            self.assertEqual(path, "/v1/completions")
            self.assertEqual(req["prompt"], CASE["input_ids"])
            self.assertEqual(req["max_tokens"], 4 if req["stream"] else 1)
            self.assertTrue(req["return_token_ids"])
            self.assertFalse(req["add_special_tokens"])
            if req["stream"]:
                self.assertTrue(req["stream_options"]["include_usage"])
        for run in report["runs"]:
            self.assertEqual(run["successful"], 2)
            self.assertAlmostEqual(run["goodput_rps"] * run["duration_s"], 2)
            self.assertAlmostEqual(run["output_tokens_per_s"] * run["duration_s"], 8)

    def test_failed_alignment_skips_load(self):
        self.server.prompt = [1]
        rc, report = self.invoke()
        self.assertEqual(rc, 1)
        self.assertEqual(report["alignment"]["prompt_rate"], 0)
        self.assertEqual(report["runs"], [])
        self.assertEqual(len(self.server.requests), 1)

    def test_broken_stream_is_counted(self):
        self.server.truncate = True
        rc, report = self.invoke()
        self.assertEqual(rc, 1)
        self.assertEqual(report["runs"][0]["failed"], 2)
        self.assertEqual(report["runs"][0]["output_tokens_per_s"], 0)

    def test_latency_violation_fails_even_when_http_succeeds(self):
        rc, report = self.invoke("--ttft-ms", "0.000001")
        self.assertEqual(rc, 1)
        self.assertEqual(report["runs"][0]["failed"], 0)
        self.assertEqual(report["runs"][0]["goodput_rps"], 0)
