"""Audit the published Ascend run offline using only Python and repository JSON."""

import hashlib
import json
import math
import unittest
from pathlib import Path
from statistics import median

RESULTS = Path(__file__).resolve().parents[1] / "results"


def read(name):
    return json.loads((RESULTS / f"{name}.json").read_bytes())


class AscendResultsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cpu = read("cpu")
        cls.npu = read("npu")
        cls.serve = read("serve")
        cls.cases = {case["id"]: case for case in cls.npu["cases"]}

    def test_hardware_and_reference_identity(self):
        runtime = read("runtime")
        for name in ("npu.json", "serve.json"):
            digest = hashlib.sha256((RESULTS / name).read_bytes()).hexdigest()
            self.assertEqual(digest, runtime["results_sha256"][name])
        for record in (self.cpu, self.npu, self.serve, runtime):
            self.assertIs(record["passed"], True)
        self.assertEqual(self.npu["backend"], "npu")
        self.assertEqual(self.npu["dtype"], "bfloat16")
        self.assertEqual(self.npu["environment"]["device"], "Ascend910B2")
        self.assertEqual(
            self.npu["environment"]["torch_npu"], runtime["versions"]["torch-npu"]
        )
        self.assertEqual(runtime["server"]["tensor_parallel_size"], 1)
        self.assertEqual(runtime["server"]["dtype"], self.npu["dtype"])
        self.assertIn(
            "vLLM backend npu vllm_ascend.platform",
            [p["message"] for p in runtime["preflight"]],
        )
        chat = runtime["chat"]
        self.assertEqual(chat["prompt"], self.cases["extract"]["prompt"])
        self.assertEqual((chat["http_status"], chat["text"]), (200, "NPU-042"))
        self.assertIs(chat["exact_match"], True)
        self.assertEqual(self.npu["reference"], "Transformers eager FP32 CPU")
        self.assertEqual(self.npu["model"], "Qwen/Qwen3-0.6B")
        self.assertEqual(self.serve["reference"]["backend"], "npu")
        for key in ("model", "revision", "weights_sha256"):
            for record in (self.npu, self.serve["reference"], runtime["snapshot"]):
                self.assertEqual(record[key], self.cpu[key], key)

    def test_three_paths_over_ten_prompts_and_28_layers(self):
        self.assertEqual(self.npu["blocks"], 28)
        self.assertEqual(len(self.npu["cases"]), 10)
        self.assertEqual(len(self.cases), 10)
        paths = {"hf_to_target", "hf_to_native", "native_to_fused"}
        self.assertEqual(set(self.npu["summary"]), paths)
        for case, cpu in zip(self.npu["cases"], self.cpu["cases"], strict=True):
            for field in ("id", "prompt", "input_ids"):
                self.assertEqual(case[field], cpu[field])
            self.assertEqual(set(case["checks"]), paths)
            self.assertEqual((len(case["top_ids"]), len(case["top_logits"])), (5, 5))
            self.assertEqual(len(set(case["top_ids"])), 5)
            self.assertEqual(case["top_logits"], sorted(case["top_logits"], reverse=True))
            winner = cpu["checks"]["hf_to_target"]["expected_id"]
            self.assertEqual(case["top_ids"][0], winner)
            for name, check in case["checks"].items():
                with self.subTest(prompt=case["id"], path=name):
                    self.assertEqual(check["expected_id"], winner)
                    self.assertEqual(check["actual_id"], winner)
                    self.assertIs(check["top1"], True)
                    self.assertIs(check["top5"], True)
                    self.assertTrue(0.98 <= check["cosine"] <= 1)
                    self.assertTrue(0 <= check["max_abs"] < math.inf)
                    drift = check["layer_rel_l2"]
                    self.assertEqual(len(drift), 28)
                    self.assertTrue(all(0 <= v < math.inf for v in drift))
                    self.assertEqual(check["worst_layer"], drift.index(max(drift)) + 1)
        for name, summary in self.npu["summary"].items():
            checks = [case["checks"][name] for case in self.cases.values()]
            self.assertEqual(
                summary["thresholds"], {"min_top1": 0.9, "min_cosine": 0.98, "max_abs": None}
            )
            for key in ("count", "top1", "top5"):
                self.assertEqual(summary[key], 10)
            self.assertEqual(summary["min_cosine"], min(r["cosine"] for r in checks))
            self.assertEqual(summary["max_abs"], max(r["max_abs"] for r in checks))
            peaks = [max(r["layer_rel_l2"][i] for r in checks) for i in range(28)]
            self.assertEqual(summary["max_layer_rel_l2"], peaks)
            self.assertIs(summary["passed"], True)

    def test_cann_shapes_and_operator_ratios(self):
        ops = self.npu["operators"]
        self.assertIs(ops["passed"], True)
        self.assertEqual((ops["device"], ops["dtype"]), ("npu:0", "bfloat16"))
        self.assertEqual((ops["warmup"], ops["iterations"]), (3, 20))
        expected = [
            (phase, op, [1, tokens, *tail])
            for phase, tokens in (("prefill", 128), ("decode", 1))
            for op, tail in (
                ("rms_norm", [1024]),
                ("rms_norm", [16, 128]),
                ("swiglu", [6144]),
            )
        ]
        actual = [(r["phase"], r["op"], r["shape"]) for r in ops["cases"]]
        self.assertCountEqual(actual, expected)
        for row in ops["cases"]:
            # Per-element allclose was evaluated on device outputs during the run.
            self.assertIs(row["passed"], True)
            self.assertEqual((row["rtol"], row["atol"]), (0.016, 0.003))
            self.assertTrue(0 <= row["mean_abs_error"] <= row["max_abs_error"] <= 0.0625)
            native, fused = row["native_median_us"], row["fused_median_us"]
            self.assertTrue(0 < fused < native < math.inf)
            self.assertEqual(row["speedup"], native / fused)

    def test_kv_bytes_and_decode_replay(self):
        cache = self.npu["cache"]
        self.assertIs(cache["passed"], True)
        self.assertEqual(cache["input_tokens"], len(self.cases["context"]["input_ids"]))
        self.assertEqual(cache["step_input_ids"], self.cpu["cache"]["step_input_ids"])
        self.assertEqual(len(cache["step_input_ids"]), cache["steps"])
        self.assertEqual((cache["warmup_rounds"], cache["rounds"], cache["steps"]), (1, 3, 6))
        self.assertEqual(cache["matches"], 18)
        self.assertEqual(cache["max_abs"], 0.0)
        # K and V, 28 layers, 8 KV heads, 128 values per head, 2 bytes per BF16.
        self.assertEqual(cache["kv_bytes_per_token"], 2 * 28 * 8 * 128 * 2)
        for mode in ("full", "cached"):
            times = cache[f"{mode}_ms"]
            self.assertEqual(len(times), 18)
            self.assertTrue(all(0 < v < math.inf for v in times))
            self.assertEqual(cache[f"{mode}_median_ms"], median(times))
        self.assertEqual(
            cache["median_ratio"], median(cache["full_ms"]) / median(cache["cached_ms"])
        )

    def test_service_first_tokens_match_fused_rankings(self):
        alignment = self.serve["alignment"]
        self.assertIs(alignment["passed"], True)
        self.assertCountEqual([r["id"] for r in alignment["cases"]], self.cases.keys())
        for row in alignment["cases"]:
            case = self.cases[row["id"]]
            self.assertNotIn("error", row)
            self.assertEqual(row["input_tokens"], len(case["input_ids"]))
            self.assertIs(row["prompt"], True)
            self.assertEqual(row["expected"], case["top_ids"][0])
            self.assertIs(row["top1"], row["actual"] == case["top_ids"][0])
            self.assertIs(row["top5"], row["actual"] in case["top_ids"][:5])
        for key in ("prompt", "top1", "top5"):
            hits = sum(row[key] for row in alignment["cases"])
            self.assertEqual(hits, 10)
            self.assertEqual(alignment[f"{key}_rate"], hits / 10)

    def check_stream(self, row, index):
        case = self.npu["cases"][index % 10]
        self.assertNotIn("error", row)
        self.assertEqual(row["id"], case["id"])
        self.assertEqual(row["input_tokens"], len(case["input_ids"]))
        self.assertEqual(row["tokens"], 32)
        remaining = row["tokens"] - row["first_chunk_tokens"]
        self.assertTrue(0 < remaining < 32)
        ttft, end = row["ttft_ms"], row["e2e_ms"]
        self.assertTrue(0 < ttft < end <= row["elapsed_ms"] < math.inf)
        tpot = (end - ttft) / remaining
        self.assertAlmostEqual(row["tpot_ms"], tpot)
        self.assertIs(row["met_slo"], ttft <= 1000 and tpot <= 100)

    def test_streaming_samples_slo_percentiles_and_throughput(self):
        settings = self.serve["settings"]
        self.assertEqual(settings["concurrency"], [1, 4])
        self.assertEqual(
            self.serve["thresholds"],
            {"prompt": 1, "top1": 0.9, "top5": 1, "errors": 0, "slo_rate": 0.9},
        )
        self.assertEqual(
            (settings["warmup"], settings["requests"], settings["max_tokens"]), (2, 12, 32)
        )
        self.assertEqual((settings["ttft_ms"], settings["tpot_ms"]), (1000, 100))
        runs = self.serve["runs"]
        self.assertEqual([run["concurrency"] for run in runs], [1, 4])
        for run in runs:
            with self.subTest(concurrency=run["concurrency"]):
                self.assertIs(run["passed"], True)
                for group, count in (("warmup", 2), ("samples", 12)):
                    self.assertEqual(len(run[group]), count)
                    for i, row in enumerate(run[group]):
                        self.check_stream(row, i)
                samples = run["samples"]
                good = sum(row["met_slo"] for row in samples)
                self.assertEqual((run["successful"], run["failed"], good), (12, 0, 12))
                self.assertEqual(run["slo_rate"], good / len(samples))
                seconds = run["duration_s"]
                self.assertTrue(0 < seconds < math.inf)
                self.assertLessEqual(
                    sum(r["elapsed_ms"] for r in samples), seconds * 1000 * run["concurrency"]
                )
                tokens = sum(r["tokens"] for r in samples)
                self.assertEqual(tokens, 384)
                self.assertEqual(run["output_tokens_per_s"], tokens / seconds)
                self.assertEqual(run["requests_per_s"], len(samples) / seconds)
                self.assertEqual(run["goodput_rps"], good / seconds)
                for metric in ("ttft_ms", "tpot_ms", "e2e_ms"):
                    # Nearest ranks among 12 measured requests are 6 and 12.
                    ordered = sorted(r[metric] for r in samples)
                    self.assertEqual(run[metric], {"p50": ordered[5], "p95": ordered[11]})
        rates = [run["output_tokens_per_s"] for run in runs]
        self.assertEqual([round(rate, 2) for rate in rates], [16.48, 58.26])
        self.assertEqual(round(rates[1] / rates[0], 2), 3.54)


if __name__ == "__main__":
    unittest.main()
