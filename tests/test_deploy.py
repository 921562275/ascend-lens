"""Exercise orchestration without talking to Docker, an NPU or a real endpoint."""

import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from lens.fetch import MODEL, REVISION, WEIGHTS_SHA256

ROOT = Path(__file__).resolve().parents[1]


class DeployTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.repo = Path(tmp.name).resolve() / "checkout with spaces"
        (self.repo / "deploy").mkdir(parents=True)
        shutil.copy(ROOT / "deploy/atlas.sh", self.repo / "deploy")
        self.log = self.repo / "commands"
        docker = self.repo / "docker"
        docker.write_text(
            """#!/bin/bash
echo "$*" >> "$LOG"
case "$1" in
  container) echo "$CID" ;;
  inspect)
    case "$3" in
      *Labels*) echo "$OWNER" ;;
      *Running*) echo "$LIVE" ;;
    esac ;;
  exec)
    if [[ $4 == -c && -n $RUN_PYTHON ]]; then "$RUN_PYTHON" -B -c "$5"; fi ;;
  logs|stop|rm) ;;
  *) exit 72 ;;
esac
"""
        )
        docker.chmod(0o700)

    def atlas(self, *args, ok=True, **overrides):
        env = {
            "PATH": f"{self.repo}:/usr/bin:/bin",
            "LOG": str(self.log),
            "CID": "abc123",
            "LIVE": "true",
            "OWNER": f"{os.getuid()}:{self.repo}",
            **overrides,
        }
        result = subprocess.run(
            ["bash", "deploy/atlas.sh", *args],
            cwd=self.repo,
            env=env,
            capture_output=True,
            text=True,
            timeout=10,
        )
        self.assertEqual(result.returncode == 0, ok, result.stderr)
        return result.stdout

    def test_preview_is_offline_and_ordered(self):
        out = self.atlas("plan", "--profile", PORT="8888", NPU_ID="2")
        self.assertFalse(self.log.exists())
        self.assertFalse((self.repo / "artifacts").exists())
        for flag in (
            "127.0.0.1:8888:8000",
            "--device /dev/davinci2",
            "--dtype bfloat16",
            "--enforce-eager",
            "artifacts/npu.json --profile",
            "Qwen3-0.6B:/model:ro",
        ):
            self.assertIn(flag, out)
        self.assertNotIn("--privileged", out)
        self.assertLess(out.index("lens.verify"), out.index("vllm serve"))
        self.assertLess(out.index("vllm serve"), out.index("-m lens.serve"))

    def test_invalid_options_never_reach_docker(self):
        self.atlas("plan", ok=False, NPU_ID="../1")
        self.atlas("plan", ok=False, PORT="65536")
        self.atlas("up", "--profile", ok=False)
        self.assertFalse(self.log.exists())

    def test_reject_foreign_or_stopped_service(self):
        self.atlas("down", ok=False, OWNER="another checkout")
        self.atlas("bench", ok=False, OWNER="")
        self.atlas("bench", ok=False, LIVE="false")
        calls = self.log.read_text()
        self.assertIn("logs --tail 60 abc123", calls)
        self.assertNotIn("stop ", calls)
        self.assertNotIn("rm ", calls)
        self.assertNotIn("exec ", calls)

    def test_bench_and_down_use_owned_id(self):
        self.atlas("bench")
        self.atlas("down")
        self.atlas("down", CID="")
        calls = self.log.read_text()
        self.assertIn("exec abc123 python3 -m lens.serve", calls)
        self.assertEqual(calls.count("stop --time 30 abc123"), 1)
        self.assertEqual(calls.count("rm abc123"), 1)

    def test_gate_requires_passing_npu_report_for_pinned_snapshot(self):
        report = self.repo / "artifacts/npu.json"
        report.parent.mkdir()
        valid = {
            "model": MODEL,
            "revision": REVISION,
            "weights_sha256": WEIGHTS_SHA256,
            "backend": "npu",
            "passed": True,
            "cases": [{"id": "a", "input_ids": [0], "top_ids": [1, 2, 3, 4, 5]}],
        }
        for fields in ({"backend": "cpu"}, {"passed": False}, {"revision": "stale"}, {}):
            with self.subTest(fields=fields):
                report.write_text(json.dumps(valid | fields))
                self.atlas(
                    "bench", ok=not fields, RUN_PYTHON=sys.executable, PYTHONPATH=str(ROOT)
                )
        self.assertEqual(self.log.read_text().count("-m lens.serve"), 1)
