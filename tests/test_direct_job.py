"""Local tests. No network calls, real cloud services or hardware required."""

import contextlib
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import direct_job as d


class DirectTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        self.out = self.tmp / "evidence"
        self.args = SimpleNamespace(
            out=self.out,
            model_dir=self.tmp / "model",
            minutes=5,
            verify_only=False,
            profile=False,
            source=None,
        )
        self.job = d.Job(self.args)

    def run_job(self, *args):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            result = d.main(["--out", str(self.out), *args])
        return result, buf.getvalue()

    def test_dry_plan_cannot_look_like_a_result(self):
        rc, out = self.run_job("--dry-run", "--profile")
        self.assertEqual(rc, 0)
        self.assertIn("DRY RUN", out)
        self.assertIn("--backend npu", out)
        self.assertIn("--profile", out)
        self.assertIn("vllm.entrypoints.cli.main serve", out)
        self.assertIn("lens.serve", out)
        self.assertIn("does not release", out)
        self.assertNotIn("PASS", out)
        self.assertFalse(self.out.exists())
        _, out = self.run_job("--dry-run", "--verify-only")
        self.assertNotIn("vllm.entrypoints.cli.main serve", out)

    def test_malformed_arguments_and_overwrites(self):
        self.out.mkdir()
        for args in ((), ("--model-dir", str(self.tmp)), ("--minutes", "0")):
            with (
                self.subTest(args=args),
                contextlib.redirect_stderr(io.StringIO()),
                self.assertRaises(SystemExit),
            ):
                self.run_job(*args)
        self.assertEqual(list(self.out.iterdir()), [])

    def test_probe_then_snapshot_then_verify(self):
        rc, preview = self.run_job("--dry-run", "--source", "ms")
        self.assertEqual(rc, 0)
        self.assertLess(preview.index("_probe"), preview.index("lens.fetch"))
        self.assertLess(preview.index("lens.fetch"), preview.index("lens.verify"))
        self.assertIn("--source ms", preview)
        self.assertIn("--check", self.job.commands()["snapshot"])

    def test_evidence_only_archives_current_allowed_files_once(self):
        self.out.mkdir()
        (self.out / "status.json").write_text('{"passed": false}')
        (self.out / "unrelated").write_text("private")
        (self.out / "server.log").symlink_to(self.out / "unrelated")
        with contextlib.redirect_stdout(io.StringIO()):
            d.archive(self.out)
        with zipfile.ZipFile(self.out.with_suffix(".zip")) as z:
            self.assertEqual(z.namelist(), ["status.json"])
            self.assertIsNone(z.testzip())
        with self.assertRaises(FileExistsError):
            d.archive(self.out)

    def test_no_device_exits_before_verify(self):
        shutil.copy(d.__file__, self.tmp / "direct_job.py")
        (self.tmp / "lens").mkdir()
        (self.tmp / "lens/verify.py").write_text("raise AssertionError('must not execute')")
        (self.tmp / "torch.py").write_text("raise ImportError('no hardware packages')")
        result = subprocess.run(
            [
                sys.executable,
                "direct_job.py",
                "--out",
                "evidence",
                "--verify-only",
                "--source",
                "ms",
            ],
            cwd=self.tmp,
            env=dict(os.environ, PATH=""),
            capture_output=True,
            timeout=15,
            text=True,
        )
        self.assertEqual(result.returncode, 1, result.stderr)
        status = json.loads((self.out / "status.json").read_text())
        self.assertFalse(status["passed"])
        self.assertFalse(status["instance_released_by_script"])
        self.assertIn("probe", status["error"])
        self.assertFalse((self.out / "npu.json").exists())
        self.assertFalse((self.out / "server.log").exists())
        self.assertFalse((self.out / "snapshot.log").exists())
        with zipfile.ZipFile(self.out.with_suffix(".zip")) as z:
            self.assertIn("probe.log", z.namelist())
            self.assertFalse(json.loads(z.read("status.json"))["passed"])
        events = [json.loads(x) for x in (self.out / "events.jsonl").read_text().splitlines()]
        self.assertTrue(any(e.get("exit_code") for e in events))

    def test_probe_rejects_none_or_multiple(self):
        for n in (0, 2):
            npu = SimpleNamespace(is_available=lambda: n > 0, device_count=lambda: n)
            with (
                patch.object(d.metadata, "version", return_value="0"),
                patch.dict(sys.modules, torch=SimpleNamespace(npu=npu), torch_npu=Mock()),
                self.assertRaises(SystemExit),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                d.probe(False)

    def test_report_and_stdout_hide_secrets(self):
        self.out.mkdir()
        cmd = [
            sys.executable,
            "-c",
            "import os; print(os.environ['VLLM_API_KEY']); print(os.environ['HF_HUB_OFFLINE'])",
        ]
        with contextlib.redirect_stdout(io.StringIO()):
            self.job.run("benchmark", cmd)
        log = (self.out / "benchmark.log").read_text()
        self.assertNotIn(self.job.key, log)
        self.assertIn("[secret]", log)
        self.assertIn(" 1\n", log)
        text = "secret=abc1, api_key=abc2, https://name:abc3@internal/path?a=abc4 192.0.2.1 [2001:db8::1] /home/abc5/abc6"
        cleaned = d.redact(text)
        for secret in ("abc1", "abc2", "abc3", "abc4", "abc5", "192.0.2.1", "2001:db8"):
            self.assertNotIn(secret, cleaned)

    def test_timeout_is_bounded_and_cleans_up(self):
        self.out.mkdir()
        self.job.deadline = time.monotonic() + 0.15
        with self.assertRaises(TimeoutError), contextlib.redirect_stdout(io.StringIO()):
            self.job.run("timeout", [sys.executable, "-c", "import time; time.sleep(30)"])
        stopped = json.loads((self.out / "events.jsonl").read_text().splitlines()[-1])
        self.assertNotEqual(stopped["exit_code"], 0)
        self.assertTrue(stopped["stopped_by_runner"])

    def test_reject_unrelated_healthy_server(self):
        server = Mock()
        server.poll.return_value = None
        with (
            patch.object(
                self.job, "request", side_effect=[{}, {"data": [{"id": "another"}]}]
            ),
            self.assertRaisesRegex(RuntimeError, "identity"),
        ):
            self.job.wait_ready(server)
        server.poll.return_value = 1
        with self.assertRaisesRegex(RuntimeError, "exited"):
            self.job.wait_ready(server)

    def test_smoke_records_nonempty_local_response(self):
        self.out.mkdir()
        data = {"model": self.job.alias, "choices": [{"message": {"content": "NPU-042"}}]}
        with (
            patch.object(self.job, "request", return_value=data),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            self.job.smoke()
        self.assertTrue(json.loads((self.out / "chat.json").read_text())["exact_match"])
        data["choices"][0]["message"]["content"] = ""
        with (
            patch.object(self.job, "request", return_value=data),
            self.assertRaises(ValueError),
        ):
            self.job.smoke()


if __name__ == "__main__":
    unittest.main()
