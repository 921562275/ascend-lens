"""Run Ascend Lens inside a one-card Ascend container. Exiting does not
release cloud resources. Export the results, then release the instance.
"""

import argparse
import contextlib
import hashlib
import http.client
import json
import os
import platform
import re
import secrets
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
import zipfile
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

ROOT = Path(__file__).resolve().parent
LOOPBACK = "127.0.0.1"
NOTICE = "Stopping this job does not release the cloud instance. Export evidence and release it in the console."
PROMPT = "记录：设备为 Atlas A2，任务编号为 NPU-042，状态为完成。只输出任务编号。"


def now():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def save(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(
        json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    tmp.replace(path)


def archive(out):
    """Only export this job's known outputs. Raw profiler data stays on the host."""
    files = [
        "events.jsonl",
        "status.json",
        "smi_before.log",
        "smi_serving.log",
        "probe.log",
        "snapshot.log",
        "verify.log",
        "server.log",
        "benchmark.log",
        "npu.json",
        "chat.json",
        "serve.json",
        "npu.html",
        "npu.svg",
    ]
    dest = out.with_name(out.name + ".zip")
    with zipfile.ZipFile(dest, "x", compression=zipfile.ZIP_DEFLATED) as bundle:
        for name in files:
            path = out / name
            if path.is_file() and not path.is_symlink():
                bundle.write(path, name)
    with zipfile.ZipFile(dest) as bundle:
        if bundle.testzip() is not None:
            raise ValueError("Archive verification failed")
    print("Evidence:", dest.name, "sha256", hashlib.sha256(dest.read_bytes()).hexdigest())


def redact(text, secret=""):
    """Best-effort redaction for logs. Review locally before publishing."""
    if secret:
        text = text.replace(secret, "[secret]")
    text = re.sub(r"\x1b\[[0-9;]*m", "", text)
    text = re.sub(r"(?i)\b(?:https?|ssh|ftp)://[^\s'\"]+", "[url]", text)
    text = re.sub(r"(?i)\bbearer\s+\S+", "Bearer [secret]", text)
    text = re.sub(
        r"""(?i)\b(?:[\w-]*(?:api[_-]?key|password|token|secret)|authorization)\b['"]?\s*[=:]\s*[^,\n]+""",
        "[credential]",
        text,
    )
    text = re.sub(r"\b(?:\d{1,3}\.){3}\d{1,3}\b", "[address]", text)
    text = re.sub(r"(?<!\w)(?:[\da-fA-F]{0,4}:){3,}[\da-fA-F:]+", "[address]", text)
    text = re.sub(r"(?<!\w)\[?::[a-fA-F\d]+\]?", "[address]", text)
    text = re.sub(r"/(?:home|Users)/[^/\s]+", "/[home]", text)
    for value in (str(ROOT), socket.gethostname(), os.environ.get("HOSTNAME")):
        if value and len(value) > 2:
            text = text.replace(value, "[local]")
    return text


def probe(verify_only):
    """Separate interpreter so no accelerator allocations survive preflight."""
    print("Python", platform.python_version(), platform.system(), platform.machine())
    for package in (
        "torch",
        "torch-npu",
        "transformers",
        "safetensors",
        "vllm",
        "vllm-ascend",
    ):
        try:
            print(package, metadata.version(package))
        except metadata.PackageNotFoundError:
            print(package, "unavailable")
            if package not in ("vllm", "vllm-ascend") or not verify_only:
                raise SystemExit("Required package missing: " + package)
    for name, path in (
        ("driver", "/usr/local/Ascend/driver/version.info"),
        ("CANN", "/usr/local/Ascend/ascend-toolkit/latest/version.cfg"),
        ("CANN", "/usr/local/Ascend/cann/version.info"),
    ):
        if Path(path).is_file():
            lines = Path(path).read_text(errors="replace").splitlines()
            print(
                name,
                next(
                    (v for v in lines if v.lower().startswith("version")),
                    "version unavailable",
                ),
            )
    import torch
    import torch_npu

    if not torch.npu.is_available() or torch.npu.device_count() != 1:
        raise SystemExit("Expected exactly one visible Ascend NPU")
    torch.npu.set_device(0)
    print("Device", torch.npu.get_device_name(0))
    if hasattr(torch.npu, "get_cann_version"):
        print("CANN runtime", torch.npu.get_cann_version())
    x = torch.ones((2, 128), device="npu:0", dtype=torch.bfloat16)
    y, _ = torch_npu.npu_rms_norm(x, torch.ones_like(x[0]), epsilon=1e-6)
    torch.npu.synchronize()
    if y.device.type != "npu" or not torch.allclose(x.cpu(), y.cpu()):
        raise SystemExit("NPU BF16 RMSNorm failed")
    print("BF16 RMSNorm passed on", y.device)
    if not verify_only:
        from vllm.platforms import current_platform

        print("vLLM backend", current_platform.device_type, type(current_platform).__module__)
        if current_platform.device_type != "npu" or not type(
            current_platform
        ).__module__.startswith("vllm_ascend."):
            raise SystemExit("vLLM did not select the Ascend NPU backend")


def stop_group(proc):
    """Each command starts a dedicated session, including vLLM workers."""
    try:
        os.killpg(proc.pid, signal.SIGTERM)
        until = time.monotonic() + 8
        while time.monotonic() < until:
            proc.poll()
            os.killpg(proc.pid, 0)
            time.sleep(0.15)
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    proc.wait(timeout=4)


class Job:
    def __init__(self, args):
        self.args = args
        self.out = args.out
        self.deadline = time.monotonic() + args.minutes * 60
        self.key = secrets.token_urlsafe(32)
        self.alias = "ascend-lens-" + secrets.token_hex(5)
        self.port = 0
        self.reader_errors = []

    def remaining(self):
        left = self.deadline - time.monotonic()
        if left <= 0:
            raise TimeoutError("Overall job time limit reached")
        return left

    def event(self, stage, **items):
        row = {"utc": now(), "stage": stage, **items}
        line = json.dumps(row, ensure_ascii=False)
        print(line, flush=True)
        with (self.out / "events.jsonl").open("a", encoding="utf-8") as f:
            f.write(line + "\n")

    def read_log(self, stage, stream):
        try:
            with stream, (self.out / (stage + ".log")).open("x", encoding="utf-8") as f:
                hide = False
                for line in stream:
                    if stage.startswith("smi") and "process id" in line.lower():
                        hide = True
                    if hide:
                        continue
                    f.write(now() + " " + redact(line, self.key))
                    f.flush()
        except Exception as exc:
            self.reader_errors.append(str(exc))

    @contextlib.contextmanager
    def launch(self, stage, cmd):
        self.remaining()
        self.event(stage, command=redact(shlex.join(cmd), self.key))
        env = dict(
            os.environ,
            HF_HUB_OFFLINE="1",
            TRANSFORMERS_OFFLINE="1",
            VLLM_NO_USAGE_STATS="1",
            VLLM_WORKER_MULTIPROC_METHOD="spawn",
            PYTHONUNBUFFERED="1",
            PYTHONDONTWRITEBYTECODE="1",
        )
        for key in (
            "VLLM_API_KEY",
            "HF_TOKEN",
            "HUGGING_FACE_HUB_TOKEN",
            "MODELSCOPE_API_TOKEN",
        ):
            env.pop(key, None)
        if stage in {"server", "benchmark"}:
            env["VLLM_API_KEY"] = self.key
        started = time.monotonic()
        proc = subprocess.Popen(
            cmd,
            cwd=ROOT,
            env=env,
            start_new_session=True,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        reader = threading.Thread(
            target=self.read_log, args=(stage, proc.stdout), daemon=True
        )
        try:
            reader.start()
            yield proc
        finally:
            stopping = proc.poll() is None
            if stopping or stage == "server":
                stop_group(proc)
            reader.join(5)
            self.event(
                stage,
                exit_code=proc.returncode,
                stopped_by_runner=stopping,
                elapsed_s=round(time.monotonic() - started, 3),
            )
            if reader.is_alive() or self.reader_errors:
                raise RuntimeError("Incomplete logs for " + stage)

    def run(self, stage, cmd, server=None):
        started = time.monotonic()
        with self.launch(stage, cmd) as proc:
            while proc.poll() is None:
                if stage == "snapshot" and time.monotonic() - started >= 480:
                    raise TimeoutError("Snapshot download exceeded eight minutes")
                if server is not None and server.poll() is not None:
                    raise RuntimeError("vLLM exited during benchmark")
                time.sleep(min(0.2, self.remaining()))
            self.remaining()
            if proc.returncode:
                raise RuntimeError(f"{stage} failed. Inspect {stage}.log")

    def request(self, path, payload=None):
        timeout = min(90 if payload else 3, self.remaining())
        headers = {
            "Authorization": "Bearer " + self.key,
            "Content-Type": "application/json",
        }
        with contextlib.closing(
            http.client.HTTPConnection(LOOPBACK, self.port, timeout=timeout)
        ) as conn:
            conn.request(
                "POST" if payload else "GET",
                path,
                json.dumps(payload).encode() if payload else None,
                headers,
            )
            with conn.getresponse() as response:
                if response.status != 200:
                    raise RuntimeError(f"{path} HTTP {response.status}")
                return json.loads(response.read() or b"{}")

    def wait_ready(self, server):
        started = time.monotonic()
        while time.monotonic() - started < 600:
            if server.poll() is not None:
                raise RuntimeError("vLLM exited before readiness. Inspect server.log")
            self.remaining()
            try:
                self.request("/health")
                models = self.request("/v1/models")["data"]
            except (OSError, http.client.HTTPException, RuntimeError):
                time.sleep(min(1, self.remaining()))
                continue
            if self.alias not in {m["id"] for m in models}:
                raise RuntimeError("Unexpected server identity")
            self.event(
                "healthy",
                model=self.alias,
                elapsed_s=round(time.monotonic() - started, 3),
            )
            return
        raise TimeoutError("vLLM readiness exceeded 600 seconds")

    def smoke(self):
        payload = {
            "model": self.alias,
            "messages": [{"role": "user", "content": PROMPT}],
            "chat_template_kwargs": {"enable_thinking": False},
            "temperature": 0,
            "max_tokens": 32,
        }
        data = self.request("/v1/chat/completions", payload)
        content = data["choices"][0]["message"]["content"]
        if (
            data.get("model") != self.alias
            or not isinstance(content, str)
            or not content.strip()
        ):
            raise ValueError("Invalid chat completion")
        save(
            self.out / "chat.json",
            {
                "utc": now(),
                "prompt": PROMPT,
                "model": self.alias,
                "text": redact(content, self.key),
                "exact_match": content.strip() == "NPU-042",
                "usage": data.get("usage"),
            },
        )
        self.event(
            "chat",
            path="/v1/chat/completions",
            http_status=200,
            exact_match=content.strip() == "NPU-042",
        )

    def commands(self):
        model = str(self.args.model_dir)
        ref = str(self.out / "npu.json")
        py = sys.executable
        return {
            "probe": [py, Path(__file__).name, "_probe"]
            + (["--verify-only"] if self.args.verify_only else []),
            "snapshot": [py, "-m", "lens.fetch", "--model-dir", model]
            + (["--source", self.args.source] if self.args.source else ["--check"]),
            "verify": [
                py,
                "-m",
                "lens.verify",
                "--backend",
                "npu",
                "--model-dir",
                model,
                "--out",
                ref,
            ]
            + (["--profile"] if self.args.profile else []),
            "server": [
                py,
                "-m",
                "vllm.entrypoints.cli.main",
                "serve",
                model,
                "--served-model-name",
                self.alias,
                "--host",
                LOOPBACK,
                "--port",
                str(self.port),
                "--dtype",
                "bfloat16",
                "--tensor-parallel-size",
                "1",
                "--max-model-len",
                "4096",
                "--max-num-seqs",
                "8",
                "--enforce-eager",
                "--gpu-memory-utilization",
                "0.50",
                "--generation-config",
                "vllm",
            ],
            "benchmark": [
                py,
                "-m",
                "lens.serve",
                "--reference",
                ref,
                "--out",
                str(self.out / "serve.json"),
                "--base-url",
                f"http://{LOOPBACK}:{self.port}/v1",
                "--model",
                self.alias,
                "--concurrency",
                "1,4",
                "--requests",
                "12",
                "--warmup",
                "2",
                "--max-tokens",
                "32",
            ],
        }

    def execute(self):
        self.event(
            "start",
            minutes=self.args.minutes,
            profile=self.args.profile,
            verify_only=self.args.verify_only,
            snapshot_source=self.args.source or "local",
            inference_offline=True,
            release_notice=NOTICE,
        )
        if not (ROOT / "lens/verify.py").is_file():
            raise FileNotFoundError("Place direct_job.py in the Ascend Lens repository root")
        smi = shutil.which("npu-smi")
        if smi:
            self.run("smi_before", [smi, "info"])
        else:
            self.event("smi_before", warning="npu-smi missing. Check torch_npu directly.")
        commands = self.commands()
        self.run("probe", commands["probe"])
        self.run("snapshot", commands["snapshot"])
        self.run("verify", commands["verify"])
        from lens.fetch import MODEL, REVISION, WEIGHTS_SHA256
        from lens.serve import load_reference

        report = load_reference(self.out / "npu.json")
        if (
            report["backend"],
            report["model"],
            report["revision"],
            report["weights_sha256"],
        ) != ("npu", MODEL, REVISION, WEIGHTS_SHA256):
            raise ValueError("Report must match pinned weights and NPU backend")
        if self.args.verify_only:
            return
        with socket.socket() as s:
            s.bind((LOOPBACK, 0))
            self.port = s.getsockname()[1]
        commands = self.commands()
        with self.launch("server", commands["server"]) as server:
            self.wait_ready(server)
            self.smoke()
            if smi:
                self.run("smi_serving", [smi, "info"], server)
            self.run("benchmark", commands["benchmark"], server)
            bench = json.loads((self.out / "serve.json").read_text(encoding="utf-8"))
            if (
                bench["passed"] is not True
                or bench["model"] != self.alias
                or not bench["runs"]
            ):
                raise ValueError("No passing benchmark from this server")
            if server.poll() is not None:
                raise RuntimeError("Server exited prematurely")
            self.event("benchmark_complete", runs=len(bench["runs"]))
        self.remaining()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True, help="Fresh directory, must not exist")
    p.add_argument("--model-dir", type=Path, default=Path("models/Qwen3-0.6B"))
    p.add_argument(
        "--source",
        choices=["ms", "hf"],
        help="Fetch missing files after device checks. Default is offline.",
    )
    p.add_argument(
        "--minutes",
        type=int,
        default=45,
        help="Execution limit, excluding process cleanup",
    )
    p.add_argument(
        "--profile",
        action="store_true",
        help="Keep raw profiler data private. It may include host metadata.",
    )
    p.add_argument("--verify-only", action="store_true")
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Preview commands without touching files or devices",
    )
    args = p.parse_args(argv)
    if args.minutes < 1:
        p.error("--minutes must be positive")
    args.out = args.out.resolve()
    args.model_dir = args.model_dir.resolve()
    if args.out.is_relative_to(args.model_dir):
        p.error("Choose output outside the model directory")
    job = Job(args)
    if args.dry_run:
        print("DRY RUN. No device execution. Port 0 represents a free local port.")
        print("npu-smi info")
        for stage, cmd in job.commands().items():
            if args.verify_only and stage in ("server", "benchmark"):
                continue
            print(stage, redact(shlex.join(cmd), job.key))
            if stage == "server":
                print("GET /health, GET /v1/models, POST /v1/chat/completions")
        print(NOTICE)
        return 0
    if args.out.with_name(args.out.name + ".zip").exists():
        p.error("An evidence archive with this name already exists")
    try:
        args.out.mkdir(mode=0o700, parents=True, exist_ok=False)
    except OSError as exc:
        p.error(redact(str(exc)))
    result = {
        "started_at": now(),
        "passed": False,
        "scope": "verify" if args.verify_only else "verify_and_serve",
        "instance_released_by_script": False,
        "release_notice": NOTICE,
    }
    try:
        job.execute()
        result["passed"] = True
    except (Exception, KeyboardInterrupt) as exc:
        result["error"] = redact(f"{type(exc).__name__}: {exc}", job.key)
    finally:
        result["ended_at"] = now()
        job.event("finish", **result)
        files = [Path(__file__).resolve(), *sorted((ROOT / "lens").glob("*.py"))]
        result["source_sha256"] = {
            str(f.relative_to(ROOT)): hashlib.sha256(f.read_bytes()).hexdigest()
            for f in files
        }
        source = ROOT / "SOURCE.txt"
        if source.is_file():
            result["source_commit"] = source.read_text(encoding="utf-8").strip()
        report = args.out / "npu.json"
        if report.is_file():
            try:
                from lens.report import card, viewer

                data = json.loads(report.read_text(encoding="utf-8"))
                if data["backend"] != "npu":
                    raise ValueError("unexpected backend")
                for ext, render in [("html", viewer), ("svg", card)]:
                    report.with_suffix("." + ext).write_text(render(data), encoding="utf-8")
            except Exception as exc:
                result["render_warning"] = redact(str(exc), job.key)
        save(args.out / "status.json", result)
        print(NOTICE, flush=True)
        old_mask = os.umask(0o077)
        try:
            archive(args.out)
        finally:
            os.umask(old_mask)
    return 0 if result["passed"] else 1


def interrupted(signum, frame):
    raise KeyboardInterrupt(f"signal {signum}")


if __name__ == "__main__":
    if sys.argv[1:2] == ["_probe"]:
        probe("--verify-only" in sys.argv)
    else:
        signal.signal(signal.SIGTERM, interrupted)
        signal.signal(signal.SIGHUP, interrupted)
        raise SystemExit(main())
