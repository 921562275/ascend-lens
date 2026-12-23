"""Fetch an immutable, file-by-file verified Qwen3 snapshot without executing remote code."""

import argparse
import hashlib
import shutil
import tempfile
from pathlib import Path
from urllib.request import urlopen

MODEL = "Qwen/Qwen3-0.6B"
REVISION = "c1899de289a04d12100db370d81485cdf75e47ca"
WEIGHTS_SHA256 = "f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b"
DEFAULT_DIR = Path("models/Qwen3-0.6B")
FILES = {
    "config.json": "660db3b73d788119c04535e48cf9be5f55bc3100841a718637ae695b442f27dd",
    "generation_config.json": "2325da0f15bb848e018c5ae071b7943332e9f871d6b60e2ed22ca97d4cb993d2",
    "tokenizer_config.json": "d5d09f07b48c3086c508b30d1c9114bd1189145b74e982a265350c923acd8101",
    "merges.txt": "8831e4f1a044471340f7c0a83d7bd71306a5b867e95fd870f74d0c5308a904d5",
    "vocab.json": "ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910",
    "tokenizer.json": "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4",
    "model.safetensors": WEIGHTS_SHA256,
}
SOURCES = {
    "hf": f"https://huggingface.co/{MODEL}/resolve/{REVISION}",
    "ms": f"https://www.modelscope.cn/models/{MODEL}/resolve/master",
}


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for buf in iter(lambda: f.read(4 << 20), b""):
            h.update(buf)
    return h.hexdigest()


def snapshot(root: Path, source: str | None = None):
    """Check only by default. Fail closed if a mirror changes any bytes."""
    if source is not None:
        root.mkdir(parents=True, exist_ok=True)
    for name, expected in FILES.items():
        dest = root / name
        if dest.is_file():
            if digest(dest) != expected:
                raise ValueError(f"Checksum mismatch: {name}. Use a fresh model directory.")
        elif source is None:
            raise FileNotFoundError(f"Missing {name}. Run python -m lens.fetch first.")
        else:
            print(f"Fetching {name} ...", flush=True)
            with tempfile.TemporaryDirectory(dir=root) as tmp:
                partial = Path(tmp) / name
                with urlopen(f"{SOURCES[source]}/{name}", timeout=120) as response:
                    with partial.open("wb") as out:
                        shutil.copyfileobj(response, out, 1 << 20)
                if digest(partial) != expected:
                    raise ValueError(f"Downloaded checksum mismatch: {name}")
                partial.replace(dest)
    # Avoid a different set of shards silently taking precedence in another loader.
    for pattern in ("*.safetensors", "*.index.json", "*.bin", "adapter_config.json"):
        if any(p.name not in FILES for p in root.glob(pattern)):
            raise ValueError("Unexpected model files. Use a dedicated directory.")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_DIR)
    parser.add_argument("--source", choices=SOURCES, default="hf")
    parser.add_argument("--check", action="store_true", help="Verify offline, never download")
    args = parser.parse_args(argv)
    try:
        snapshot(args.model_dir, None if args.check else args.source)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(f"Verified {len(FILES)} files · {MODEL} @ {REVISION}")


if __name__ == "__main__":
    main()
