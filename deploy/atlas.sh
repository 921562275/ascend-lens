#!/usr/bin/env bash
# Atlas A2 single-card workflow. "plan" never contacts Docker or creates files.
set -euo pipefail

die() { echo "atlas: $*" >&2; exit 1; }
action=${1:-}
case "$action" in
  plan|check|verify|up|bench|down|all) ;;
  *) die 'usage: bash deploy/atlas.sh plan|check|verify|up|bench|down|all [--profile]' ;;
esac
if (( $# > 1 )); then
  [[ $# == 2 && $2 == --profile && $action =~ ^(verify|all|plan)$ ]] || die 'unexpected arguments'
fi

root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)
image=quay.io/ascend/vllm-ascend:v0.30.0.post2
name=ascend-lens
owner="$(id -u):$root"
label=io.ascend-lens.owner

# Resolve names once. Stop or exec only by immutable container ID.
lookup() {
  cid=$(docker container ls -aq --no-trunc --filter "name=^/${name}$")
  if [[ -n $cid ]]; then
    actual=$(docker inspect --format "{{ index .Config.Labels \"$label\" }}" "$cid")
    [[ $actual == "$owner" ]] || die "refusing unrelated container: $name"
  fi
}
if [[ $action == down ]]; then
  lookup
  if [[ -n $cid ]]; then
    docker stop --time 30 "$cid"
    docker rm "$cid"
  fi
  exit 0
fi

port=${PORT:-8000}
card=${NPU_ID:-0}
model=${MODEL_DIR:-"$root/models/Qwen3-0.6B"}
[[ $model == /* ]] || model="$PWD/$model"
[[ $port =~ ^[1-9][0-9]{0,4}$ && $port -le 65535 ]] || die 'invalid PORT'
[[ $card =~ ^(0|[1-9][0-9]*)$ ]] || die 'invalid NPU_ID'
[[ "$root$model" != *:* ]] || die 'bind mount paths must not contain a colon'

run() {
  if [[ $action == plan ]]; then
    printf '%q ' "$@"
    printf '\n'
  else
    "$@"
  fi
}
common=(--shm-size=1g --workdir /repo --user "$(id -u):$(id -g)"
  -e HOME=/tmp -e USER=ascend-lens -e PYTHONDONTWRITEBYTECODE=1
  -e HF_HUB_OFFLINE=1 -e VLLM_NO_USAGE_STATS=1 -e VLLM_WORKER_MULTIPROC_METHOD=spawn
  -v "$root/lens:/repo/lens:ro")
if [[ $(uname -s) == Linux && $(id -u) != 0 ]]; then
  for group in $(id -G); do common+=(--group-add "$group"); done
fi
devices=("/dev/davinci$card" /dev/davinci_manager /dev/devmm_svm /dev/hisi_hdc)
drivers=(/usr/local/dcmi /usr/local/bin/npu-smi /usr/local/Ascend/driver/lib64
  /usr/local/Ascend/driver/version.info /etc/ascend_install.info)
for path in "${devices[@]}"; do common+=(--device "$path"); done
for path in "${drivers[@]}"; do common+=(-v "$path:$path:ro"); done
mounts=(-v "$model:/model:ro" -v "$root/artifacts:/repo/artifacts:rw")
# Non-interactive commands do not inherit the login shell's CANN/ATB setup.
runtime=("$image" bash -c 'init_ascend() {
  source /usr/local/Ascend/ascend-toolkit/set_env.sh &&
  source /usr/local/Ascend/nnal/atb/set_env.sh
}
init_ascend && exec "$@"' atlas)

preflight() {
  [[ $action != plan ]] || return 0
  [[ $(uname -s) == Linux ]] || die 'requires a Linux host with Atlas A2'
  for path in "${devices[@]}"; do [[ -c $path ]] || die "missing device: $path"; done
  for path in "${drivers[@]}"; do [[ -r $path ]] || die "missing driver file: $path"; done
  lookup
  [[ -z $cid ]] || die 'service exists, run down before a new verification or deployment'
}
check() {
  run npu-smi info
  run docker run --rm --network none "${common[@]}" "${runtime[@]}" python3 -c '
from importlib.metadata import version
import torch, torch_npu, vllm, vllm_ascend
for pkg in ("torch", "torch-npu", "vllm", "vllm-ascend"):
    print(pkg, version(pkg))
if not torch.npu.is_available() or torch.npu.device_count() != 1:
    raise SystemExit("expected one visible NPU")
print(torch.npu.get_device_name(0))
x = torch.ones(2, 128, dtype=torch.bfloat16, device="npu:0")
y, _ = torch_npu.npu_rms_norm(x, torch.ones_like(x[0]), 1e-6)
if not torch.allclose(x.cpu(), y.cpu()):
    raise SystemExit("BF16 RMSNorm failed")
print("BF16 RMSNorm OK")'
}
snapshot() {
  if [[ $action != plan ]]; then
    [[ -d $model ]] || die 'run python -m lens.fetch first'
    mkdir -p "$root/artifacts"
    [[ -w $root/artifacts && ! -L $root/artifacts ]] || die 'need a writable artifacts directory'
  fi
  run docker run --rm --network none "${common[@]}" "${mounts[@]}" "${runtime[@]}" \
    python3 -m lens.fetch --model-dir /model --check
}
verify() {
  snapshot
  run docker run --rm --network none "${common[@]}" "${mounts[@]}" "${runtime[@]}" \
    python3 -m lens.verify --backend npu --model-dir /model --out artifacts/npu.json "$@"
}
ready() {
  local deadline=$((SECONDS + 600))
  while (( SECONDS < deadline )); do
    [[ $(docker inspect --format '{{.State.Running}}' "$cid") == true ]] || break
    if docker exec "$cid" curl -fs --max-time 3 http://127.0.0.1:8000/health >/dev/null; then
      return 0
    fi
    sleep 3
  done
  docker logs --tail 60 "$cid" >&2 || true
  die 'service stopped or failed to become ready in 600s. Inspect logs and run down.'
}
gate='
from pathlib import Path
from lens.fetch import MODEL, REVISION, WEIGHTS_SHA256
from lens.serve import load_reference
try:
    r = load_reference(Path("artifacts/npu.json"))
except (OSError, ValueError) as exc:
    raise SystemExit(f"Invalid NPU report ({exc}). Run verify first.")
actual = r["backend"], r["model"], r["revision"], r["weights_sha256"]
if actual != ("npu", MODEL, REVISION, WEIGHTS_SHA256):
    raise SystemExit("wrong reference, rerun verify")'
up() {
  snapshot
  run docker run --rm --network none "${common[@]}" "${mounts[@]}" "$image" python3 -c "$gate"
  start=(docker run -d --name "$name" --label "$label=$owner"
    -p "127.0.0.1:$port:8000" "${common[@]}" "${mounts[@]}" "${runtime[@]}"
    vllm serve /model --served-model-name "$name" --host 0.0.0.0 --port 8000
    --dtype bfloat16 --tensor-parallel-size 1 --max-model-len 4096 --max-num-seqs 8
    --enforce-eager --gpu-memory-utilization 0.50 --generation-config vllm)
  if [[ $action == plan ]]; then
    run "${start[@]}"
    run docker exec "$name" curl -fs --max-time 3 http://127.0.0.1:8000/health
  else
    cid=$("${start[@]}")
    ready
    echo "Ready: http://127.0.0.1:$port/v1"
  fi
}
bench() {
  if [[ $action == plan ]]; then
    cid=$name
  else
    lookup
    [[ -n $cid ]] || die 'start service with up first'
    ready
  fi
  run docker exec "$cid" python3 -c "$gate"
  run docker exec "$cid" python3 -m lens.serve --reference artifacts/npu.json \
    --out artifacts/serve.json --concurrency 1,4 --requests 12 --warmup 2 --max-tokens 32
}

case "$action" in
  check) preflight; check ;;
  verify) preflight; verify "${@:2}" ;;
  up) preflight; up ;;
  bench) bench ;;
  plan|all) preflight; check; verify "${@:2}"; up; bench ;;
esac
