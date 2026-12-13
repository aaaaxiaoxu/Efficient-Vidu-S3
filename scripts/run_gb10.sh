#!/usr/bin/env bash
set -euo pipefail

repo=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
build="${VIDU_BUILD_DIR:-$repo/bin/gb10}"
upstream="${VIDU_UPSTREAM_DIR:-$repo/upstream/Vidu-S3}"
if [[ ${1:-} != --help && ${1:-} != -h ]]; then
    if [[ ! -d "$upstream/engine" ]]; then
        echo "Run scripts/setup_upstream.sh or set VIDU_UPSTREAM_DIR" >&2
        exit 1
    fi
    if [[ ! -r "$build/libgb10_live.so" ]]; then
        echo "Build the GB10 runtime with scripts/build.sh --gb10" >&2
        exit 1
    fi
fi

export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
export PATH="$CUDA_HOME/bin:$PATH"
export PYTHONPATH="$repo/src:$repo/src/runtime:$upstream${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
cmd=("${PYTHON:-python}" -P -u -m gb10.avatar --build-dir "$build")
if [[ -n "${VIDU_SR_WEIGHTS:-}" ]]; then
    cmd+=(--sr-weights "$VIDU_SR_WEIGHTS")
fi
if [[ -n "${VIDU_GPU_LOCK:-}" ]]; then
    exec flock "$VIDU_GPU_LOCK" "${cmd[@]}" "$@"
fi
exec "${cmd[@]}" "$@"
