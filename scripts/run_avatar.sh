#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 5 || $# -gt 8 ]]; then
    printf 'Usage: %s WEIGHTS PORTRAIT AUDIO PROMPT OUTPUT [WIDTHxHEIGHT] [STEPS] [CHUNKS]\n' "$0" >&2
    exit 2
fi
weights=$1
portrait=$2
audio=$3
prompt=$4
output=$5
size="${6:-288x512}"
steps="${7:-2}"
chunks="${8:-10}"
case "$chunks" in
    8|10|60) ;;
    *) printf 'CHUNKS must be 8, 10 or 60\n' >&2; exit 2 ;;
esac

repo=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
runtime="$repo/src/runtime"
tuning="$repo/src/tuning"
build="${VIDU_BUILD_DIR:-$repo/bin}"
upstream="${VIDU_UPSTREAM_DIR:-$repo/upstream/Vidu-S3}"
python="${PYTHON:-python}"
if [[ ! -d "$upstream/engine" ]]; then
    printf 'Run scripts/setup_upstream.sh or set VIDU_UPSTREAM_DIR to a patched Vidu S3 checkout.\n' >&2
    exit 1
fi
if [[ ! -x "$build/avatar_dispatch" || ! -r "$build/libavatar_gpu_compute.so" ||
      ! -r "$build/gb10_w8a8_ops.so" ]]; then
    printf 'Build the RTX 5090 binaries with scripts/build.sh first.\n' >&2
    exit 1
fi
if [[ -e "$output/avatar" ]]; then
    printf 'The output directory already contains an avatar run: %s\n' "$output/avatar" >&2
    exit 1
fi
mkdir -p "$output"
plan=$(mktemp "$output/dispatch.XXXXXX")
trap 'rm -f -- "$plan"' EXIT
printf 'avatar native cpp_tiles %s complete\n' "$chunks" > "$plan"

export PYTHONPATH="$runtime:$upstream${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
dispatch=("$build/avatar_dispatch" "$plan" -- "$python" -u "$runtime/resident_avatar.py"
    --image "$portrait" --audio "$audio" --long-audio "$audio" --prompt-file "$prompt"
    --size "$size" --steps "$steps" --weights "$weights" --output "$output"
    --allocator-headroom-gib "${VIDU_ALLOCATOR_HEADROOM_GIB:-6}"
    --packed-kv --tile-plan "$tuning/matmul_tuning.json"
    --compress-tiles "$tuning/matmul_compress_tuning.json"
    --cpp-library "$build/gb10_w8a8_ops.so"
    --gpu-engine "$build/libavatar_gpu_compute.so" --native-tiles "$tuning/gb10_native_speed_tiles.json")
if [[ -n "${VIDU_SR_WEIGHTS:-}" ]]; then
    dispatch+=(--sr-weights "$VIDU_SR_WEIGHTS")
fi
if [[ -n "${VIDU_GPU_LOCK:-}" ]]; then
    flock "$VIDU_GPU_LOCK" "${dispatch[@]}"
else
    "${dispatch[@]}"
fi
