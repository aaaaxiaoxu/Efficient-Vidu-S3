#!/usr/bin/env bash
set -euo pipefail

usage() {
    printf 'Usage %s WEIGHTS PORTRAIT AUDIO PROMPT OUTPUT [WIDTHxHEIGHT] [STEPS] [CHUNKS] [OPTIONS]\n' "$0"
    printf '  --steps 2|3                    Denoising steps (default 3)\n'
    printf '  --quantization official|nvfp4  Backbone precision (default official W8A8 + BF16)\n'
    printf '  --drop-layers 17,18,19          One-based backbone layers to skip (default all 24 run)\n'
}

if [[ "${1:-}" == -h || "${1:-}" == --help ]]; then
    usage
    exit 0
fi
if [[ $# -lt 5 ]]; then
    usage >&2
    exit 2
fi
weights=$1
portrait=$2
audio=$3
prompt=$4
output=$5
shift 5
size=288x512
steps=3
chunks=10
quantization=official
drop_layers=
for field in size steps chunks; do
    [[ $# -gt 0 && $1 != -* ]] || break
    if [[ -n "$1" ]]; then
        printf -v "$field" '%s' "$1"
    fi
    shift
done
while [[ $# -gt 0 ]]; do
    case "$1" in
        --steps|--quantization|--drop-layers)
            if [[ $# -lt 2 || $2 == --* ]]; then
                printf '%s requires a value\n' "$1" >&2
                exit 2
            fi
            case "$1" in
                --steps) steps=$2 ;;
                --quantization) quantization=$2 ;;
                --drop-layers) drop_layers=$2 ;;
            esac
            shift 2
            ;;
        *) printf 'Unexpected argument %s\n' "$1" >&2; usage >&2; exit 2 ;;
    esac
done
case "$steps" in
    2|3) ;;
    *) printf 'STEPS must be 2 or 3\n' >&2; exit 2 ;;
esac
case "$quantization" in
    official) kernel=cpp_tiles ;;
    nvfp4) kernel=cpp_nvfp4_keepbf16 ;;
    *) printf '%s must be official or nvfp4\n' '--quantization' >&2; exit 2 ;;
esac
if [[ -n "$drop_layers" && ! "$drop_layers" =~ ^([1-9]|1[0-9]|2[0-3])(,([1-9]|1[0-9]|2[0-3]))*$ ]]; then
    printf '%s must be a comma-separated list of layers 1 through 23\n' '--drop-layers' >&2
    exit 2
fi
if [[ ! "$chunks" =~ ^([7-9]|1[0-6]|60)$ ]]; then
    printf 'CHUNKS must be 7 through 16, or 60\n' >&2
    exit 2
fi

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
printf 'avatar native %s %s complete%s\n' "$kernel" "$chunks" "${drop_layers:+ $drop_layers}" > "$plan"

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
