#!/usr/bin/env bash
set -euo pipefail

repo=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
python="${PYTHON:-python}"
rustc="${RUSTC:-rustc}"
case "${1:-}" in
    --gb10)
        arch=121
        build="${VIDU_BUILD_DIR:-$repo/bin/gb10}"
        export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
        cuda_lib="${LIBCUDA_DIR:-$CUDA_HOME/targets/sbsa-linux/lib/stubs}"
        rust_flags=(--cfg gb10)
        ;;
    '')
        arch=120
        build="${VIDU_BUILD_DIR:-$repo/bin}"
        export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-12.8}"
        cuda_lib="${LIBCUDA_DIR:-$CUDA_HOME/targets/x86_64-linux/lib/stubs}"
        rust_flags=()
        ;;
    *) echo 'Usage: scripts/build.sh [--gb10]' >&2; exit 2 ;;
esac
export PATH="$CUDA_HOME/bin:$PATH"

mkdir -p "$build"
if [[ "$arch" == 121 ]]; then
    "$CUDA_HOME/bin/nvcc" -O3 -std=c++17 -arch=sm_121 --shared -Xcompiler=-fPIC \
        "$repo/src/cuda/gb10_live_ops.cu" -o "$build/libgb10_live.so"
else
    "$rustc" --edition=2021 -O "$repo/src/rust/avatar_dispatch.rs" -o "$build/avatar_dispatch"
fi
"$rustc" --edition=2021 -O --crate-type cdylib "$repo/src/rust/avatar_gpu_engine.rs" \
    "${rust_flags[@]}" -L "native=$cuda_lib" -o "$build/libavatar_gpu_compute.so"
"$python" "$repo/src/cuda/build_gb10_w8a8.py" --arch "$arch" --output "$build/gb10_w8a8_ops.so"
