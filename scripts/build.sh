#!/usr/bin/env bash
set -euo pipefail

repo=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
python="${PYTHON:-python}"
rustc="${RUSTC:-rustc}"
build="${VIDU_BUILD_DIR:-$repo/bin}"
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-12.8}"
export PATH="$CUDA_HOME/bin:$PATH"
cuda_lib="${LIBCUDA_DIR:-$CUDA_HOME/targets/x86_64-linux/lib/stubs}"

mkdir -p "$build"
"$rustc" --edition=2021 -O "$repo/src/rust/avatar_dispatch.rs" -o "$build/avatar_dispatch"
"$rustc" --edition=2021 -O --crate-type cdylib "$repo/src/rust/avatar_gpu_engine.rs" \
    -L "native=$cuda_lib" -o "$build/libavatar_gpu_compute.so"
"$python" "$repo/src/cuda/build_gb10_w8a8.py" --arch 120 --output "$build/gb10_w8a8_ops.so"
