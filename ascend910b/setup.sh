#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
python=${PYTHON:-python3}
deps="$PWD/.deps"
upstream=${VIDU_UPSTREAM_DIR:-$deps/Vidu-S3}
pin=c03189aacaf4aed85d3cb26ef35ddae150c3086f
mkdir -p "$deps"
if [[ ! -d "$upstream/engine/video_vae/wvae" ]]; then
    if [[ -n ${VIDU_UPSTREAM_DIR:-} ]]; then
        echo "Missing engine/video_vae/wvae in VIDU_UPSTREAM_DIR" >&2
        exit 1
    fi
    git init -q "$upstream"
    git -C "$upstream" fetch --no-tags --depth=1 https://github.com/shengshu-ai/Vidu-S3.git "$pin"
    git -C "$upstream" checkout --detach FETCH_HEAD
fi
"$python" -m pip install --disable-pip-version-check --no-deps --require-hashes --only-binary=:all: \
    --target "$deps/python" --upgrade -r requirements.txt

export ASCEND_HOME_PATH=${ASCEND_HOME_PATH:?Source the CANN toolkit environment first}
export ASCEND_TOOLKIT_HOME="$ASCEND_HOME_PATH" ASCEND_CANN_PACKAGE_PATH="$ASCEND_HOME_PATH"
export ASCEND_OPP_PATH="$ASCEND_HOME_PATH/opp" ASCEND_AICPU_PATH="$ASCEND_HOME_PATH"
export PATH="$ASCEND_HOME_PATH/bin:$ASCEND_HOME_PATH/tools/bisheng_compiler/bin:$PATH"
export PYTHONPATH="$ASCEND_HOME_PATH/python/site-packages:$ASCEND_OPP_PATH/built-in/op_impl/ai_core/tbe${PYTHONPATH:+:$PYTHONPATH}"
export LD_LIBRARY_PATH="$ASCEND_HOME_PATH/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
cmake -S ops -B build -DCMAKE_BUILD_TYPE=Release -DASCEND_CANN_PACKAGE_PATH="$ASCEND_HOME_PATH"
cmake --build build -j "${JOBS:-3}"
for op in fx12 rank rotate split value; do
    test -s "build/lib/libvidu_$op.so"
done
