#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
deps=(-r studio-requirements.txt)
for option in "$@"; do
    case "$option" in
        --webrtc) deps+=(-r webrtc-requirements.txt) ;;
        *) echo "Usage: bash install.sh [--webrtc]" >&2; exit 2 ;;
    esac
done
need() { command -v "$1" >/dev/null || { echo "Missing executable: $1" >&2; exit 1; }; }
need node
need npm
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-12.8}"
for executable in git ffmpeg "${RUSTC:-rustc}" "$CUDA_HOME/bin/nvcc"; do
    need "$executable"
done
if [[ ! -x studio-env/bin/python ]]; then
    "${PYTHON:-python3.12}" -m venv studio-env
fi
export PYTHON="$PWD/studio-env/bin/python"
"$PYTHON" -c 'import sys; sys.exit(0 if (3, 11) <= sys.version_info[:2] <= (3, 12) else "Use Python 3.12 for Studio")'
"$PYTHON" -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
"$PYTHON" -m pip install -r requirements.txt "${deps[@]}"
bash scripts/setup_upstream.sh
bash scripts/build.sh
npm --prefix studio/web ci --no-audit --no-fund
npm --prefix studio/web run build
echo "Installed. Configure .env, then run: bash start.sh"
