#!/usr/bin/env bash
set -euo pipefail

repo=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
upstream="${VIDU_UPSTREAM_DIR:-$repo/upstream/Vidu-S3}"
if [[ "${1:-}" != -h && "${1:-}" != --help && ! -d "$upstream/engine" ]]; then
    printf 'Run scripts/setup_upstream.sh or set VIDU_UPSTREAM_DIR to a patched Vidu S3 checkout.\n' >&2
    exit 1
fi
export PYTHONPATH="$repo/src/runtime:$upstream${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
exec "${PYTHON:-python}" "$repo/src/interaction/server.py" "$@"
