#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
if [[ ! -x studio-env/bin/python || ! -f studio/web/dist/index.html ]]; then
    echo "Run bash install.sh first." >&2
    exit 1
fi
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
exec studio-env/bin/python -u app.py "$@"
