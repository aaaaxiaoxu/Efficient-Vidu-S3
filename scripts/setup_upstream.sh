#!/usr/bin/env bash
set -euo pipefail

repo=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
upstream="${VIDU_UPSTREAM_DIR:-$repo/upstream/Vidu-S3}"
commit=c03189aacaf4aed85d3cb26ef35ddae150c3086f
remote=https://github.com/shengshu-ai/Vidu-S3.git

if [[ ! -e "$upstream" ]]; then
    mkdir -p "$(dirname "$upstream")"
    git init -q "$upstream"
fi
if [[ ! -e "$upstream/.git" ]]; then
    printf 'Expected an upstream Git checkout at %s\n' "$upstream" >&2
    exit 1
fi

if ! head=$(git -C "$upstream" rev-parse --verify HEAD 2>/dev/null); then
    git -C "$upstream" fetch --depth=1 --no-tags "$remote" "$commit"
    git -C "$upstream" checkout --detach FETCH_HEAD
elif [[ "$head" != "$commit" ]]; then
    printf 'Expected upstream commit %s, found %s in %s\n' "$commit" "$head" "$upstream" >&2
    exit 1
fi

"${PYTHON:-python}" "$repo/scripts/adapt_upstream.py" "$upstream"
