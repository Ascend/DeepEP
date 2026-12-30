#!/usr/bin/env bash
set -euo pipefail
base=$(cd -- "$(dirname -- "$0")" && pwd -P)
if [[ -f "$base/p50/controller.py" ]]; then
    exec python3 -B "$base/p50/controller.py" "$@"
fi
exec python3 -B "$base/controller.py" "$@"
