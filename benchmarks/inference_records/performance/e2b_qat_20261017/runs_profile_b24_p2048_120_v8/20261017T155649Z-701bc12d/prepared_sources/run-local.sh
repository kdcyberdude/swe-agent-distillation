#!/usr/bin/env bash
set -euo pipefail
REPRO_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
exec uv run --no-project "$REPRO_DIR/benchmark.py" "$@"
