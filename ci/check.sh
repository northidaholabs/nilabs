#!/usr/bin/env bash
# Local CI gate for northidaholabs/nilabs (runs before push/PR).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

echo "==> ruff check src tests"
ruff check src tests

echo "==> pytest"
PYTHONPATH=src python3 -m pytest -v
