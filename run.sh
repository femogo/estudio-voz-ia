#!/usr/bin/env bash
# Arranca el estudio. Uso: ./run.sh [puerto]
set -euo pipefail
cd "$(dirname "$0")"
PORT="${1:-8080}"
exec .venv/bin/uvicorn server.app:app --host 0.0.0.0 --port "$PORT" \
  --timeout-graceful-shutdown 5 --reload
