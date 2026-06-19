#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CONDA_ROOT="${CONDA_ROOT:-$HOME/miniconda3}"
CONDA_BIN="$CONDA_ROOT/bin/conda"
ENV_NAME="${MULTIPA_CONDA_ENV:-multipa}"
HOST="${MULTIPA_WEB_HOST:-0.0.0.0}"
PORT="${MULTIPA_WEB_PORT:-8000}"
HF_OFFLINE="${MULTIPA_HF_OFFLINE:-1}"

if [[ ! -x "$CONDA_BIN" ]]; then
  echo "conda not found: $CONDA_BIN" >&2
  exit 1
fi

cd "$REPO_ROOT"

echo "repo_root=$REPO_ROOT"
echo "conda_env=$ENV_NAME"
echo "host=$HOST"
echo "port=$PORT"
echo "hf_offline=$HF_OFFLINE"

MULTIPA_HF_OFFLINE="$HF_OFFLINE" \
HF_HUB_OFFLINE="$HF_OFFLINE" \
TRANSFORMERS_OFFLINE="$HF_OFFLINE" \
HF_DATASETS_OFFLINE="$HF_OFFLINE" \
HF_HUB_DISABLE_TELEMETRY=1 \
HF_HUB_DISABLE_PROGRESS_BARS=1 \
"$CONDA_BIN" run --no-capture-output -n "$ENV_NAME" python -m uvicorn \
  webapp.backend.app:app \
  --host "$HOST" \
  --port "$PORT"
