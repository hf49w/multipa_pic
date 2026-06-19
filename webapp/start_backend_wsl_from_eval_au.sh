#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DEFAULT_EVAL_AU_PATH="/mnt/d/研究生/coze/科大讯飞/eval_au.py"
EVAL_AU_PATH="${MULTIPA_EVAL_AU_PATH:-$DEFAULT_EVAL_AU_PATH}"

if [[ ! -f "$EVAL_AU_PATH" ]]; then
  echo "eval_au.py not found: $EVAL_AU_PATH" >&2
  echo "You can override it with MULTIPA_EVAL_AU_PATH=/path/to/eval_au.py" >&2
  exit 1
fi

mapfile -t LLM_VALUES < <(
  python3 - "$EVAL_AU_PATH" <<'PY'
from pathlib import Path
import re
import sys

path = Path(sys.argv[1])
text = path.read_text(encoding="utf-8", errors="ignore")

patterns = {
    "base_url": r'BASE_URL\s*=\s*"([^"]+)"',
    "model": r'MODEL\s*=\s*"([^"]+)"',
    "api_key": r'API_KEY\s*=\s*"([^"]+)"',
}

values = {}
for key, pattern in patterns.items():
    matches = re.findall(pattern, text)
    if not matches:
        raise SystemExit(f"Could not find {key} in {path}")
    values[key] = matches[-1]

print(values["base_url"])
print(values["model"])
print(values["api_key"])
PY
)

if [[ "${#LLM_VALUES[@]}" -ne 3 ]]; then
  echo "Failed to parse BASE_URL / MODEL / API_KEY from: $EVAL_AU_PATH" >&2
  exit 1
fi

export MULTIPA_LLM_BASE_URL="${LLM_VALUES[0]}"
export MULTIPA_LLM_MODEL="${LLM_VALUES[1]}"
export MULTIPA_LLM_API_KEY="${LLM_VALUES[2]}"
export MULTIPA_ENABLE_LLM_FEEDBACK="${MULTIPA_ENABLE_LLM_FEEDBACK:-1}"

echo "eval_au_path=$EVAL_AU_PATH"
echo "llm_base_url=$MULTIPA_LLM_BASE_URL"
echo "llm_model=$MULTIPA_LLM_MODEL"
echo "llm_feedback_enabled=$MULTIPA_ENABLE_LLM_FEEDBACK"

exec "$REPO_ROOT/webapp/start_backend_wsl.sh"
