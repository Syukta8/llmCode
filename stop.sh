#!/usr/bin/env bash
# ==============================================================================
# llmCode - Stop llm-dash & Inference Engine Services (Linux & macOS)
# ==============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

VENV_PY="$SCRIPT_DIR/src/LLMServer/.venv/bin/python3"
if [[ -x "$VENV_PY" ]]; then
    PYTHON_CMD="$VENV_PY"
else
    # Read-only versioned probe (P1-2): never auto-install from a stop path.
    STOP_PY=""
    for cand in python3.12 python3.11 python3.10 python3 python; do
        if command -v "$cand" &>/dev/null; then
            STOP_PY="$cand"
            break
        fi
    done
    if [[ -z "$STOP_PY" ]]; then
        echo "[ERROR] No Python 3.10+ interpreter found." >&2
        exit 1
    fi
    PYTHON_CMD="$STOP_PY"
fi

echo "=== Stopping llmCode Services ==="
"$PYTHON_CMD" "$SCRIPT_DIR/llmcode.py" stop || true

# Clean up any remaining PID files
rm -f "$SCRIPT_DIR/config/llmserver.pid" "$HOME/.local/share/llmCode/llmserver.pid" 2>/dev/null || true
echo "All llmCode services stopped."
