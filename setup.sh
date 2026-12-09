#!/usr/bin/env bash
# ==============================================================================
# llmCode - Unified Installer, Hardware Scanner & Uninstaller (Linux & macOS)
# Supports:
#   ./setup.sh              -> Full interactive setup (hardware.json, engines, venv agents)
#   ./setup.sh --uninstall         -> Uninstall venv, engines, binaries, configs (prompts for models)
#   ./setup.sh --uninstall --full  -> Complete uninstall including downloaded models/
# ==============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

OS_NAME="$(uname -s)"
VENV_DIR="$SCRIPT_DIR/src/LLMServer/.venv"
VENV_PY="$VENV_DIR/bin/python3"
VENV_PIP="$VENV_DIR/bin/pip"

# Read-only versioned interpreter probe (P1-2): lets --uninstall / early exec work
# where bare `python3` is missing or wrong-version. Existence checks only - never installs.
PROBE_PY=""
for cand in python3.12 python3.11 python3.10; do
    if command -v "$cand" &>/dev/null; then
        PROBE_PY="$cand"
        break
    fi
done
if [[ -z "$PROBE_PY" ]] && command -v python3 &>/dev/null; then
    if [[ "$(python3 -c 'import sys; print(1 if 10 <= sys.version_info.minor < 14 and sys.version_info.major == 3 else 0)' 2>/dev/null || echo 0)" == "1" ]]; then
        PROBE_PY="python3"
    fi
fi
if [[ -z "$PROBE_PY" ]] && command -v python &>/dev/null; then
    if [[ "$(python -c 'import sys; print(1 if 10 <= sys.version_info.minor < 14 and sys.version_info.major == 3 else 0)' 2>/dev/null || echo 0)" == "1" ]]; then
        PROBE_PY="python"
    fi
fi

# Handle --uninstall before touching or creating .venv
IS_FULL=0
NON_INTERACTIVE=0
AUTO_PULL=0
PASSTHROUGH_ARGS=()
for arg in "$@"; do
    if [[ "$arg" == "--uninstall" ]]; then
        exec "${PROBE_PY:-python3}" "$SCRIPT_DIR/llmcode.py" setup "$@"
    elif [[ "$arg" == "--full" ]]; then
        IS_FULL=1
    elif [[ "$arg" == "--auto-pull" ]]; then
        # Stripped deliberately so llmcode.py never sees it (P1-17)
        AUTO_PULL=1
    elif [[ "$arg" == "-y" || "$arg" == "--yes" || "$arg" == "--non-interactive" ]]; then
        NON_INTERACTIVE=1
        PASSTHROUGH_ARGS+=("$arg")
    else
        PASSTHROUGH_ARGS+=("$arg")
    fi
done

echo "=== llmCode Full Setup ($OS_NAME) ==="

# Auto-check git remote updates if repository exists
if [[ -d "$SCRIPT_DIR/.git" ]] && command -v git &>/dev/null; then
    echo "Checking for remote updates via git..."
    if git -C "$SCRIPT_DIR" fetch --quiet 2>/dev/null; then
        LOCAL_SHA="$(git -C "$SCRIPT_DIR" rev-parse HEAD 2>/dev/null || echo "")"
        UPSTREAM_SHA="$(git -C "$SCRIPT_DIR" rev-parse '@{u}' 2>/dev/null || echo "")"
        if [[ -n "$UPSTREAM_SHA" ]] && [[ "$LOCAL_SHA" != "$UPSTREAM_SHA" ]]; then
            echo ""
            echo "=========================================================="
            echo " New updates detected from git remote repository!"
            echo "=========================================================="
            if [[ "$NON_INTERACTIVE" == "1" || ! -t 0 ]]; then
                # P1-17: non-interactive pulls only when --auto-pull was passed
                if [[ "$AUTO_PULL" == "1" ]]; then
                    echo "Auto-pull enabled (--auto-pull): pulling latest changes..."
                    git -C "$SCRIPT_DIR" pull --ff-only || {
                        echo "Warning: git pull failed (conflict or uncommitted changes). Continuing..."
                    }
                else
                    echo "Skipping git pull (non-interactive; pass --auto-pull to enable)."
                fi
            else
                read -r -p "Run 'git pull' now before continuing setup? [Y/n]: " pull_ans
                if [[ -z "$pull_ans" || "$pull_ans" =~ ^[Yy]$ ]]; then
                    echo "Pulling latest changes..."
                    if git -C "$SCRIPT_DIR" pull --ff-only; then
                        # Re-exec so the freshly pulled code runs (guarded against loops)
                        if [[ -z "${LLMCODE_SETUP_REEXEC:-}" ]]; then
                            export LLMCODE_SETUP_REEXEC=1
                            REEXEC_ARGS=()
                            if [[ "$IS_FULL" == "1" ]]; then
                                REEXEC_ARGS+=("--full")
                            fi
                            if (( ${#PASSTHROUGH_ARGS[@]} > 0 )); then
                                REEXEC_ARGS+=("${PASSTHROUGH_ARGS[@]}")
                            fi
                            exec bash "$SCRIPT_DIR/setup.sh" ${REEXEC_ARGS[@]+"${REEXEC_ARGS[@]}"}
                        fi
                    else
                        echo "Warning: git pull failed (conflict or uncommitted changes). Continuing..."
                    fi
                fi
            fi
        fi
    fi
fi

# 1. Discover compatible Python (preferring 3.12 -> 3.11 -> 3.10 -> 3.13 for prebuilt agent wheels)
PYTHON_BIN=""
for candidate in python3.12 python3.11 python3.10 python3.13; do
    if command -v "$candidate" &>/dev/null; then
        PYTHON_BIN="$(command -v "$candidate")"
        break
    fi
done

if [[ -z "$PYTHON_BIN" ]] && command -v python3 &>/dev/null; then
    is_compat="$(python3 -c 'import sys; print(1 if 10 <= sys.version_info.minor < 14 and sys.version_info.major == 3 else 0)' 2>/dev/null || echo 0)"
    if [[ "$is_compat" == "1" ]]; then
        PYTHON_BIN="$(command -v python3)"
    fi
fi

if [[ -z "$PYTHON_BIN" ]]; then
    echo "[MISSING] Compatible Python 3.10 - 3.13 not found (required for agent wheel compatibility)."
    if [[ "$NON_INTERACTIVE" == "1" || ! -t 0 ]]; then
        echo "Manual guidance: Install Python 3.11 or 3.12 via system package manager or https://www.python.org"
        exit 1
    fi
    read -r -p "Permit auto-install of Python 3.12 now? [y/N]: " ans
    if [[ "$ans" =~ ^[Yy]$ ]]; then
        if [[ "$OS_NAME" == "Darwin" ]]; then
            brew install python@3.12
            PYTHON_BIN="$(brew --prefix)/bin/python3.12"
        elif command -v apt-get &>/dev/null; then
            sudo apt-get update && sudo apt-get install -y python3.12 python3.12-venv python3-pip
            PYTHON_BIN="$(command -v python3.12 || command -v python3)"
        elif command -v dnf &>/dev/null; then
            sudo dnf install -y python3.12 python3-pip
            PYTHON_BIN="$(command -v python3.12 || command -v python3)"
        elif command -v pacman &>/dev/null; then
            sudo pacman -S --noconfirm python python-pip
            PYTHON_BIN="$(command -v python3)"
        fi
    else
        echo "Manual guidance: Install Python 3.11 or 3.12 via system package manager or https://www.python.org"
        exit 1
    fi
fi

PY_VER="$("$PYTHON_BIN" -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')"
echo "Using Python $PY_VER ($PYTHON_BIN)"

# 2. Check or rebuild virtualenv
VENV_FRESH=0
if [[ -d "$VENV_DIR" ]]; then
    if ! "$VENV_PY" -c "import sys; sys.exit(0)" 2>/dev/null; then
        echo "Rebuilding relocated/corrupted virtual environment at $VENV_DIR..."
        rm -rf "$VENV_DIR"
        VENV_FRESH=1
    fi
fi

if [[ ! -d "$VENV_DIR" ]]; then
    echo "Creating virtual environment at $VENV_DIR using $PYTHON_BIN..."
    if ! "$PYTHON_BIN" -m venv "$VENV_DIR"; then
        echo "[MISSING] python3-venv package required."
        if command -v apt-get &>/dev/null; then
            if [[ "$NON_INTERACTIVE" == "1" || ! -t 0 ]]; then
                echo "Run manually: sudo apt-get install -y python3-venv"
                exit 1
            fi
            read -r -p "Permit auto-install of python3-venv via apt? [y/N]: " ans
            if [[ "$ans" =~ ^[Yy]$ ]]; then
                sudo apt-get update && sudo apt-get install -y python3-venv
                "$PYTHON_BIN" -m venv "$VENV_DIR"
                VENV_FRESH=1
            else
                echo "Run manually: sudo apt-get install -y python3-venv"
                exit 1
            fi
        else
            exit 1
        fi
    else
        VENV_FRESH=1
    fi
fi

# P1-21: fresh/rebuilt/broken venv must not short-circuit to check-update -
# force a full pass so requirements.txt (+litellm) get (re)installed.
if [[ "$IS_FULL" -eq 0 ]] && { [[ "$VENV_FRESH" == "1" ]] || ! "$VENV_PY" -c "import fastapi, uvicorn" &>/dev/null; }; then
    IS_FULL=1
    echo "[INFO] Virtual environment is new or missing dashboard dependencies (fastapi/uvicorn); forcing full setup."
fi

# Check for existing deployment and perform incremental update check
DEPLOY_STATE="$SCRIPT_DIR/config/deploy_state.json"
if [[ "$IS_FULL" -eq 0 ]] && [[ -f "$DEPLOY_STATE" ]]; then
    echo "Existing deployment detected. Running incremental update check..."
    "$VENV_PY" "$SCRIPT_DIR/llmcode.py" check-update ${PASSTHROUGH_ARGS[@]+"${PASSTHROUGH_ARGS[@]}"}
    exit 0
fi

# 3. Install core dashboard requirements
echo "Installing core dashboard dependencies..."
"$VENV_PIP" install --upgrade pip setuptools wheel -q --no-warn-script-location
"$VENV_PIP" install -q --no-warn-script-location -r "$SCRIPT_DIR/src/LLMServer/requirements.txt"

# 4. Run hardware scan, engine compiler/downloader, and venv CLI agents setup
"$VENV_PY" "$SCRIPT_DIR/llmcode.py" setup ${PASSTHROUGH_ARGS[@]+"${PASSTHROUGH_ARGS[@]}"}

echo ""
echo "=== llmCode Setup Complete ==="
echo "  Launch dashboard : ./launch.sh"
echo "  Stop services    : ./stop.sh"
echo "  Uninstall all    : ./setup.sh --uninstall"
