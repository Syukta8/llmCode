@echo off
REM ==============================================================================
REM llmCode - Stop llm-dash & Inference Engine Services (Windows)
REM ==============================================================================
setlocal enabledelayedexpansion

set "SCRIPT_DIR=%~dp0"
cd /d "%SCRIPT_DIR%"

set "VENV_PY=%SCRIPT_DIR%src\LLMServer\.venv\Scripts\python.exe"
set "STOP_RC=0"

echo === Stopping llmCode Services ===
if not exist "%VENV_PY%" goto :PROBE_SYSTEM_PY
"%VENV_PY%" "%SCRIPT_DIR%llmcode.py" stop
set "STOP_RC=!errorlevel!"
goto :CLEANUP_PID

:PROBE_SYSTEM_PY
REM Read-only versioned probe (P1-2): never auto-install from a stop path.
set "STOP_PY="
py -3.12 --version >nul 2>&1 && set "STOP_PY=py -3.12"
if not defined STOP_PY py -3.11 --version >nul 2>&1 && set "STOP_PY=py -3.11"
if not defined STOP_PY py -3.10 --version >nul 2>&1 && set "STOP_PY=py -3.10"
if not defined STOP_PY python --version >nul 2>&1 && set "STOP_PY=python"

if not defined STOP_PY (
    echo [ERROR] No Python 3.10+ interpreter found.
    set "STOP_RC=1"
) else (
    !STOP_PY! "%SCRIPT_DIR%llmcode.py" stop 2>nul
    set "STOP_RC=!errorlevel!"
)

:CLEANUP_PID
REM C1: no system-wide taskkill sweeps here - llmcode.py stop kills only PID-registry-owned processes
REM (verified by pid + create_time) and clears config/pids, api_key, agent.env and harness overrides.
if exist "%SCRIPT_DIR%config\llmserver.pid" del /f /q "%SCRIPT_DIR%config\llmserver.pid" >nul 2>&1
echo All llmCode services stopped.
exit /b %STOP_RC%