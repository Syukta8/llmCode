@echo off
REM ==============================================================================
REM llmCode - Launch llm-dash Service (Windows)
REM Auto-verifies paths in config\config.json, starts llm-dash daemon in background,
REM and opens the browser.
REM ==============================================================================
setlocal enabledelayedexpansion

set "SCRIPT_DIR=%~dp0"
cd /d "%SCRIPT_DIR%"

set "OPENCODE_DISABLE_CLAUDE_CODE_SKILLS=1"

set "VENV_PY=%SCRIPT_DIR%src\LLMServer\.venv\Scripts\python.exe"

if not exist "%VENV_PY%" (
    echo Virtual environment missing. Running setup.bat first...
    call "%SCRIPT_DIR%setup.bat"
    if !errorlevel! neq 0 (
        echo [ERROR] setup.bat failed with exit code !errorlevel!.
        exit /b !errorlevel!
    )
)

REM P1-21/P1-12: verify dashboard deps import before launching; reinstall via full setup on failure.
"%VENV_PY%" -c "import fastapi, uvicorn" >nul 2>&1
if !errorlevel! neq 0 (
    echo [ERROR] Dashboard dependencies missing or broken in venv. Running setup.bat --full...
    call "%SCRIPT_DIR%setup.bat" --full
    if !errorlevel! neq 0 (
        echo [ERROR] setup.bat failed with exit code !errorlevel!.
        exit /b !errorlevel!
    )
)

REM P1-12: run synchronously so the daemon readiness report and non-zero exit codes are never swallowed.
"%VENV_PY%" "%SCRIPT_DIR%llmcode.py" dash --daemon %*
exit /b !errorlevel!
