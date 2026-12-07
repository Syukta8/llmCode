@echo off
REM ==============================================================================
REM llmCode - Unified Installer, Hardware Scanner & Uninstaller (Windows 10/11)
REM Supports:
REM   setup.bat              -> Full interactive setup (hardware.json, engines, venv agents)
REM   setup.bat --uninstall          -> Uninstall venv, engines, binaries, configs (prompts for models)
REM   setup.bat --uninstall --full   -> Complete uninstall including downloaded models/
REM ==============================================================================
setlocal enabledelayedexpansion

set "SCRIPT_DIR=%~dp0"
cd /d "%SCRIPT_DIR%"

REM Check for --uninstall before touching .venv (avoids Windows file lock on .venv\Scripts\python.exe)
set "IS_FULL=0"
set "NON_INTERACTIVE=0"
set "PASSTHROUGH_ARGS="
for %%A in (%*) do (
    if /i "%%~A"=="--uninstall" (
        python "%SCRIPT_DIR%llmcode.py" setup %*
        exit /b !errorlevel!
    ) else if /i "%%~A"=="--full" (
        set "IS_FULL=1"
    ) else if /i "%%~A"=="-y" (
        set "NON_INTERACTIVE=1"
        set "PASSTHROUGH_ARGS=!PASSTHROUGH_ARGS! %%~A"
    ) else if /i "%%~A"=="--yes" (
        set "NON_INTERACTIVE=1"
        set "PASSTHROUGH_ARGS=!PASSTHROUGH_ARGS! %%~A"
    ) else if /i "%%~A"=="--non-interactive" (
        set "NON_INTERACTIVE=1"
        set "PASSTHROUGH_ARGS=!PASSTHROUGH_ARGS! %%~A"
    ) else (
        set "PASSTHROUGH_ARGS=!PASSTHROUGH_ARGS! %%~A"
    )
)

set "VENV_DIR=%SCRIPT_DIR%src\LLMServer\.venv"
set "VENV_PY=%VENV_DIR%\Scripts\python.exe"

echo === llmCode Full Setup (Windows) ===

REM Auto-check git remote updates if repository exists
if exist "%SCRIPT_DIR%.git" (
    where git >nul 2>&1
    if !errorlevel! equ 0 (
        echo Checking for remote repository updates via git...
        git -C "%SCRIPT_DIR%" fetch --quiet 2>nul
        set "LOCAL_SHA="
        set "UPSTREAM_SHA="
        for /f "tokens=*" %%H in ('git -C "%SCRIPT_DIR%" rev-parse HEAD 2^>nul') do set "LOCAL_SHA=%%H"
        for /f "tokens=*" %%U in ('git -C "%SCRIPT_DIR%" rev-parse @{u} 2^>nul') do set "UPSTREAM_SHA=%%U"
        if defined UPSTREAM_SHA if not "!LOCAL_SHA!"=="!UPSTREAM_SHA!" (
            echo.
            echo ==========================================================
            echo  New updates detected from git remote repository!
            echo ==========================================================
            if "!NON_INTERACTIVE!"=="1" (
                echo Non-interactive run detected: pulling latest changes...
                git -C "%SCRIPT_DIR%" pull --ff-only || echo Warning: git pull failed. Continuing...
            ) else (
                set /p "PULL_ANS=Run 'git pull' now before continuing setup? [Y/n]: "
                if not defined PULL_ANS set "PULL_ANS=y"
                if /i "!PULL_ANS!"=="y" (
                    echo Pulling latest changes...
                    git -C "%SCRIPT_DIR%" pull --ff-only || echo Warning: git pull failed. Continuing...
                )
            )
        )
    )
)

set "BASE_PY="
py -3.12 --version >nul 2>&1 && set "BASE_PY=py -3.12"
if not defined BASE_PY py -3.11 --version >nul 2>&1 && set "BASE_PY=py -3.11"
if not defined BASE_PY py -3.10 --version >nul 2>&1 && set "BASE_PY=py -3.10"
if not defined BASE_PY python -c "import sys; sys.exit(0 if sys.version_info[0] == 3 and sys.version_info[1] in (10, 11, 12, 13) else 1)" >nul 2>&1 && set "BASE_PY=python"

if not defined BASE_PY (
    echo [MISSING] Python 3.10 to 3.13 not found in PATH.
    if "!NON_INTERACTIVE!"=="1" (
        echo Manual guidance: Install Python 3.12 from https://www.python.org/downloads/ and check "Add Python to PATH".
        exit /b 1
    )
    set /p "AUTO_PY=Permit auto-install of Python 3.12 via winget? [y/N]: "
    if /i "!AUTO_PY!"=="y" (
        winget install -e --id "Python.Python.3.12" --source winget
        set "BASE_PY=py -3.12"
    ) else (
        echo Manual guidance: Install Python 3.12 from https://www.python.org/downloads/ and check "Add Python to PATH".
        exit /b 1
    )
)

if exist "%VENV_PY%" (
    "%VENV_PY%" -c "import sys; sys.exit(0)" >nul 2>&1
    if !errorlevel! neq 0 (
        echo Rebuilding relocated or corrupted virtual environment at %VENV_DIR%...
        rmdir /s /q "%VENV_DIR%"
    )
)

if not exist "%VENV_PY%" (
    echo Creating virtual environment at %VENV_DIR% using !BASE_PY!...
    !BASE_PY! -m venv "%VENV_DIR%"
    if !errorlevel! neq 0 (
        echo [ERROR] Failed to create Python virtual environment at %VENV_DIR%.
        exit /b !errorlevel!
    )
)

if "%IS_FULL%"=="0" if exist "%SCRIPT_DIR%config\deploy_state.json" (
    echo Existing deployment detected. Running incremental update check...
    "%VENV_PY%" "%SCRIPT_DIR%llmcode.py" check-update !PASSTHROUGH_ARGS!
    exit /b !errorlevel!
)

echo Installing core dashboard dependencies...
"%VENV_PY%" -m pip install --upgrade pip setuptools wheel -q --no-warn-script-location
if !errorlevel! neq 0 (
    echo [ERROR] Failed to upgrade pip in virtual environment.
    exit /b !errorlevel!
)

"%VENV_PY%" -m pip install -q --no-warn-script-location -r "%SCRIPT_DIR%src\LLMServer\requirements.txt"
if !errorlevel! neq 0 (
    echo [ERROR] Failed to install core dashboard dependencies.
    exit /b !errorlevel!
)

echo Running hardware scanner, backend engine setup, and CLI agent installer...
"%VENV_PY%" "%SCRIPT_DIR%llmcode.py" setup !PASSTHROUGH_ARGS!
if !errorlevel! neq 0 (
    echo [ERROR] llmCode setup failed.
    exit /b !errorlevel!
)

echo.
echo === llmCode Setup Complete ===
echo   Launch dashboard : launch.bat
echo   Stop services    : stop.bat
echo   Uninstall all    : setup.bat --uninstall
