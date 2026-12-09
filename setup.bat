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

REM Read-only versioned interpreter probe (P1-2): lets the --uninstall early exec work
REM where bare `python` is missing or wrong-version. Existence/--version checks only - never installs.
set "BASE_PY_PROBE="
py -3.12 --version >nul 2>&1 && set "BASE_PY_PROBE=py -3.12"
if not defined BASE_PY_PROBE py -3.11 --version >nul 2>&1 && set "BASE_PY_PROBE=py -3.11"
if not defined BASE_PY_PROBE py -3.10 --version >nul 2>&1 && set "BASE_PY_PROBE=py -3.10"
if not defined BASE_PY_PROBE python -c "import sys; sys.exit(0 if sys.version_info[0] == 3 and sys.version_info[1] in (10, 11, 12, 13) else 1)" >nul 2>&1 && set "BASE_PY_PROBE=python"

REM Check for --uninstall before touching .venv (avoids Windows file lock on .venv\Scripts\python.exe)
set "IS_FULL=0"
set "NON_INTERACTIVE=0"
set "AUTO_PULL=0"
set "PASSTHROUGH_ARGS="
for %%A in (%*) do (
    if /i "%%~A"=="--uninstall" (
        if defined BASE_PY_PROBE (!BASE_PY_PROBE! "%SCRIPT_DIR%llmcode.py" setup %*) else (python "%SCRIPT_DIR%llmcode.py" setup %*)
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
    ) else if /i "%%~A"=="--auto-pull" (
        REM P1-17: deliberately stripped so llmcode.py never sees this flag
        set "AUTO_PULL=1"
    ) else (
        set "PASSTHROUGH_ARGS=!PASSTHROUGH_ARGS! %%~A"
    )
)

set "VENV_DIR=%SCRIPT_DIR%src\LLMServer\.venv"
set "VENV_PY=%VENV_DIR%\Scripts\python.exe"

echo === llmCode Full Setup (Windows) ===

REM Auto-check git remote updates if repository exists (flat goto flow - P1-17 re-invoke needs top-level labels)
if not exist "%SCRIPT_DIR%.git" goto :GIT_SECTION_END
where git >nul 2>&1
if !errorlevel! neq 0 goto :GIT_SECTION_END
echo Checking for remote repository updates via git...
git -C "%SCRIPT_DIR%" fetch --quiet 2>nul
set "LOCAL_SHA="
set "UPSTREAM_SHA="
for /f "tokens=*" %%H in ('git -C "%SCRIPT_DIR%" rev-parse HEAD 2^>nul') do set "LOCAL_SHA=%%H"
for /f "tokens=*" %%U in ('git -C "%SCRIPT_DIR%" rev-parse @{u} 2^>nul') do set "UPSTREAM_SHA=%%U"
if not defined UPSTREAM_SHA goto :GIT_SECTION_END
if "!LOCAL_SHA!"=="!UPSTREAM_SHA!" goto :GIT_SECTION_END
echo.
echo ==========================================================
echo  New updates detected from git remote repository!
echo ==========================================================

if not "!NON_INTERACTIVE!"=="1" goto :PULL_CONFIRM
REM P1-17: non-interactive pulls only when --auto-pull was passed
if not "!AUTO_PULL!"=="1" (
    echo Skipping git pull ^(non-interactive; pass --auto-pull to enable^).
) else (
    echo Auto-pull enabled ^(--auto-pull^): pulling latest changes...
    git -C "%SCRIPT_DIR%" pull --ff-only 2>nul
    if !errorlevel! neq 0 echo Warning: git pull failed. Continuing...
)
goto :GIT_SECTION_END

:PULL_CONFIRM
set /p "PULL_ANS=Run 'git pull' now before continuing setup? [Y/n]: "
if not defined PULL_ANS set "PULL_ANS=y"
if /i not "!PULL_ANS!"=="y" goto :GIT_SECTION_END
echo Pulling latest changes...
git -C "%SCRIPT_DIR%" pull --ff-only 2>nul
if !errorlevel! neq 0 (
    echo Warning: git pull failed. Continuing...
    goto :GIT_SECTION_END
)

REM P1-17: re-invoke so the freshly pulled code runs; guarded against loops via LLMCODE_SETUP_REEXEC (set before call, inherited by the child instance in this same cmd session). `call` is used instead of cmd /c because it handles SCRIPT_DIR paths containing spaces without quote-stripping corruption; errorlevel propagates naturally from the child. The exit /b below stops THIS (stale) instance after the updated-code instance finishes, mirroring exec semantics - otherwise setup work would run twice.
if defined LLMCODE_SETUP_REEXEC goto :GIT_SECTION_END
set "LLMCODE_SETUP_REEXEC=1"
echo Setup will continue with updated code...
set "REEXEC_ARGS=!PASSTHROUGH_ARGS!"
if "!IS_FULL!"=="1" set "REEXEC_ARGS=--full !REEXEC_ARGS!"
call "%SCRIPT_DIR%setup.bat" !REEXEC_ARGS!
exit /b !errorlevel!

:GIT_SECTION_END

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

REM P1-21: track fresh/rebuilt venv so we never short-circuit to check-update with no deps
set "VENV_FRESH=0"

if exist "%VENV_PY%" (
    "%VENV_PY%" -c "import sys; sys.exit(0)" >nul 2>&1
    if !errorlevel! neq 0 (
        echo Rebuilding relocated or corrupted virtual environment at %VENV_DIR%...
        rmdir /s /q "%VENV_DIR%"
        set "VENV_FRESH=1"
    )
)

if not exist "%VENV_PY%" (
    echo Creating virtual environment at %VENV_DIR% using !BASE_PY!...
    !BASE_PY! -m venv "%VENV_DIR%"
    if !errorlevel! neq 0 (
        echo [ERROR] Failed to create Python virtual environment at %VENV_DIR%.
        exit /b !errorlevel!
    )
    set "VENV_FRESH=1"
)

REM P1-21: fresh/rebuilt venv or missing deps must not short-circuit to check-update -
REM force a full pass so requirements.txt (+litellm) get (re)installed.
set "DEPS_CHECK=0"
if "%VENV_FRESH%"=="1" set "DEPS_CHECK=1"
if "!DEPS_CHECK!"=="0" (
    "%VENV_PY%" -c "import fastapi, uvicorn" >nul 2>&1 || set "DEPS_CHECK=1"
)
if "!DEPS_CHECK!"=="1" (
    if "%IS_FULL%"=="0" echo [INFO] Virtual environment is new or missing dashboard dependencies ^(fastapi/uvicorn^); forcing full setup.
    set "IS_FULL=1"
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