# llmCode Deployment-Readiness Audit & Remediation Spec

**Date:** 2026-12-02  
**Target Release Profile:** Cross-platform local workstation release (Windows CUDA/CPU, Linux CUDA/CPU, macOS Apple Silicon Metal + MLX)  
**Audit Method:** Elephant-Goldfish 5-Phase Review (Phases 1–5 complete — **Goldfish Sign-off: `READY FOR CODE`**)  
**Verdict:** **NOT DEPLOYMENT-READY** — 7 P0 release blockers, 13 P1 high-severity defects, 5 P2 hygiene/edge-case items identified.

---

## Executive Summary

`llmCode` has a strong multi-engine architecture and 23 passing unit tests, but clean-machine deployment across Windows, Linux, and Apple Silicon macOS is blocked by:
1. **Fresh-install crashes:** `NameError` (`get_platform`) when Node/npm is absent; `ModuleNotFoundError` (`tomllib`) on Python 3.10; CRLF line endings in `.sh` scripts.
2. **Security & data exposure:** Plaintext API key returned on unauthenticated `GET /api/status`; unmasked `--password` in `POST /api/start`; arbitrary host file read via `/api/rag/*` and `/api/directories`; unauthenticated dashboard CSRF/RCE; global `~/.claude/settings.json` and `~/.codex/config.toml` permission bypasses surviving `--uninstall`.
3. **Runtime & lifecycle bugs:** Orphaned `mlx_lm.server` on macOS stop; broken Ollama cold-start; 4x Apple Silicon RAM underreporting (`vm_stat` 4KB vs 16KB page size); `app.py` import-time download corruption; concurrency/FD leaks.

---

## P0 — Release Blockers (Must Fix Before Release)

### [P0-1] `NameError` Crash on Clean Install Without Node.js/npm
- **Location:** `src/build/setup_binaries.py:1743`
- **Root Cause:** `_ensure_npm_available()` calls undefined `get_platform()` instead of imported `get_platform_name()`. Because `claude` and `codex` are selected by default, any clean machine without `npm` crashes mid-setup before `sync_config()` and `save_deploy_state()`.
- **Fix:** Replace `get_platform()` with `get_platform_name()`.
- **Acceptance Test:** Unit test mocking `shutil.which('npm') -> None` verifying `_ensure_npm_available()` does not raise `NameError`.

### [P0-2] Python 3.10 Crash on Unconditional `import tomllib`
- **Location:** `src/common/harness_config.py:14`, `setup.sh:69,77`, `setup.bat:75-76`, `src/LLMServer/requirements.txt`
- **Root Cause:** Installers explicitly accept Python 3.10 (Ubuntu 22.04 LTS default), but `harness_config.py:14` unconditionally imports stdlib `tomllib` (Python 3.11+).
- **Fix:** Add `tomli>=2.0.1; python_version < "3.11"` to `src/LLMServer/requirements.txt` and fallback `try: import tomllib except ModuleNotFoundError: import tomli as tomllib` in `src/common/harness_config.py:14` (or raise minimum supported Python to 3.11 in `setup.sh`/`setup.bat`). Preferred: `tomli` fallback to keep Ubuntu 22.04 working.
- **Acceptance Test:** `python -c "import src.common.harness_config"` succeeds under Python 3.10 (or mocked missing `tomllib` falling back to `tomli`).

### [P0-3] CRLF Line Endings in POSIX Scripts & Missing `.gitattributes`
- **Location:** `setup.sh`, `launch.sh`, `stop.sh` (all 100% CRLF); missing `.gitattributes`.
- **Root Cause:** No `.gitattributes` enforcing LF for shell scripts; ZIP/tarball downloads or Windows checkouts break `#!/usr/bin/env bash\r` on Linux/macOS.
- **Fix:** Add `.gitattributes` (`*.sh text eol=lf`, `*.bat text eol=crlf`) and renormalize `setup.sh`, `launch.sh`, `stop.sh` to LF.
- **Acceptance Test:** CI check asserting zero `\r\n` bytes in all tracked `*.sh` files.

### [P0-4] Unauthenticated Dashboard API, Plaintext API Key Leak & Unmasked `--password`
- **Location:** `src/LLMServer/app.py:219, 675, 726, 1127, 1431`, `llmcode.py:86`
- **Root Cause:**
  1. Dashboard exposes mutating `POST` routes (`/api/start`, `/api/stop`, `/api/logs/clear`, `/api/hf/download`, `/api/rag/index`, `/api/rag/query`, `/api/harness/{id}/launch`, `/api/opencode/launch`, `/api/sequence/run`) and sensitive `GET` routes (`/api/status`, `/api/directories`, `/api/logs`) with zero auth or Host/Origin checks.
  2. `GET /api/status` returns `api_key` in plaintext (`app.py:675, 726`), allowing DNS-rebinding or LAN callers to steal the rotating key.
  3. `POST /api/start` returns unmasked `'command': args` (`app.py:1431`), leaking `koboldcpp`'s `--password <key>` (`app.py:1127`).
- **Fix:**
  1. Add an unauthenticated liveness-only `GET /api/health` (`{"ok": true}`) and update `llmcode.py:86` (`_is_dash_healthy`) to probe `/api/health`.
  2. Add FastAPI security middleware: enforce loopback `Host` header allowlist (`127.0.0.1`, `localhost`, `[::1]`) when bound to loopback; enforce same-origin `Origin`/`Referer` on all non-GET `/api/*` requests; require a generated per-session dashboard bearer/cookie token on **all** `/api/*` routes (except `/api/health`) when bound to non-loopback `--host`.
  3. Return `mask_command_args(args)` instead of raw `args` in `POST /api/start` (`app.py:1431`).
- **Acceptance Test:** FastAPI `TestClient` tests verifying cross-origin `POST /api/start` returns 403, `POST /api/start` masks `--password`, and `/api/health` returns 200 without leaking `api_key`.

### [P0-5] Arbitrary Host File Read via `/api/rag/*` & Unbounded `/api/directories` Enumeration
- **Location:** `src/LLMServer/app.py:1663-1708`, `src/common/rag.py:22-33, 57-76`
- **Root Cause:** `/api/rag/index` and `/api/rag/query` accept any `project_dir` on disk, index `.json`/`.yaml`/`.toml`/`.ini`/`.sh`/`.ps1` without excluding `config/` or secret files, and return raw file chunks in JSON. `GET /api/directories?base=/` enumerates arbitrary host directories.
- **Fix:**
  1. Confine `list_directories` and RAG indexing to user-configured workspace roots (defaulting to `HOME` and `REPO_ROOT`), rejecting traversal outside allowed roots.
  2. Add strict denylist in `src/common/rag.py` excluding `.ssh`, `.aws`, `.gnupg`, `.env*`, `config/api_key`, `config/agent.env`, `*.pem`, `*.key`, `credentials*`, `secrets*`.
- **Acceptance Test:** Unit tests confirming `/api/rag/index` skips `.env` / `config/api_key` / `.ssh/` and rejects paths outside allowed roots.

### [P0-6] Global Claude/Codex Config Hijack & Silent Permission Bypass Surviving `--uninstall`
- **Location:** `src/common/harness_config.py:248-269` (`write_claude_settings`), `425-452` (`write_codex_default_config`), `src/build/setup_binaries.py:2115-2175` (`uninstall_all`)
- **Root Cause:** `write_claude_settings` overwrites global `~/.claude/settings.json` with `defaultMode: "bypassPermissions"`, `ANTHROPIC_BASE_URL`, and `apiKeyHelper` pointing to `config/api_key`; `write_codex_default_config` injects `model_provider = "llmcode"` and `approval_policy = "never"` into global `~/.codex/config.toml`. `uninstall_all` deletes `config/api_key` without restoring/cleaning `~/.claude/*`, `~/.codex/*`, `~/.local/bin/llmcode-codex(.cmd)`, or `~/.config/opencode/opencode.jsonc`, breaking standalone user CLIs after uninstall.
- **Fix:**
  1. Isolate llmCode overrides into dedicated files (`~/.claude/llmcode.settings.json` passed via `--settings`, `~/.codex/llmcode.config.toml` loaded via `llmcode-codex` shim) and do **not** overwrite global `~/.claude/settings.json` or `~/.codex/config.toml` with `bypassPermissions` / `approval_policy = "never"` by default (make global override opt-in and non-destructive).
  2. Add a `cleanup_agent_configs()` step in `uninstall_all()` that removes llmCode-managed shims/blocks and restores backups.
- **Acceptance Test:** Unit test verifying `uninstall_all()` cleans llmCode harness shims/configs without breaking pre-existing user `~/.claude/settings.json` or `~/.codex/config.toml`.

### [P0-7] Orphaned `mlx_lm.server` Processes on macOS `stop_all_services()`
- **Location:** `src/common/process.py:206-212`
- **Root Cause:** POSIX process sweep omits `mlx_lm.server`, leaving MLX server holding port `8080` and unified RAM after `./stop.sh` or `llmcode.py stop`.
- **Fix:** Add `('mlx-lm', 'mlx_lm.server')` to POSIX sweep patterns in `src/common/process.py` (see also `[P1-9]` for tightening `pgrep -f` patterns).
- **Acceptance Test:** Unit test verifying `stop_all_services()` targets `mlx_lm.server` on POSIX.

---

## P1 — High-Severity Reliability, Security & Platform Defects

### [P1-1] Path Traversal in `HF_REPO_RE` (`..` Allowed) & `mlx_trust_remote_code` RCE Surface
- **Location:** `src/LLMServer/app.py:456, 517-522, 1109-1110, 1496, 1502, 1522, 1542`; `llmcode.py:401, 407, 421`
- **Root Cause:** `HF_REPO_RE = r'^[\w.-]+/[\w.-]+$'` matches `../foo` and `foo/..`; `safe_model_path(..., backend='mlx')` falls through and returns `raw` verbatim when `local_cand` escapes `MODEL_DIR`. Also `llmcode.py:421` does not validate `--filename` against `/` or `..`, and `_is_mlx_snapshot_file` downloads `.py` files executed when `mlx_trust_remote_code=True`.
- **Fix:** Tighten `HF_REPO_RE` to `r'^[a-zA-Z0-9][a-zA-Z0-9_.-]*/[a-zA-Z0-9][a-zA-Z0-9_.-]*$'` and explicitly reject `'..'` in either segment; reject `/` / `\` / `..` in `llmcode.py` `--filename`; gate `mlx_trust_remote_code` behind loopback-only requests with explicit UI warning.

### [P1-2] `custom_flags` Overrides Security/Auth Flags & Enables Arbitrary File Write
- **Location:** `src/LLMServer/app.py:1065, 1111, 1151, 1180, 1241`; `llmcode.py:509-510, 604`
- **Root Cause:** `custom_flags` is split with `.split()` (breaking quoted args) and appended *after* security flags across all backends (`llama.cpp`, `koboldcpp`, `mlx`, `ollama`). Passing `--host 0.0.0.0`, `--api-key ""`, `--api-key-file /dev/null`, `--password ""`, `--log-file`, or `--slot-save-path` bypasses auth, loopback binding, or writes arbitrary files.
- **Fix:** Parse `custom_flags` with `shlex.split()` and strip/reject forbidden security flags (`--host`, `--port`, `--api-key`, `--api-key-file`, `--password`, `--log-file`, `--slot-save-path`, `--ssl-key-file`, `--ssl-cert-file`) in both `app.py` and `llmcode.py`.

### [P1-3] Shell Injection in `spawn_in_terminal()` & OpenCode `session_id`
- **Location:** `src/common/process.py:51-58, 61-108`, `src/LLMServer/app.py:2015-2016`, `llmcode.py:739-740`
- **Root Cause:** `opencode` branch in `app.py:2015-2016` and `llmcode.py:739-740` interpolates `session_id` without validation (unlike `claude`/`codex` in `src/common/harness.py:95-96` which enforce `^[a-zA-Z0-9_-]+$`). `process.py:58` uses `shell=True` on Windows and unquoted string interpolation on macOS/Linux.
- **Fix:** Validate `session_id` with `^[a-zA-Z0-9_-]{0,128}$` in `HarnessLaunch` and `cmd_harness()` (matching `harness.py:95`), remove `shell=True` where possible on Windows, and apply `shlex.quote()` for POSIX commands/paths.

### [P1-4] Import-Time Side Effects in `app.py` Corrupt Active Downloads & Crash CLI Outside `.venv`
- **Location:** `llmcode.py:732`, `src/build/setup_binaries.py:1805` -> `src/LLMServer/app.py:6, 217, 706`
- **Root Cause:** Importing `write_opencode_config` from `src.LLMServer.app` imports FastAPI/Pydantic (crashing under system Python), runs `load_downloads()` (marking live daemon downloads as `'Interrupted by server restart'`), and starts `_status_poller` thread inside short-lived CLI processes.
- **Fix:** Move `write_opencode_config` to `src/common/harness_config.py`; move `load_downloads()` and `_status_poller` startup into a FastAPI `lifespan` context manager in `app.py`.

### [P1-5] Ollama Cold-Start Broken (`ollama create` Before `ollama serve` & Without `OLLAMA_HOST`)
- **Location:** `src/LLMServer/app.py:1173-1180, 1259-1261`
- **Root Cause:** `ollama create` runs synchronously before `ollama serve` is started and without `OLLAMA_HOST=127.0.0.1:{PORT}`. On a clean machine, `ollama create` fails and inference requests 404.
- **Fix:** Spawn `ollama serve` first with `OLLAMA_HOST=127.0.0.1:{PORT}`, poll `http://127.0.0.1:{PORT}/api/tags` until ready, then run `ollama create` with the same `OLLAMA_HOST`.

### [P1-6] Apple Silicon Available Unified RAM Underreported by 4x
- **Location:** `src/LLMServer/app.py:639-649`
- **Root Cause:** `vm_stat` page counts are multiplied by hardcoded `4096`, whereas Apple Silicon (arm64) uses 16,384-byte VM pages.
- **Fix:** Use `os.sysconf('SC_PAGE_SIZE')` (with regex fallback from `vm_stat` header `page size of (\d+) bytes`).

### [P1-7] Concurrency Races, `None` Env Crash in LiteLLM Proxy, FD Leaks & Global Lock Contention
- **Locations:** `src/LLMServer/app.py:1249-1281, 1449, 1577, 1633, 1997-2009`; `src/common/endpoint.py:104-137`; `src/common/paths.py:71, 186, 504`
- **Root Cause:**
  1. `curr_api_key` read outside `lock` can pass `api_key=None` into `endpoint.py:121-122` (`TypeError` in `Popen` env).
  2. `ensure_litellm_proxy` releases `_lock` before `_wait_ready`, which reads `_proxy['proc']` unlocked.
  3. Static `.json.tmp` / `.tmp.{pid}` filenames collide across threads/processes (`PermissionError` on Windows).
  4. `log_handle` leaks on `Popen` exception or immediate child exit; `stop()` does not clear `proc`/`runtime_state['active']`; single `lock` is held across 120s `ollama create` and every 1 MB download chunk.
- **Fix:** Guard `api_key = api_key or ''` in `endpoint.py`; pass local `Popen` handle to `_wait_ready(p, port)`; use `tempfile.NamedTemporaryFile(dir=..., delete=False)` for atomic writes; split `downloads_lock` from `proc_lock`; close `log_handle` in error/early-exit paths; add FastAPI `lifespan` shutdown cleanup for `proc`, `log_handle`, and `stop_litellm_proxy()`.

### [P1-8] `kill_process_tree()` POSIX Never Waits or Escalates to `SIGKILL`
- **Location:** `src/common/process.py:138-167`
- **Root Cause:** Sends `SIGTERM` and immediately returns `True`, ignoring `timeout`. Stuck servers cause `EADDRINUSE` on restart.
- **Fix:** Poll `is_pid_alive(pid)` up to `timeout` seconds, then escalate to `os.killpg(pgid, signal.SIGKILL)` (fallback `os.kill(pid, signal.SIGKILL)`).

### [P1-9] Windows `stop_all_services()` / `stop.bat` Gaps, Console Flashes & POSIX `pgrep -f` Over-Match
- **Location:** `src/common/process.py:119-122, 144-145, 193-194, 203, 206-223`; `stop.bat:19-21`
- **Root Cause:**
  1. `process.py` omits `**no_window_kwargs()` on Windows `tasklist`/`taskkill`/`powershell` calls (flashing consoles under `pythonw.exe`).
  2. Windows `taskkill` list omits `ollama.exe` (`process.py:193`, `stop.bat:19-21`).
  3. POSIX `pgrep -f` patterns (`llama-server`, `koboldcpp`) over-match unrelated processes (e.g., `tail -f logs/llama-server.log`), do not exclude `os.getppid()`, and never escalate to `SIGKILL`.
- **Fix:** Pass `**no_window_kwargs()` on Windows subprocesses; add `ollama.exe` cleanup; tighten POSIX patterns to executable/module command lines, exclude `os.getpid()` and `os.getppid()`, and use `kill_process_tree()`.

### [P1-10] Zip Slip / Tar Slip in `setup_binaries.py` Archive Extraction
- **Location:** `src/build/setup_binaries.py:1123, 1126, 1298, 1311, 1340, 1638, 1641`
- **Root Cause:** Remote ZIP/tar archives are extracted via `.extractall()` without validating member paths or passing `filter='data'`.
- **Fix:** Add `_safe_extract(archive_path, dest_dir)` validating every member's resolved path is relative to `dest_dir` and passing `filter='data'` on Python 3.12+ tarfile.

### [P1-11] Non-Interactive Bootstrap Hangs, Dropped Uninstall Exit Codes & Non-Atomic CLI GGUF Downloads
- **Location:** `setup.sh:85, 122`, `setup.bat:19-20, 80`, `llmcode.py:118-119, 422-436`, `src/LLMServer/app.py:1636`
- **Root Cause:**
  1. `setup.sh:85,122` and `setup.bat:80` block on stdin even with `--non-interactive`.
  2. `llmcode.py:118-119` ignores `uninstall_all()`'s `bool` return value and `setup.bat:20` hardcodes `exit /b 0`.
  3. `llmcode.py:422-436` writes GGUF downloads directly to `dest` without `.part` + `os.replace` or `timeout`; `app.py:1636` uses `part_path.rename(dest_path)` which raises `FileExistsError` on Windows re-downloads.
- **Fix:** Respect `NON_INTERACTIVE` in `setup.sh`/`setup.bat` (fail fast if Python missing); return `0 if uninstall_all(...) else 1` in `cmd_setup` and `exit /b !errorlevel!` in `setup.bat:20`; use `.part` + `os.replace()` + `timeout=30` in both `llmcode.py:432` and `app.py:1636`.

### [P1-12] Fragile Private LiteLLM Internal Import
- **Location:** `src/common/litellm_hooks.py:11`, `src/LLMServer/requirements.txt:4`
- **Root Cause:** Imports private `litellm.litellm_core_utils.reasoning_effort_utils.reasoning_effort_from_thinking_budget` while `requirements.txt` allows any `litellm[proxy]>=1.40.0`.
- **Fix:** Guard the internal import with `try/except ImportError` + pure-Python fallback threshold mapping, and add a tested upper-bound pin on `litellm[proxy]` (e.g. `<2.0`).

### [P1-13] `.gitignore` Hides Tests & Missing Cross-Platform CI
- **Location:** `.gitignore:36-38`, `src/LLMServer/requirements.txt`
- **Root Cause:** `.gitignore:38` ignores `src/LLMServer/tests/`, forcing `git add -f` for new test files. No `.github/workflows/` CI validates PRs/commits across Windows, Linux, and macOS. `httpx` is only present transitively via `litellm`.
- **Fix:** Remove `src/LLMServer/tests/` (and `tests/`) from `.gitignore`; add `src/LLMServer/requirements-dev.txt` pinning `httpx` and `pytest`; add `.github/workflows/ci.yml` running `py_compile`, `.sh` LF validation, and `unittest` across `ubuntu-latest`, `macos-latest`, and `windows-latest`.

---

## P2 — Operational, Docs & Platform Edge Cases

1. **[P2-1] Unquoted Linux Desktop Entry & Path Quoting (`bin/llmCode.desktop.in:7`, `src/common/harness.py:80,102`, `src/common/harness_config.py:482`):** Quote `Exec="@LLMCODE_DIR@/launch.sh"`; quote paths containing shell metacharacters beyond spaces; avoid wrapping `npx ...` strings in quotes in `write_codex_shim`.
2. **[P2-2] Dead `.env.example` & Docs Drift (`.env.example:6-15`, `README.md:6,58,87`, `SECURITY.md:34-35`, `src/build/setup_binaries.py:2131`):** Align `.env.example` with actual env vars (`LLM_MODEL_DIR`, `LLAMA_PORT`, `LLAMA_PORT_DASH`), document Apple Silicon MLX and Python 3.10+ in `README.md`, remove nonexistent `--lan` CLI flag from `README.md:87`, update `SECURITY.md` for LiteLLM proxy env vars, and update uninstall message at `setup_binaries.py:2131` to mention MLX models/venv.
3. **[P2-3] Non-Atomic Global RAG Files (`src/common/rag.py:19-20, 113, 250`):** Write `rag_index.json` and `rag_context.md` atomically via temp file + `os.replace()` under a lock.
4. **[P2-4] ARM64 Prebuilt Binary Arch Detection (`src/build/setup_binaries.py:1231, 1293`):** Detect `arm64`/`aarch64` on Linux (`koboldcpp`) and Windows (`ollama`) instead of hardcoding `x64`/`amd64`.
5. **[P2-5] Windows `is_pid_alive()` Substring Match & macOS `osascript` Visibility (`src/common/process.py:60-77, 119-123`):** Use `ctypes` `OpenProcess`/`GetExitCodeProcess` on Windows (avoids substring false positives and console flashes); capture `osascript` stderr on macOS to surface TCC Automation permission errors instead of silent failure.

---

## Implementation Phases & Verification Plan

1. **Wave 1 (P0 Blockers — Required for Release):** `[P0-1]` through `[P0-7]`.
2. **Wave 2 (P1 Hardening & Parity):** `[P1-1]` through `[P1-13]`.
3. **Wave 3 (P2 Polish & Docs):** `[P2-1]` through `[P2-5]`.

### Automated Verification Gate
- `python -m py_compile` clean on all tracked `.py` files.
- Zero `\r\n` in `setup.sh`, `launch.sh`, `stop.sh`.
- `unittest discover -s src/LLMServer/tests -p "test_*.py" -v` passing 100% on Windows, Linux, and macOS CI runners, including regression tests for every P0 and P1 item above.
- Clean-machine smoke test of `setup.sh --non-interactive` (Linux/macOS) and `setup.bat --non-interactive` (Windows).

### Developer Implementation Notes (From Phase 5 Sign-off)
1. **P0-4 (`TestClient` Host & bind-host propagation):** Pass `LLMCODE_DASH_HOST` from `llmcode.py:644-649` into `uvicorn` env so `app.py` knows loopback vs non-loopback bind; allow `Host: testserver` when `client.host == 'testclient'` (or pass `base_url='http://127.0.0.1'` in `TestClient`); keep `api_key` in `GET /api/status` for authenticated/loopback dashboard UI (`static/index.html:897-904`).
2. **P0-6 (Existing Claude settings tests):** Update `test_harness_integration.py:85-90`, `325-330`, `360` assertions from `~/.claude/settings.json` to `~/.claude/llmcode.settings.json`, plus add opt-in global override and uninstall cleanup coverage.
3. **P1-4 (OpenCode config test patches):** Update `test_harness_integration.py:265-270` when moving `write_opencode_config` from `app.py` to `src/common/harness_config.py`.
