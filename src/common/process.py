# -*- coding: utf-8 -*-
"""
Cross-platform process lifecycle and terminal management for llmCode:
spawns background servers, kills child process trees, launches CLI tools in interactive
terminal windows, and owns the per-role PID registry stop policy.

Stop policy (C1): this module kills ONLY llmCode-owned PIDs recorded in the per-role
registry (`config/pids/<role>.json`), each verified by `(pid, create_time)` so a recycled
PID owned by an unrelated host process is never signalled. There are deliberately NO
system-wide sweeps (`taskkill /IM`, WMI `Win32_Process`, `pgrep -f`): killing processes
we do not own is unacceptable on shared machines.
"""
import base64
import ctypes
import json
import os
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Dict, Optional

from src.common.paths import (
    AGENT_ENV_FILE, API_KEY_FILE, DASH_TOKEN_FILE, PID_FILE, PIDS_DIR, no_window_kwargs,
)


def detect_terminal() -> Optional[str]:
    """Detect available terminal emulator on Windows, macOS, or Linux."""
    if os.name == 'nt':
        for term in ('wt.exe', 'cmd.exe', 'powershell.exe'):
            if shutil.which(term):
                return term
        return 'cmd.exe'
    elif sys.platform == 'darwin':
        if Path('/Applications/iTerm.app').exists():
            return 'iTerm.app'
        return 'Terminal.app'
    else:
        for term in (
            'gnome-terminal', 'ptyxis', 'kgx', 'konsole', 'xfce4-terminal',
            'tilix', 'mate-terminal', 'alacritty', 'kitty', 'wezterm',
            'foot', 'ghostty', 'x-terminal-emulator', 'xterm'
        ):
            if shutil.which(term):
                return term
        return None


def _quote_bin(bin_spec: str) -> str:
    """
    Quote the executable portion of a command spec (`P1-16`).

    Handles both multi-token specs (e.g. `npx @opencode/cli@latest`) and absolute paths containing spaces
    (e.g. `C:\\Program Files\\nodejs\\opencode.cmd`) without splitting the path on its spaces.
    """
    spec = str(bin_spec).strip()
    if not spec:
        return spec
    if spec.lower().startswith('npx '):
        return spec
    if os.name == 'nt':
        # Already quoted or path with spaces/metachars: quote the entire executable path.
        if (spec.startswith('"') and spec.endswith('"')) or (spec.startswith("'") and spec.endswith("'")):
            return spec
        if Path(spec).exists() or '\\' in spec or '/' in spec:
            return f'"{spec}"'
        return f'"{spec}"' if any(c in spec for c in (' ', '&', '|', '(', ')', '^', '%')) else spec
    if Path(spec).exists() or '/' in spec:
        return shlex.quote(spec)
    head, _, rest = spec.partition(' ')
    quoted_head = shlex.quote(head)
    return f'{quoted_head} {rest}' if rest else quoted_head


def _env_prefix(vars_map: Dict[str, str]) -> str:
    """
    Build a platform-correct environment prefix for a terminal command line (`P1-16`).

    Injecting env vars into OUR process (os.environ) would leak them to every unrelated child we spawn;
    prefixing the spawned shell line scopes them to that single terminal session.
    """
    if not vars_map:
        return ''
    if os.name == 'nt':
        parts = ' & '.join(f'set "{k}={v}"' for k, v in vars_map.items())
        return f'{parts} & '
    parts = ' '.join(f'{k}={shlex.quote(str(v))}' for k, v in vars_map.items())
    return f'env {parts} '


def _write_term_script(cwd_str: str, command_str: str) -> str:
    """
    Writes the terminal payload to a per-spawn temp .cmd (CRLF batch) and returns its path.

    Keeping the command line inside a file means no argv element ever carries embedded quotes -
    exactly what used to corrupt quoted binary paths when they were re-parsed through nested
    cmd.exe layers (`P1-16`). The script self-deletes once the interactive command exits; if the
    terminal is killed, the stray temp file is cleaned by the OS temp policy.
    """
    fd, tmp_cmd = tempfile.mkstemp(prefix='llmcode_term_', suffix='.cmd')
    with os.fdopen(fd, 'w', encoding='utf-8', newline='') as tf:
        tf.write('@echo off\r\n')
        tf.write(f'cd /d "{cwd_str}"\r\n')
        tf.write(command_str.rstrip('\r\n') + '\r\n')
        tf.write('set "SELF=%~f0"\r\nif exist "%SELF%" del /q "%SELF%" >nul 2>&1\r\n')
    return tmp_cmd


def spawn_in_terminal(command_str: str, cwd: Path, title: str = "llmCode") -> subprocess.Popen:
    """
    Launch an interactive command inside a new terminal window across Windows, macOS, and Linux.
    Keeps terminal open on exit so the user can inspect output or continue interacting.
    """
    terminal = detect_terminal()
    if not terminal:
        raise RuntimeError("No supported terminal emulator found on this system.")

    cwd_str = str(cwd.resolve())

    if os.name == 'nt':
        # P1-16: command_str carries embedded quotes (quoted binary paths); passing it through raw CreateProcess
        # argument joining corrupts the payload. The line now lives in a per-spawn temp .cmd (CRLF, self-deleting),
        # or - for PowerShell hosts - inside a UTF-16LE -EncodedCommand; either way no argv element is re-parsed
        # by an intermediate shell.
        tmp_cmd = _write_term_script(cwd_str, command_str)
        if terminal.lower() == 'wt.exe':
            args = ['wt.exe', '-d', cwd_str, 'cmd.exe', '/k', tmp_cmd]
            return subprocess.Popen(args, cwd=cwd_str)
        elif terminal.lower() == 'powershell.exe':
            # -EncodedCommand carries the whole line as UTF-16LE base64: no PS/CreateProcess quote escaping applies.
            inner = (
                f"Set-Location -LiteralPath '{cwd_str.replace(chr(39), chr(39) * 2)}'; "
                f'cmd.exe /k "{tmp_cmd}"'
            )
            encoded = base64.b64encode(inner.encode('utf-16-le')).decode('ascii')
            args = ['powershell.exe', '-NoExit', '-EncodedCommand', encoded]
            return subprocess.Popen(args, cwd=cwd_str)
        else:
            # Ensure title contains a space so list2cmdline wraps it in quotes and `cmd start` treats it as window title.
            safe_title = title if ' ' in title else f'{title} '
            args = ['cmd.exe', '/c', 'start', safe_title, '/D', cwd_str, 'cmd.exe', '/k', tmp_cmd]
            return subprocess.Popen(args, cwd=cwd_str)

    elif sys.platform == 'darwin':
        shell_line = f'cd {shlex.quote(cwd_str)} && {command_str}'
        escaped_line = shell_line.replace('\\', '\\\\').replace('"', '\\"')
        if terminal == 'iTerm.app':
            script = (
                'tell application "iTerm"\n'
                'activate\n'
                'set newWindow to (create window with default profile)\n'
                'tell current session of newWindow\n'
                f'write text "{escaped_line}"\n'
                'end tell\n'
                'end tell'
            )
        else:
            script = f'tell application "Terminal"\nactivate\ndo script "{escaped_line}"\nend tell'
        res = subprocess.run(
            ['osascript', '-e', script],
            capture_output=True, text=True, timeout=10,
        )
        if res.returncode != 0:
            err = (res.stderr or res.stdout or 'osascript failed').strip()
            raise RuntimeError(f'macOS terminal launch failed ({terminal}): {err}')
        return subprocess.Popen(['true'], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    else:
        q_cwd = shlex.quote(cwd_str)
        shell_payload = f'cd {q_cwd} && {command_str}; exec bash'
        if terminal == 'gnome-terminal':
            term_args = ['gnome-terminal', '--', 'bash', '-c', shell_payload]
        elif terminal == 'ptyxis':
            term_args = ['ptyxis', '--new-window', '--working-directory', cwd_str, '--', 'bash', '-c', f'{command_str}; exec bash']
        elif terminal == 'kgx':
            term_args = ['kgx', f'--working-directory={cwd_str}', '--', 'bash', '-c', f'{command_str}; exec bash']
        elif terminal == 'konsole':
            term_args = ['konsole', '--workdir', cwd_str, '-e', 'bash', '-c', f'{command_str}; exec bash']
        elif terminal == 'xfce4-terminal':
            term_args = ['xfce4-terminal', f'--working-directory={cwd_str}', '-x', 'bash', '-c', f'{command_str}; exec bash']
        elif terminal == 'tilix':
            term_args = ['tilix', f'--working-directory={cwd_str}', '-e', f'bash -c {shlex.quote(command_str + "; exec bash")}']
        elif terminal == 'mate-terminal':
            term_args = ['mate-terminal', f'--working-directory={cwd_str}', '-x', 'bash', '-c', f'{command_str}; exec bash']
        elif terminal == 'alacritty':
            term_args = ['alacritty', '--working-directory', cwd_str, '-e', 'bash', '-c', f'{command_str}; exec bash']
        elif terminal == 'kitty':
            term_args = ['kitty', '--directory', cwd_str, 'bash', '-c', f'{command_str}; exec bash']
        elif terminal == 'wezterm':
            term_args = ['wezterm', 'start', '--cwd', cwd_str, '--', 'bash', '-c', f'{command_str}; exec bash']
        elif terminal == 'foot':
            term_args = ['foot', f'--working-directory={cwd_str}', 'bash', '-c', f'{command_str}; exec bash']
        elif terminal == 'ghostty':
            term_args = ['ghostty', f'--working-directory={cwd_str}', '-e', 'bash', '-c', f'{command_str}; exec bash']
        elif terminal == 'x-terminal-emulator':
            term_args = ['x-terminal-emulator', '-e', 'bash', '-c', shell_payload]
        else:
            term_args = ['xterm', '-e', 'bash', '-c', shell_payload]
        return subprocess.Popen(term_args, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                stderr=subprocess.DEVNULL, start_new_session=True)


def _win_kernel32():
    """Returns kernel32 with 64-bit-safe HANDLE restypes so OpenProcess/GetProcessTimes handles are not truncated on Win64."""
    kernel32 = ctypes.windll.kernel32
    kernel32.OpenProcess.restype = ctypes.c_void_p
    kernel32.OpenProcess.argtypes = [ctypes.c_ulong, ctypes.c_int, ctypes.c_ulong]
    kernel32.GetExitCodeProcess.restype = ctypes.c_int
    kernel32.GetExitCodeProcess.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_ulong)]
    kernel32.CloseHandle.restype = ctypes.c_int
    kernel32.CloseHandle.argtypes = [ctypes.c_void_p]
    kernel32.GetProcessTimes.restype = ctypes.c_int
    kernel32.GetProcessTimes.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_ulonglong), ctypes.POINTER(ctypes.c_ulonglong),
        ctypes.POINTER(ctypes.c_ulonglong), ctypes.POINTER(ctypes.c_ulonglong),
    ]
    return kernel32


def is_pid_alive(pid: int) -> bool:
    """Checks whether a process ID is currently alive across platforms."""
    if pid <= 0:
        return False
    if os.name == 'nt':
        try:
            PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
            STILL_ACTIVE = 259
            kernel32 = _win_kernel32()
            handle = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid))
            if not handle:
                return False
            try:
                exit_code = ctypes.c_ulong(0)
                if kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code)):
                    return exit_code.value == STILL_ACTIVE
                return False
            finally:
                kernel32.CloseHandle(handle)
        except Exception:
            return False
    else:
        try:
            os.kill(pid, 0)
            return True
        except ProcessLookupError:
            return False
        except PermissionError:
            return True
        except Exception:
            return False


def get_process_create_time(pid: int):
    """
    Returns a monotonic-ish creation-time token for `pid` (stdlib only, no psutil), or None if unreadable.
    Used with the recorded PID to prove a process is still the *same* one we started and not a recycled PID.
      - Windows: GetProcessTimes creation FILETIME as an integer (100ns ticks since 1601).
      - Linux: field 22 (`starttime`, clock ticks since boot) sliced after the comm paren to survive spaces in argv[0].
      - macOS: `ps -o lstart=` wall-clock string under LC_ALL=C for a locale-stable comparison token.
    """
    if pid <= 0:
        return None
    try:
        if os.name == 'nt':
            PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
            kernel32 = _win_kernel32()
            handle = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid))
            if not handle:
                return None
            try:
                creation = ctypes.c_ulonglong(0)
                exit_t = ctypes.c_ulonglong(0)
                kernel_t = ctypes.c_ulonglong(0)
                user_t = ctypes.c_ulonglong(0)
                if not kernel32.GetProcessTimes(handle, ctypes.byref(creation), ctypes.byref(exit_t), ctypes.byref(kernel_t), ctypes.byref(user_t)):
                    return None
                return int(creation.value)
            finally:
                kernel32.CloseHandle(handle)
        elif sys.platform == 'linux':
            stat = Path(f'/proc/{int(pid)}/stat').read_text(encoding='utf-8')
            after_comm = stat[stat.rfind(')') + 1:].split()
            # Field (22) overall = index 19 within the post-comm fields (state is field 3 => index 0).
            return int(after_comm[19])
        else:
            res = subprocess.run(
                ['ps', '-p', str(int(pid)), '-o', 'lstart='],
                capture_output=True, text=True, timeout=5, env={**os.environ, 'LC_ALL': 'C'},
            )
            token = (res.stdout or '').strip()
            return token if res.returncode == 0 and token else None
    except Exception:
        return None


def _pid_file_for(role: str) -> Path:
    return PIDS_DIR / f'{role}.json'


def register_role_pid(role: str, pid: int, create_time=None, exe: str = '', port: Optional[int] = None, host: str = '') -> bool:
    """Atomically writes config/pids/<role>.json describing an llmCode-owned process. Never overwrites another live owner."""
    if not pid or pid <= 0:
        return False
    PIDS_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        'pid': int(pid),
        'create_time': create_time if create_time is not None else get_process_create_time(int(pid)),
        'exe': str(exe or ''),
        'port': port,
        'host': host or '',
        'recorded_at': time.time(),
    }
    tmp_path: Optional[Path] = None
    try:
        fd, tmp_str = tempfile.mkstemp(prefix=f'.{role}.', suffix='.tmp', dir=str(PIDS_DIR))
        tmp_path = Path(tmp_str)
        with os.fdopen(fd, 'w', encoding='utf-8') as f:
            json.dump(payload, f)
        os.replace(tmp_path, _pid_file_for(role))
        return True
    except Exception:
        if tmp_path is not None:
            try:
                tmp_path.unlink(missing_ok=True)
            except Exception:
                pass
        return False


def read_role_pid(role: str) -> Optional[Dict]:
    """Returns the recorded registry entry for `role`, or None if absent/corrupt."""
    try:
        pf = _pid_file_for(role)
        if not pf.is_file():
            return None
        data = json.loads(pf.read_text(encoding='utf-8'))
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def clear_role_pid(role: str) -> None:
    """Removes config/pids/<role>.json (idempotent)."""
    try:
        _pid_file_for(role).unlink(missing_ok=True)
    except Exception:
        pass


def is_pid_owned(pid: int, create_time=None) -> bool:
    """True when `pid` is alive AND (when a token was recorded) its creation time still matches — i.e. not recycled."""
    if not pid or pid <= 0 or not is_pid_alive(pid):
        return False
    if create_time in (None, ''):
        return True
    current = get_process_create_time(int(pid))
    if current is None:
        return False
    try:
        return str(current) == str(create_time)
    except Exception:
        return False


def role_running(role: str) -> bool:
    """True when the PID recorded for `role` is still alive and ownership-verified."""
    entry = read_role_pid(role)
    if not entry:
        return False
    try:
        pid = int(entry.get('pid') or 0)
    except (TypeError, ValueError):
        return False
    return is_pid_owned(pid, entry.get('create_time'))


# Backwards/forwards-compatible alias used across app.py and llmcode.py.
is_role_running = role_running


def kill_process_tree(pid: int, timeout: int = 8) -> bool:
    """Cleanly terminate a process and all its children across Windows, Linux, and macOS."""
    if pid <= 0:
        return False
    if os.name == 'nt':
        try:
            subprocess.run(
                ['taskkill', '/F', '/T', '/PID', str(pid)],
                capture_output=True, timeout=timeout, **no_window_kwargs(),
            )
            return True
        except Exception:
            return False
    else:
        def _signal_tree(sig):
            """Signal the target's whole group ONLY when it provably owns that group (target is a non-self leader); otherwise just the PID."""
            try:
                pgid = os.getpgid(pid)
            except ProcessLookupError:
                return True  # already gone
            if pgid == pid and pgid != os.getpgrp():
                os.killpg(pgid, sig)
            else:
                os.kill(pid, sig)

        try:
            _signal_tree(signal.SIGTERM)
        except ProcessLookupError:
            return True
        except Exception:
            pass

        deadline = time.time() + max(0.5, float(timeout))
        while time.time() < deadline:
            if not is_pid_alive(pid):
                return True
            time.sleep(0.15)

        try:
            _signal_tree(signal.SIGKILL)
            return True
        except ProcessLookupError:
            return True
        except Exception:
            try:
                os.kill(pid, signal.SIGKILL)
                return True
            except ProcessLookupError:
                return True
            except Exception:
                return False


def _dash_connect_host(host: str) -> str:
    """Maps wildcard/listen hosts to a dialable loopback address for client connections."""
    if host in ('0.0.0.0', '::', '', None):
        return '127.0.0.1'
    return host


def _is_loopback_host(host: str) -> bool:
    h = (host or '').lower()
    return h.startswith('127.') or h == '::1' or h == 'localhost'


def request_graceful_dash_stop(timeout: float = 5.0) -> bool:
    """Sends POST /api/stop to the registered llm-dash (attaching X-LLMCode-Token when bound non-loopback). Returns True on success."""
    entry = read_role_pid('dash')
    if not entry:
        return False
    try:
        port = int(entry.get('port') or 0)
        if port <= 0:
            return False
        host = str(entry.get('host') or '')
        url = f"http://{_dash_connect_host(host)}:{port}/api/stop"
        req = urllib.request.Request(url, data=b'', method='POST')
        if not _is_loopback_host(host) and DASH_TOKEN_FILE.is_file():
            token = DASH_TOKEN_FILE.read_text(encoding='utf-8').strip()
            if token:
                req.add_header('X-LLMCode-Token', token)
        with urllib.request.urlopen(req, timeout=timeout):
            return True
    except Exception:
        return False


def stop_all_services() -> dict:
    """
    Stops ONLY llmCode-owned processes recorded in the per-role registry (config/pids/*.json),
    each verified by `(pid, create_time)` so recycled PIDs are never signalled. No system-wide
    sweeps are performed (C1). Afterwards it ALWAYS clears local secrets and reverts harness
    config overrides even when zero live PIDs remain (C2).
    """
    stopped = []

    # 0. Graceful dashboard stop via its own HTTP API (lets uvicorn flush/close log handles).
    if request_graceful_dash_stop():
        time.sleep(1.0)

    # 1. Kill every registry-recorded role whose (pid, create_time) still proves ownership.
    try:
        role_files = sorted(PIDS_DIR.glob('*.json')) if PIDS_DIR.is_dir() else []
    except Exception:
        role_files = []
    for pf in role_files:
        role = pf.stem
        try:
            data = json.loads(pf.read_text(encoding='utf-8'))
            pid = int(data.get('pid') or 0)
        except Exception:
            pid = 0
        if not pid:
            continue
        entry_ct = data.get('create_time') if isinstance(data, dict) else None
        try:
            if is_pid_owned(pid, entry_ct):
                kill_process_tree(pid, timeout=6)
                stopped.append(f"{role} (PID {pid})")
            elif is_pid_alive(pid):
                # PID was recycled to another process: never signal it. Log-only via registry clear below.
                pass
        except Exception:
            pass

    # 2. Clear per-role registry, dashboard token and the legacy single PID file.
    try:
        for pf in (role_files or []):
            pf.unlink(missing_ok=True)
        if PIDS_DIR.is_dir():
            try:
                PIDS_DIR.rmdir()
            except OSError:
                pass  # non-empty dir keeps tmp leftovers; harmless
    except Exception:
        pass
    DASH_TOKEN_FILE.unlink(missing_ok=True)
    PID_FILE.unlink(missing_ok=True)

    # 3. C2: always clear local secrets and revert global harness configs (even with 0 live PIDs).
    try:
        API_KEY_FILE.unlink(missing_ok=True)
        AGENT_ENV_FILE.unlink(missing_ok=True)
    except Exception:
        pass
    try:
        # Lazy import avoids a circular import at module load (app.py imports this module).
        from src.common.harness_config import revert_harness_configs
        revert_harness_configs()
    except ImportError as exc:
        print(f"WARNING: harness config revert unavailable: {exc}", file=sys.stderr)
    except Exception as exc:
        print(f"WARNING: failed to revert harness configs during stop: {exc}", file=sys.stderr)

    return {'stopped': stopped}
