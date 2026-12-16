"""
Centralized CLI capability probing and custom-flag sanitization shared by app.py and llmcode.py.

Why here: both the dashboard (launch_backend_process) and `llmcode serve` build llama-server command
lines from user-supplied `custom_flags` plus fork-specific flags (--ple / --lazy-mode / -ot). Probing and
sanitizing them in one module guarantees fail-closed behavior and an identical security blocklist on both
paths; the previous per-file copies drifted apart.
"""
import os
import re
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Set, Tuple

from src.common.paths import build_binary_env, no_window_kwargs

# {bin_path: (mtime, flags)} - only successful (non-empty) probes are cached.
_BINARY_FLAGS_CACHE: Dict[str, Tuple[float, Set[str]]] = {}


def get_binary_supported_flags(bin_path: Path) -> Set[str]:
    """Probes `<binary> --help` once per mtime and returns supported CLI flags; failed/empty probes are never cached."""
    if not bin_path or not Path(bin_path).is_file():
        return set()
    bin_path = Path(bin_path)
    key = str(bin_path.resolve())
    try:
        mtime = bin_path.stat().st_mtime
    except Exception:
        mtime = 0.0
    cached = _BINARY_FLAGS_CACHE.get(key)
    if cached and cached[0] == mtime:
        return cached[1]
    env = build_binary_env(bin_path)
    bin_parent = str(bin_path.resolve().parent)
    cmd = [str(sys.executable), key, '--help'] if bin_path.suffix.lower() == '.py' else [key, '--help']
    flags: Set[str] = set()
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=15, cwd=bin_parent, env=env, **no_window_kwargs())
        out = (res.stdout or '') + '\n' + (res.stderr or '')
        for token in re.findall(r'(?<!\w)(--[a-zA-Z0-9][a-zA-Z0-9_-]*|-[a-zA-Z0-9]+)', out):
            flags.add(token)
    except Exception:
        flags = set()
    if not flags:
        # Never cache empty/failed probe results so a transient failure cannot freeze the cache.
        _BINARY_FLAGS_CACHE.pop(key, None)
        return set()
    _BINARY_FLAGS_CACHE[key] = (mtime, flags)
    return flags


# Flags that must never be injectable via custom_flags: path redirects, server identity/auth, TLS and
# admin controls. Matches the union of the historical app.py and llmcode.py blocklists plus the audit's
# expanded set (--path/--media-path/--models-*/--config/--export*/--remotetunnel/--savedatafile/
# --adminpassword/--ssl*).
FORBIDDEN_CUSTOM_FLAGS = {
    '--host', '-h', '-H', '--port', '--api-key', '--api-key-file',
    '--password', '--log-file', '--slot-save-path',
    '--path', '--media-path', '--models-dir', '--models-preset',
    '--config', '--exportconfig', '--exporttemplate',
    '--remotetunnel', '--savedatafile', '--adminpassword',
    '--ssl', '--ssl-key-file', '--ssl-cert-file',
    '--enable-tools', '--secure',
}


def _unquote_win_token(tok: str) -> str:
    """Strip matching outer quotes retained by shlex.split(..., posix=False) on standalone and --key="val" tokens."""
    if len(tok) >= 2 and tok[0] == tok[-1] and tok[0] in ('"', "'"):
        return tok[1:-1]
    if '=' in tok:
        k, v = tok.split('=', 1)
        if len(v) >= 2 and v[0] == v[-1] and v[0] in ('"', "'"):
            return f'{k}={v[1:-1]}'
    return tok


def parse_and_sanitize_custom_flags(raw_flags: str) -> List[str]:
    """Splits custom_flags with shlex and strips security-sensitive flag overrides.

    Why posix=(os.name != 'nt'): Windows paths use backslashes that POSIX shlex would eat as escapes;
    matching outer quotes retained by posix=False are stripped so subprocess/list2cmdline won't double-escape them.
    """
    if not raw_flags or not raw_flags.strip():
        return []
    is_win = os.name == 'nt'
    try:
        tokens = shlex.split(raw_flags, posix=(not is_win))
    except ValueError:
        tokens = (raw_flags or '').split()
    if is_win:
        tokens = [_unquote_win_token(t) for t in tokens]
    out: List[str] = []
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        low = tok.lower()
        if low in FORBIDDEN_CUSTOM_FLAGS:
            if i + 1 < len(tokens) and not tokens[i + 1].startswith('-'):
                i += 2
            else:
                i += 1
            continue
        base, eq, _ = low.partition('=')
        if eq and base in FORBIDDEN_CUSTOM_FLAGS:
            i += 1
            continue
        out.append(tok)
        i += 1
    return out


def serialize_flags(tokens: List[str]) -> str:
    """Re-joins sanitized tokens for display/persistence using the platform-appropriate shell quoting."""
    if not tokens:
        return ''
    if os.name == 'nt':
        return subprocess.list2cmdline(list(tokens))
    return shlex.join(list(tokens))