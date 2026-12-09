"""
Merge-safe writers and reverters for global harness configs.

Why (contract C3): llmCode merges its keys DIRECTLY into the user's real global configs
(`~/.claude/settings.json`, `~/.codex/config.toml`, `~/.config/opencode/opencode.jsonc`), preserving
unrelated user keys, permissions, MCP servers and comments. Isolated side files
(`llmcode.settings.json`, `llmcode.config.toml`) and `llmcode-codex` shims are legacy artifacts:
they are migrated/removed on setup and uninstall but never created again.

First-touch state (`config/harness_state.json`) records, per harness, the user's ORIGINAL values for
the keys llmCode wrote plus the values actually written, so `revert_harness_configs()` can restore a
working standalone cloud CLI on stop/uninstall — restoring a key only when it still equals what we
wrote (never clobbering later user edits). Writes are atomic under a shared lock and backups are
capped at 3 newest per file.
"""
import json
import os
import re
import shlex
import shutil
import sys
import tempfile
import threading
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from src.common.harness import CODEX_KEY_ENV, CODEX_PROFILE, claude_env
from src.common.paths import (
    API_KEY_FILE, DEPLOY_STATE_FILE, HARNESS_STATE_FILE, MCP_SECRETS_FILE, get_selected_agents,
)

BLOCK_BEGIN = '# >>> llmcode managed block (do not edit; rewritten on every launch) >>>'
BLOCK_END = '# <<< llmcode managed block <<<'

# Shared MCP catalogue with 2-tier categorization (Tier 1: Zero-config local; Tier 2: Cloud / API-key)
DEFAULT_MCP_CATALOG: Dict[str, Dict[str, Any]] = {
    # Tier 1: Zero-config local utilities (uvx / npx)
    'fetch': {
        'command': 'uvx',
        'args': ['mcp-server-fetch'],
        'tier': 1,
        'description': 'Web fetch and HTML-to-Markdown conversion',
    },
    'context7': {
        'command': 'npx',
        'args': ['-y', '@upstash/context7-mcp'],
        'tier': 1,
        'description': 'Live library documentation and API reference search',
    },
    'sequential-thinking': {
        'command': 'npx',
        'args': ['-y', '@modelcontextprotocol/server-sequential-thinking'],
        'tier': 1,
        'description': 'Dynamic step-by-step reasoning and hypothesis branching',
    },
    'playwright': {
        'command': 'npx',
        'args': ['-y', '@playwright/mcp@latest'],
        'tier': 1,
        'description': 'Browser automation, DOM interaction, and screenshots',
    },
    'git': {
        'command': 'uvx',
        'args': ['mcp-server-git'],
        'tier': 1,
        'description': 'Git repository diffs, log inspection, and history',
    },
    'memory': {
        'command': 'npx',
        'args': ['-y', '@modelcontextprotocol/server-memory'],
        'tier': 1,
        'description': 'Persistent graph-based agent memory across sessions',
    },
    'filesystem': {
        'command': 'npx',
        'args': ['-y', '@modelcontextprotocol/server-filesystem', str(Path.home())],
        'tier': 1,
        'description': 'Explicit local filesystem directory exploration',
    },
    'sqlite': {
        'command': 'uvx',
        'args': ['mcp-server-sqlite'],
        'tier': 1,
        'description': 'Local SQLite database queries and schema inspection',
    },
    'docx': {
        'command': 'npx',
        'args': ['-y', 'docx-mcp-server'],
        'tier': 1,
        'description': 'Microsoft Word (.docx) document reading, editing, and formatting',
    },
    'xlsx': {
        'command': 'npx',
        'args': ['-y', 'xlsx-mcp-server'],
        'tier': 1,
        'description': 'Microsoft Excel (.xlsx) spreadsheet reading, editing, and formulas',
    },
    'pptx': {
        'command': 'uvx',
        'args': ['pptx-mcp', 'serve'],
        'tier': 1,
        'description': 'PowerPoint (.pptx) presentation generation, editing, and formatting',
    },
    'repowise': {
        'command': 'uvx',
        'args': ['repowise', 'mcp', '--transport', 'stdio'],
        'tier': 1,
        'description': 'Codebase intelligence — docs, dependency graph, git signals, and decisions',
    },
    'rea': {
        'command': 'npx',
        'args': ['-y', 'rea-agents', 'mcp'],
        'tier': 1,
        'description': 'Reverse engineering and binary/JS/WebMCP analysis tools',
    },
    # Tier 2: Cloud / API-key required utilities
    'github': {
        'command': 'npx',
        'args': ['-y', '@modelcontextprotocol/server-github'],
        'tier': 2,
        'env_var': 'GITHUB_PERSONAL_ACCESS_TOKEN',
        'description': 'GitHub API for repos, pull requests, issues, and search',
    },
    'brave-search': {
        'command': 'npx',
        'args': ['-y', '@modelcontextprotocol/server-brave-search'],
        'tier': 2,
        'env_var': 'BRAVE_API_KEY',
        'description': 'Brave web and news search engine',
    },
    'tavily': {
        'command': 'npx',
        'args': ['-y', 'tavily-mcp'],
        'tier': 2,
        'env_var': 'TAVILY_API_KEY',
        'description': 'Tavily AI-optimized research and search engine',
    },
    'firecrawl': {
        'command': 'npx',
        'args': ['-y', 'firecrawl-mcp'],
        'tier': 2,
        'env_var': 'FIRECRAWL_API_KEY',
        'description': 'Firecrawl deep web crawling and markdown extraction',
    },
}

# Backward-compatible command-args mapping
DEFAULT_MCP_SERVERS: Dict[str, List[str]] = {
    name: [spec['command']] + list(spec['args']) for name, spec in DEFAULT_MCP_CATALOG.items()
}

# Recommended default local servers for zero-config workflows (disabled by default; explicit opt-in)
RECOMMENDED_MCP_SERVERS: List[str] = []

GLOBAL_OPENCODE_CONFIG = Path.home() / '.config' / 'opencode' / 'opencode.jsonc'

_harness_io_lock = threading.Lock()


# ---------------------------------------------------------------------------
# TOML access (lazy so Python 3.10 without tomli can still run revert/cleanup)
# ---------------------------------------------------------------------------

def _toml_module():
    """Returns a TOML parser module (tomllib or tomli) or None when neither is installed."""
    try:
        import tomllib as t
        return t
    except ModuleNotFoundError:
        pass
    try:
        import tomli as t  # type: ignore[no-redef]
        return t
    except ModuleNotFoundError:
        return None


# ---------------------------------------------------------------------------
# Atomic IO helpers (lock + mkstemp/os.replace; backups capped at 3)
# ---------------------------------------------------------------------------

def _atomic_write_text(path: Path, text: str) -> None:
    """Atomically replaces `path` with `text` via a temp file in the same directory."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_str = tempfile.mkstemp(prefix=f'.{path.name}.', suffix='.tmp', dir=str(path.parent))
    tmp_path = Path(tmp_str)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as f:
            f.write(text)
        os.replace(tmp_path, path)
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except Exception:
                pass


def _prune_backups(path: Path, keep: int = 3) -> None:
    """Keeps only the `keep` newest `<path>.bak-*` files so repeated deploys cannot fill the disk."""
    try:
        baks = sorted(path.parent.glob(f'{path.name}.bak-*'), key=lambda p: p.stat().st_mtime, reverse=True)
        for stale in baks[keep:]:
            stale.unlink(missing_ok=True)
    except Exception:
        pass


def backup(path: Path) -> Optional[Path]:
    """Copies `path` to `path.bak-YYYYmmdd-HHMMSS` when it exists; returns the backup path (newest 3 kept)."""
    if not path.is_file():
        return None
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    dest = path.with_name(f'{path.name}.bak-{stamp}')
    n = 1
    while dest.exists():  # same-second collisions must never overwrite an earlier backup
        dest = path.with_name(f'{path.name}.bak-{stamp}-{n}')
        n += 1
    shutil.copy2(path, dest)
    _prune_backups(path)
    return dest


def _strip_block(text: str) -> str:
    """Removes legacy llmCode managed-block markers (pre-C3 installs wrote them into codex config.toml)."""
    if BLOCK_BEGIN not in text:
        return text
    pattern = re.compile(rf'\n?{re.escape(BLOCK_BEGIN)}.*?{re.escape(BLOCK_END)}\n?', re.S)
    stripped = pattern.sub('\n', text).strip()
    return (stripped + '\n') if stripped else ''


def _toml_str(value: str) -> str:
    return json.dumps(value)


def _read_json_object(path: Path) -> Dict[str, Any]:
    """Parses a JSON object file; raises ValueError on non-empty unparseable content (never silently resets to {})."""
    if not path.is_file():
        return {}
    original = path.read_text(encoding='utf-8')
    if not original.strip():
        return {}
    try:
        parsed = json.loads(original)
    except Exception as exc:
        raise ValueError(f'refusing to overwrite unparseable JSON at {path}: {exc}') from exc
    if not isinstance(parsed, dict):
        raise ValueError(f'refusing to overwrite non-object JSON at {path}')
    return parsed


def _write_json_merged(path: Path, data: Dict[str, Any], original_text: str = '') -> bool:
    """Atomically writes `data` as pretty JSON when it differs from the current file content; returns True if written."""
    new_text = json.dumps(data, indent=2) + '\n'
    if not original_text:
        try:
            original_text = path.read_text(encoding='utf-8') if path.is_file() else ''
        except Exception:
            original_text = ''
    if new_text == original_text:
        return False
    with _harness_io_lock:
        if original_text:
            backup(path)
        _atomic_write_text(path, new_text)
    return True


def _strip_jsonc_comments(text: str) -> str:
    """Removes // line and /* block */ comments outside JSON strings so opencode.jsonc can be parsed by stdlib json."""
    out: List[str] = []
    i, n = 0, len(text)
    in_str = False
    while i < n:
        c = text[i]
        if in_str:
            out.append(c)
            if c == '\\' and i + 1 < n:
                out.append(text[i + 1])
                i += 2
                continue
            if c == '"':
                in_str = False
            i += 1
            continue
        if c == '"':
            in_str = True
            out.append(c)
            i += 1
            continue
        if c == '/' and i + 1 < n and text[i + 1] == '/':
            while i < n and text[i] != '\n':
                i += 1
            continue
        if c == '/' and i + 1 < n and text[i + 1] == '*':
            j = text.find('*/', i + 2)
            i = n if j == -1 else j + 2
            continue
        out.append(c)
        i += 1
    return ''.join(out)


def _read_jsonc_object(path: Path) -> Dict[str, Any]:
    """Parses a JSONC object file (comments stripped); raises ValueError on non-empty unparseable content."""
    if not path.is_file():
        return {}
    original = path.read_text(encoding='utf-8')
    if not original.strip():
        return {}
    try:
        parsed = json.loads(_strip_jsonc_comments(original))
    except Exception as exc:
        raise ValueError(f'refusing to overwrite unparseable JSONC at {path}: {exc}') from exc
    if not isinstance(parsed, dict):
        raise ValueError(f'refusing to overwrite non-object JSONC at {path}')
    return parsed


# ---------------------------------------------------------------------------
# First-touch harness state (config/harness_state.json) + conditional revert
# ---------------------------------------------------------------------------

def _state_file(config_dir: Optional[Path]) -> Path:
    return (Path(config_dir) / 'harness_state.json') if config_dir is not None else HARNESS_STATE_FILE


def load_harness_state(config_dir: Optional[Path] = None) -> Dict[str, Any]:
    """Loads the first-touch revert state; corrupt/missing files yield an empty state."""
    try:
        sf = _state_file(config_dir)
        if not sf.is_file():
            return {}
        data = json.loads(sf.read_text(encoding='utf-8'))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def save_harness_state(state: Dict[str, Any], config_dir: Optional[Path] = None) -> None:
    """Atomically persists the first-touch revert state."""
    sf = _state_file(config_dir)
    with _harness_io_lock:
        _atomic_write_text(sf, json.dumps(state, indent=2) + '\n')


def record_harness_write(
    harness: str,
    written: Dict[str, Any],
    previous: Optional[Dict[str, Any]] = None,
    config_dir: Optional[Path] = None,
) -> None:
    """
    Records what llmCode wrote into a global harness config for later conditional revert.
    Original user values are snapshotted ONLY on the inactive->active first touch so repeated
    deploys never clobber the snapshot with already-merged llmCode values. `previous` maps each
    key in `written` to its pre-write value (None when the key did not exist).
    """
    state = load_harness_state(config_dir)
    entry = state.setdefault(harness, {'active': False, 'original_values': {}, 'written_values': {}})
    if not isinstance(entry, dict):
        entry = {'active': False, 'original_values': {}, 'written_values': {}}
        state[harness] = entry
    if not entry.get('active'):
        originals: Dict[str, Any] = {}
        for k in written:
            if previous is not None and k in previous:
                originals[k] = previous[k]
            else:
                originals[k] = None  # key absent before first llmCode write -> revert deletes it
        entry['original_values'] = originals
        entry['active'] = True
    if isinstance(entry.get('written_values'), dict):
        entry['written_values'].update(written)
    else:
        entry['written_values'] = dict(written)
    save_harness_state(state, config_dir)


def deactivate_harness_state(harness: str, config_dir: Optional[Path] = None) -> None:
    """Marks a harness inactive after its values were reverted (state kept for audit)."""
    state = load_harness_state(config_dir)
    entry = state.get(harness)
    if isinstance(entry, dict):
        entry['active'] = False
        save_harness_state(state, config_dir)


def _claude_managed_env_keys() -> List[str]:
    return list(claude_env('http://127.0.0.1:0', 'alias').keys())


def revert_harness_configs(home: Optional[Path] = None, config_dir: Optional[Path] = None) -> List[str]:
    """
    Restores the user's original global harness configs (C2): for each active harness in
    `harness_state.json`, a key is restored/deleted ONLY when its current value still equals what
    llmCode wrote — later user edits are never clobbered. Codex editing is stdlib line-based so
    Python 3.10 uninstall works without tomli (tomllib/tomli used only as an optional validator).
    Returns the list of changed file paths.
    """
    base = Path(home) if home is not None else Path.home()
    state = load_harness_state(config_dir)
    changed: List[str] = []

    for harness, entry in state.items():
        if not isinstance(entry, dict) or not entry.get('active'):
            continue
        originals: Dict[str, Any] = entry.get('original_values') or {}
        written: Dict[str, Any] = entry.get('written_values') or {}

        try:
            if harness == 'claude':
                cfg_path = base / '.claude' / 'settings.json'
                data = _read_json_object(cfg_path)
                touched = False
                for k in set(list(originals.keys()) + list(written.keys())):
                    if k.startswith('env.'):
                        env_key = k[4:]
                        env = data.get('env')
                        cur_env_val = env.get(env_key) if isinstance(env, dict) else None
                    else:
                        env_key = None
                        cur_env_val = data.get(k)
                    if k in written and cur_env_val != written[k]:
                        continue  # user changed it since; leave untouched
                    orig = originals.get(k)
                    if k.startswith('env.'):
                        if isinstance(data.get('env'), dict):
                            if orig is None:
                                data['env'].pop(env_key, None)
                            else:
                                data['env'][env_key] = orig
                            if not data['env']:
                                data.pop('env', None)
                    else:
                        if orig is None:
                            data.pop(k, None)
                        else:
                            data[k] = orig
                    touched = True
                if touched and _write_json_merged(cfg_path, data):
                    changed.append(str(cfg_path))

            elif harness == 'codex':
                cfg_path = base / '.codex' / 'config.toml'
                result = _revert_codex_root_keys(cfg_path, originals, written)
                if result:
                    changed.append(str(cfg_path))

            elif harness == 'opencode':
                cfg_path = GLOBAL_OPENCODE_CONFIG if home is None else base / '.config' / 'opencode' / 'opencode.jsonc'
                data = _read_jsonc_object(cfg_path)
                touched = False
                providers = data.get('providers')
                for k in set(list(originals.keys()) + list(written.keys())):
                    if k == 'model':
                        cur = data.get('model')
                        if k in written and cur != written[k]:
                            continue
                        orig = originals.get(k)
                        if orig is None:
                            data.pop('model', None)
                        else:
                            data['model'] = orig
                        touched = True
                    elif k.startswith('providers.'):
                        pname = k[len('providers.'):]
                        if isinstance(providers, dict):
                            cur = providers.get(pname)
                            if k in written and cur != written[k]:
                                continue
                            if originals.get(k) is None:
                                providers.pop(pname, None)
                            else:
                                providers[pname] = originals[k]
                            touched = True
                if isinstance(data.get('providers'), dict) and not data['providers']:
                    data.pop('providers', None)
                # Remove llmCode MCP entries written by deploy-time sync ONLY when they still equal
                # what we wrote (conditional-revert rule protects any user edits). User servers untouched.
                mcp_root = data.get('mcp') if isinstance(data.get('mcp'), dict) else None
                mcp_servers = mcp_root.get('servers') if isinstance(mcp_root, dict) else None
                if isinstance(mcp_servers, dict):
                    owned = [n for n in list(mcp_servers.keys()) if f'mcp.servers.{n}' in written]
                    for name in owned:
                        if mcp_servers[name] == written[f'mcp.servers.{name}']:
                            mcp_servers.pop(name, None)
                            touched = True
                if touched and _write_json_merged(cfg_path, data):
                    changed.append(str(cfg_path))
        except ValueError:
            print(f'WARNING: harness config revert skipped {harness}: unparseable target file', file=sys.stderr)
            continue
        except Exception as exc:
            print(f'WARNING: harness config revert failed for {harness}: {exc}', file=sys.stderr)
            continue

        deactivate_harness_state(harness, config_dir)

    return changed


def _render_toml_value(val: Any) -> str:
    """Renders a Python value back to a TOML scalar literal preserving its type (str/int/float/bool)."""
    if isinstance(val, bool):
        return 'true' if val else 'false'
    if isinstance(val, (int, float)):
        return repr(val) if isinstance(val, float) else str(val)
    return _toml_str(str(val))


def _revert_codex_root_keys(cfg_path: Path, originals: Dict[str, Any], written: Dict[str, Any]) -> bool:
    """
    Conditional line-based revert of llmCode root keys and the [model_providers.llmcode] table in
    Codex config.toml WITHOUT requiring tomllib (Python 3.10-safe). A key/table is restored or
    deleted only when its current content equals what llmCode wrote; user-modified values are kept.
    Returns True when the file changed.
    """
    if not cfg_path.is_file():
        return False
    text = cfg_path.read_text(encoding='utf-8')
    lines = text.splitlines()

    def root_kv(line: str):
        m = re.match(r'^([A-Za-z0-9_\-]+)\s*=\s*(.*)$', line)
        if not m or line.strip().startswith('#'):
            return None, None
        return m.group(1), m.group(2).strip()

    current_table = ''
    out_lines: List[str] = []
    i = 0
    changed = False
    provider_key = f'model_providers.{CODEX_PROFILE}'
    while i < len(lines):
        line = lines[i]
        stripped = line.strip()
        tmatch = re.match(r'^\[([^\[\]]+)\]$', stripped)
        amatch = re.match(r'^\[\[([^\[\]]+)\]\]$', stripped)
        if tmatch or amatch:
            current_table = (tmatch or amatch).group(1)

        if current_table == provider_key:
            # Collect the whole provider table (header + body until the next top-level header/EOF).
            j = i + 1
            while j < len(lines):
                nxt = lines[j].strip()
                if re.match(r'^\[', nxt):
                    break
                j += 1
            collected = lines[i:j]
            provider_body = '\n'.join(collected).strip()
            written_table = written.get(f'providers.{CODEX_PROFILE}')
            orig_table = originals.get(f'providers.{CODEX_PROFILE}')
            if written_table is not None and _normalize_toml_table(written_table) == _normalize_toml_table(provider_body):
                changed = True  # still exactly what we wrote -> remove (or restore the user's earlier table)
                if orig_table:
                    out_lines.append(str(orig_table).rstrip('\n'))
            else:
                out_lines.extend(collected)  # user-modified or unknown table: preserve verbatim
            i = j
            continue

        if not current_table:
            key, val = root_kv(stripped)
            if key and key in written:
                cur_norm = _normalize_toml_scalar(val)
                wrote_norm = _normalize_toml_scalar(_render_toml_value(written[key]))
                if cur_norm == wrote_norm or cur_norm == written[key]:
                    orig = originals.get(key)
                    if orig is None:
                        changed = True  # delete the llmCode-written line
                    else:
                        out_lines.append(f'{key} = {_render_toml_value(orig)}')
                        changed = True
                    i += 1
                    continue
        out_lines.append(line)
        i += 1

    new_text = '\n'.join(out_lines).strip()
    new_text = (new_text + '\n') if new_text else ''
    toml_mod = _toml_module()
    if toml_mod is not None and new_text.strip():
        try:
            toml_mod.loads(new_text)
        except Exception as exc:
            print(f'WARNING: codex revert produced invalid TOML for {cfg_path}: {exc}', file=sys.stderr)
            return False
    if changed and new_text != text:
        with _harness_io_lock:
            backup(cfg_path)
            _atomic_write_text(cfg_path, new_text)
        return True
    return False


def _normalize_toml_table(body: str) -> str:
    """Normalizes a TOML table body (strip comments/blank lines and whitespace per line) for equality comparison."""
    rows = []
    for ln in body.splitlines():
        s = ln.strip()
        if not s or s.startswith('#'):
            continue
        rows.append(re.sub(r'\s+', ' ', s))
    return '\n'.join(rows)


def _normalize_toml_scalar(val: str) -> Any:
    """Parses a TOML scalar literal into a comparable Python value; falls back to the raw string."""
    v = val.strip()
    if (v.startswith('"') and v.endswith('"')) or (v.startswith("'") and v.endswith("'")):
        try:
            return json.loads(v) if v.startswith('"') else v[1:-1]
        except Exception:
            return v[1:-1]
    if v in ('true', 'false'):
        return v == 'true'
    try:
        return int(v)
    except Exception:
        pass
    try:
        return float(v)
    except Exception:
        return v


# ---------------------------------------------------------------------------
# MCP secrets (config/mcp_secrets.json) — Tier-2 keys never live in config.json
# ---------------------------------------------------------------------------

def _load_mcp_secrets() -> Dict[str, Dict[str, str]]:
    """Loads stripped MCP env secrets; missing/corrupt file yields {}."""
    try:
        if not MCP_SECRETS_FILE.is_file():
            return {}
        data = json.loads(MCP_SECRETS_FILE.read_text(encoding='utf-8'))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def get_configured_mcp_servers() -> Dict[str, Dict[str, Any]]:
    """Returns actively enabled MCP servers from config/config.json with env secrets re-hydrated from mcp_secrets.json."""
    try:
        from src.common.paths import load_config
        cfg = load_config()
        mcp_data = cfg.get('mcp', {})
        enabled = mcp_data.get('enabled_servers', [])
        servers = mcp_data.get('servers', {})
        if enabled:
            res = {k: v for k, v in servers.items() if k in enabled}
        else:
            res: Dict[str, Dict[str, Any]] = {}
            for k in RECOMMENDED_MCP_SERVERS:
                if k in DEFAULT_MCP_CATALOG:
                    spec = DEFAULT_MCP_CATALOG[k]
                    res[k] = {
                        'command': spec['command'],
                        'args': list(spec['args']),
                    }
        secrets = _load_mcp_secrets()
        for name, secret_env in secrets.items():
            if name in res and isinstance(secret_env, dict):
                env = dict(res[name].get('env') or {})
                env.update({k: v for k, v in secret_env.items() if isinstance(v, str)})
                res[name] = {**res[name], 'env': env}
        return res
    except Exception:
        return {}


def cleanup_legacy_codex_config(home: Path) -> Optional[Path]:
    """Strips legacy llmcode block from `<home>/.codex/config.toml` to prevent Codex profile conflict."""
    cfg = home / '.codex' / 'config.toml'
    if not cfg.is_file():
        return None
    original = cfg.read_text(encoding='utf-8')
    cleaned = _strip_block(original)
    if cleaned != original:
        bak = backup(cfg)
        with _harness_io_lock:
            _atomic_write_text(cfg, cleaned + ('\n' if cleaned else ''))
        return bak
    return None


def claude_api_key_helper(key_file: Path = API_KEY_FILE) -> str:
    """Returns a shell command that reads the rotating local API key file on demand for Claude Code."""
    resolved = str(key_file.resolve())
    if os.name == 'nt':
        escaped = resolved.replace("'", "''")
        return f"powershell -NoProfile -Command Get-Content '{escaped}' -Raw"
    return f"cat {shlex.quote(resolved)}"


def write_claude_settings(
    home: Path,
    base_url: str,
    alias: str,
    context: int = 0,
    key_file: Optional[Path] = None,
    update_global: bool = True,
) -> Path:
    """
    Merges llmCode's Claude Code keys DIRECTLY into `<home>/.claude/settings.json` (contract C3):
    model, apiKeyHelper and the local-endpoint env map only. User keys (theme, permissions, other
    env vars) are preserved; `bypassPermissions`/defaultMode is never injected. Refuses to touch a
    non-empty unparseable file instead of resetting it. Returns the global settings path.
    """
    claude_dir = home / '.claude'
    claude_dir.mkdir(parents=True, exist_ok=True)
    settings_file = claude_dir / 'settings.json'

    helper_cmd = claude_api_key_helper(key_file or API_KEY_FILE)
    defaults = claude_env(base_url, alias)

    data = _read_json_object(settings_file)  # raises ValueError on corrupt non-empty file
    previous = {
        'model': data.get('model'),
        'apiKeyHelper': data.get('apiKeyHelper'),
        **{f'env.{k}': (data.get('env') or {}).get(k) for k in defaults},
    } if isinstance(data, dict) else {}

    data['model'] = alias
    data['apiKeyHelper'] = helper_cmd
    env = data.get('env')
    if not isinstance(env, dict):
        env = {}
    # Drop stale `{file:...}` references from earlier llmCode versions before merging fresh values.
    if isinstance(env.get('ANTHROPIC_API_KEY'), str) and ('{file:' in env['ANTHROPIC_API_KEY']):
        env.pop('ANTHROPIC_API_KEY', None)
    env.update(defaults)
    data['env'] = env

    _write_json_merged(settings_file, data)
    record_harness_write(
        'claude',
        {'model': alias, 'apiKeyHelper': helper_cmd, **{f'env.{k}': v for k, v in defaults.items()}},
        previous=previous,
    )
    return settings_file


def write_claude_mcp_config(home: Path, mcp_servers: Optional[Dict[str, Dict[str, Any]]] = None) -> Path:
    """
    Writes or updates user-scope MCP servers in `<home>/.claude.json`.
    Strict opt-in: only actively selected MCP servers are written; all other user config preserved.
    """
    claude_json = home / '.claude.json'
    data = _read_json_object(claude_json)

    selected = mcp_servers if mcp_servers is not None else get_configured_mcp_servers()
    mcp_map = data.setdefault('mcpServers', {})

    for name, spec in selected.items():
        cmd = spec.get('command') or ''
        args = spec.get('args') or []
        env = spec.get('env') or {}
        entry: Dict[str, Any] = {
            'type': spec.get('type') or 'stdio',
            'command': cmd,
            'args': list(args),
            'env': env,
        }
        mcp_map[name] = entry

    with _harness_io_lock:
        original_text = claude_json.read_text(encoding='utf-8') if claude_json.is_file() else ''
        new_text = json.dumps(data, indent=2) + '\n'
        if new_text != original_text:
            if original_text:
                backup(claude_json)
            _atomic_write_text(claude_json, new_text)
    return claude_json


def write_codex_mcp_config(home: Path, mcp_servers: Optional[Dict[str, Dict[str, Any]]] = None) -> Path:
    """
    Syncs ONLY the `[mcp_servers.*]` tables in `<home>/.codex/config.toml` (setup/check-update path).
    Endpoint/model/provider overrides are NEVER written here — those belong to deploy-time
    `write_codex_default_config()`. Existing user sections and comments outside llmCode-owned MCP
    entries are preserved; TOML is validated before the atomic replace.
    """
    codex_dir = home / '.codex'
    codex_dir.mkdir(parents=True, exist_ok=True)
    cfg = codex_dir / 'config.toml'
    original_text = cfg.read_text(encoding='utf-8') if cfg.is_file() else ''

    selected = mcp_servers if mcp_servers is not None else get_configured_mcp_servers()
    llmcode_names = list(DEFAULT_MCP_CATALOG.keys())

    # Split existing file into: pre-section user text + drop llmCode-managed [mcp_servers.<name>] blocks.
    lines = original_text.splitlines() if original_text else []
    kept: List[str] = []
    i = 0
    while i < len(lines):
        m = re.match(r'^\[\[?mcp_servers\.("?.*?"?)\]?$', lines[i].strip())
        table_hdr = re.match(r'^\[mcp_servers\.(.+)\]$', lines[i].strip())
        if table_hdr:
            raw_name = table_hdr.group(1).strip().strip('"').strip("'")
            # Drop this whole table (until next top-level [table]/[[array]] or EOF).
            j = i + 1
            while j < len(lines) and not re.match(r'^\[\[?[^\]]+\]\]?$', lines[j].strip()):
                j += 1
            if raw_name in llmcode_names:
                i = j
                continue
        kept.append(lines[i])
        i += 1

    body = '\n'.join(kept).strip()
    blocks: List[str] = []
    for name, spec in selected.items():
        cmd = spec.get('command') or ''
        args = spec.get('args') or []
        env = spec.get('env') or {}
        tbl = [f'[mcp_servers.{_toml_str(name)}]', f'command = {_toml_str(cmd)}',
               f'args = [{", ".join(_toml_str(a) for a in args)}]']
        if env:
            env_pairs = ', '.join(f'{_toml_str(k)} = {_toml_str(v)}' for k, v in env.items())
            tbl.append(f'env = {{{env_pairs}}}')
        tbl.append('enabled = true')
        blocks.append('\n'.join(tbl))

    new_text = ((body + '\n\n' if body else '') + ('\n\n'.join(blocks) + '\n' if blocks else ''))
    toml_mod = _toml_module()
    if toml_mod is not None and new_text.strip():
        toml_mod.loads(new_text)  # Fail BEFORE writing when the merge produced invalid TOML

    with _harness_io_lock:
        if original_text:
            backup(cfg)
        _atomic_write_text(cfg, (new_text + '\n') if new_text else '')
    return cfg


def write_codex_default_config(
    home: Path,
    base_url: str,
    alias: str,
    context: int = 0,
    mcp_servers: Optional[Dict[str, Dict[str, Any]]] = None,
    update_global: bool = True,
) -> Path:
    """
    Deploy-time direct merge (C3) into `<home>/.codex/config.toml`: root `model`/`model_provider`/
    `model_context_window` keys and the `[model_providers.llmcode]` table are updated IN PLACE,
    preserving user sections/comments. Values are TOML-validated before `harness_state.json` is
    written; the state write rolls back if the atomic replace fails. Never sets approval_policy.
    """
    codex_dir = home / '.codex'
    codex_dir.mkdir(parents=True, exist_ok=True)
    cleanup_legacy_codex_config(home)
    cfg = codex_dir / 'config.toml'

    provider_block = '\n'.join([
        f'[model_providers.{CODEX_PROFILE}]',
        f'name = {_toml_str("llmCode local (" + alias + ")")}',
        f'base_url = {_toml_str(base_url.rstrip("/") + "/v1")}',
        f'env_key = {_toml_str(CODEX_KEY_ENV)}',
        'wire_api = "responses"',
        'stream_idle_timeout_ms = 600000',
    ])

    root_updates: Dict[str, Any] = {'model': alias, 'model_provider': CODEX_PROFILE}
    if context > 0:
        root_updates['model_context_window'] = int(context)

    original_text = cfg.read_text(encoding='utf-8') if cfg.is_file() else ''
    toml_mod = _toml_module()
    if original_text.strip() and toml_mod is not None:
        try:
            parsed = toml_mod.loads(original_text)
            if not isinstance(parsed, dict):
                raise ValueError('config.toml root is not a table')
        except Exception as exc:
            raise ValueError(f'refusing to overwrite unparseable TOML at {cfg}: {exc}') from exc

    previous = _snapshot_codex_root(cfg, list(root_updates.keys()), f'providers.{CODEX_PROFILE}')

    new_text = _merge_codex_root(original_text, root_updates, provider_block)
    if toml_mod is not None and new_text.strip():
        try:
            toml_mod.loads(new_text)
        except Exception as exc:
            raise ValueError(f'merged codex TOML invalid for {cfg}: {exc}') from exc

    with _harness_io_lock:
        if original_text and new_text != original_text:
            backup(cfg)
        # State is recorded only AFTER a successful atomic replace, so a failed write cannot leave
        # harness_state.json claiming llmCode values the file never received (no rollback needed).
        _atomic_write_text(cfg, (new_text + '\n') if new_text else '')

    written = {k: v for k, v in root_updates.items()}
    written[f'providers.{CODEX_PROFILE}'] = provider_block
    record_harness_write('codex', written, previous=previous or None)
    return cfg


def _scan_toml_tables(text: str) -> List[Tuple[int, int, str]]:
    """
    Returns (start_line, end_line_exclusive, table_name) for every top-level `[table]`/`[[array of tables]]`
    header in TOML text, tracking triple-quoted multiline strings so headers inside string values are skipped.
    Line indices refer to `text.splitlines()`.
    """
    lines = text.splitlines() if text else []
    spans: List[Tuple[int, int, str]] = []
    in_triple_d = False
    in_triple_s = False
    i = 0
    n = len(lines)
    while i < n:
        line = lines[i]
        stripped = line.strip()
        outside = (not in_triple_d) and (not in_triple_s)
        if outside:
            m = re.match(r'^\[\[([^\[\]]+)\]\]$', stripped) or re.match(r'^\[([^\[\]]+)\]$', stripped)
            if m:
                # Find the end of this table: next top-level header line (also string-aware).
                j = i + 1
                while j < n:
                    s2 = lines[j].strip()
                    if not in_triple_d and not in_triple_s and (re.match(r'^\[\[', s2) or re.match(r'^\[[^\[\]]+\]$', s2)):
                        break
                    # Update multiline state inside the table body so a later header is detected correctly.
                    in_triple_d, in_triple_s = _toggle_triple_state(lines[j], in_triple_d, in_triple_s)
                    j += 1
                spans.append((i, j, m.group(1)))
                i = j
                continue
        in_triple_d, in_triple_s = _toggle_triple_state(line, in_triple_d, in_triple_s)
        i += 1
    return spans


def _toggle_triple_state(line: str, in_d: bool, in_s: bool) -> Tuple[bool, bool]:
    """Toggles multiline-string state per occurrence of triple-double/triple-single quote delimiters on a line."""
    pos = 0
    while pos < len(line):
        if not in_d and line.startswith('"""', pos):
            in_d = True
            pos += 3
            continue
        if in_d and line.startswith('"""', pos):
            in_d = False
            pos += 3
            continue
        if not in_s and line.startswith("'''", pos):
            in_s = True
            pos += 3
            continue
        if in_s and line.startswith("'''", pos):
            in_s = False
            pos += 3
            continue
        pos += 1
    return in_d, in_s


def _root_region_end(text: str) -> int:
    """Index of the first line that starts a top-level table; len(lines) when the file has no tables."""
    lines = text.splitlines() if text else []
    spans = _scan_toml_tables(text)
    return spans[0][0] if spans else len(lines)


def _snapshot_codex_root(cfg_path: Path, keys: List[str], provider_table: str) -> Dict[str, Any]:
    """Captures current values of llmCode-managed root keys + provider table BEFORE the deploy merge."""
    if not cfg_path.is_file():
        prev: Dict[str, Any] = {k: None for k in keys}
        prev[provider_table] = None
        return prev
    text = cfg_path.read_text(encoding='utf-8')
    lines = text.splitlines()
    root_end = _root_region_end(text)
    prev = {}
    for k in keys:
        prev[k] = None
        for line in lines[:root_end]:
            if line.strip().startswith('#'):
                continue
            m = re.match(rf'^{re.escape(k)}\s*=\s*(.+)$', line.strip())
            if m:
                prev[k] = _normalize_toml_scalar(m.group(1).strip())
                break
    # Provider table body (if user already has one) for conditional revert comparison.
    tbl_body: List[str] = []
    in_tbl = False
    spans = {name: (s, e) for s, e, name in _scan_toml_tables(text)}
    span = spans.get(provider_table)
    if span:
        tbl_body = lines[span[0]:span[1]]
    prev[provider_table] = '\n'.join(tbl_body).strip() or None
    return prev


def _merge_codex_root(original_text: str, root_updates: Dict[str, Any], provider_block: str) -> str:
    """
    Merges llmCode root keys and the `[model_providers.llmcode]` table into codex config.toml text in place.
    Root region = lines before the first top-level `[table]`/`[[array]]` header (multiline strings tracked).
    Existing user tables, comments and unrelated sections are preserved verbatim; a pre-existing llmCode
    provider table is replaced at its original position, otherwise it is appended at EOF.
    """
    lines = original_text.splitlines() if original_text else []
    root_end = _root_region_end(original_text)
    root_lines = lines[:root_end]
    rest_lines = lines[root_end:]

    emitted: set = set()
    out_root: List[str] = []
    for line in root_lines:
        stripped = line.strip()
        m = None if stripped.startswith('#') else re.match(r'^([A-Za-z0-9_\-]+)\s*=', stripped)
        if m and m.group(1) in root_updates:
            key = m.group(1)
            out_root.append(f'{key} = {_render_toml_value(root_updates[key])}')
            emitted.add(key)
        else:
            out_root.append(line)
    for key, val in root_updates.items():
        if key not in emitted:
            # Insert missing keys at the end of the root region (before the first table).
            insert_at = len(out_root)
            while insert_at > 0 and not out_root[insert_at - 1].strip():
                insert_at -= 1
            out_root.insert(insert_at, f'{key} = {_render_toml_value(val)}')

    provider_header = re.compile(rf'^\[model_providers\.{re.escape(CODEX_PROFILE)}\]$')
    rest_text_lines = list(rest_lines)
    replaced_provider = False
    for s, e, name in _scan_toml_tables('\n'.join(rest_lines)):
        if name == f'model_providers.{CODEX_PROFILE}':
            # Offsets are relative to the joined rest text; splice in place (replace at original position).
            rest_text_lines[s:e] = provider_block.splitlines() + ['']
            replaced_provider = True
            break

    result_root_text = '\n'.join(out_root).strip('\n')
    if not replaced_provider:
        # Append the llmCode provider table after all existing content.
        tail = '\n'.join(rest_text_lines).rstrip('\n')
        rest_text_lines = (tail.splitlines() if tail else []) + ['', provider_block, '']

    final_root = result_root_text
    final_rest = '\n'.join(rest_text_lines).strip('\n')
    if final_root and final_rest:
        return f'{final_root}\n\n{final_rest}\n'
    body = final_root or final_rest
    return (body + '\n') if body else ''


def write_opencode_config(
    project_dir: Optional[Path],
    alias: str,
    port: int,
    rag_context_file: Optional[Path] = None,
    context_limit: Optional[int] = None,
    mcp_servers: Optional[Dict[str, Dict[str, Any]]] = None,
    config_path: Optional[Path] = None,
    home: Optional[Path] = None,
) -> Path:
    """
    Deploy-time direct merge (C3) into the global OpenCode configuration (~/.config/opencode/opencode.jsonc),
    using the official OpenCode v2 schema (providers, permissions array, mcp.servers map). User keys are
    preserved; JSONC comments survive via text-level surgical editing of llmCode-owned keys only.
    """
    cfg_path = config_path if config_path is not None else (
        Path(home) / '.config' / 'opencode' / 'opencode.jsonc' if home is not None else GLOBAL_OPENCODE_CONFIG
    )
    base_home = Path(home) if home is not None else Path.home()
    cfg_path.parent.mkdir(parents=True, exist_ok=True)

    original_text = cfg_path.read_text(encoding='utf-8') if cfg_path.is_file() else ''
    data = _read_jsonc_object(cfg_path)  # raises ValueError on corrupt non-empty JSONC (never resets to {})
    data.setdefault('$schema', 'https://opencode.ai/config.json')

    providers = data.get('providers')
    if not isinstance(providers, dict):
        providers = {}
        data['providers'] = providers

    ctx = context_limit
    if not ctx:
        try:
            st = json.loads(DEPLOY_STATE_FILE.read_text(encoding='utf-8'))
            ctx = int(st.get('last_context', 0))
        except Exception:
            ctx = 0
    if not ctx or ctx <= 0:
        ctx = 16384

    out_limit = min(4096, max(1024, ctx // 8))
    model_entry = {
        'name': alias,
        'capabilities': {
            'tools': True,
            'reasoning': {
                'supported': True,
                'effort': ['low', 'medium', 'high', 'xhigh'],
            },
        },
        'limit': {'context': ctx, 'output': out_limit},
        'variants': [
            {'id': 'low', 'settings': {'reasoningEffort': 'low'}},
            {'id': 'medium', 'settings': {'reasoningEffort': 'medium'}},
            {'id': 'high', 'settings': {'reasoningEffort': 'high'}},
            {'id': 'xhigh', 'settings': {'reasoningEffort': 'xhigh'}},
        ],
    }

    prev_provider = providers.get('llmcode')
    providers['llmcode'] = {
        'package': 'aisdk:@ai-sdk/openai-compatible',
        'name': f'llmCode ({alias})',
        'settings': {
            'baseURL': f'http://127.0.0.1:{port}/v1',
            'apiKey': f'{{file:{API_KEY_FILE.as_posix()}}}',
            'timeout': 600000,
        },
        'models': {alias: model_entry},
    }

    prev_model = data.get('model')
    new_model = f'llmcode/{alias}'
    data['model'] = new_model
    # default_agent is only set when the user has not chosen one.
    if 'default_agent' not in data:
        data['default_agent'] = 'build'

    # Permissions: llmCode-managed allow-list entries are refreshed; user-specific permission objects kept.
    managed = [p for p in ('read', 'edit', 'glob', 'grep', 'list', 'shell', 'subagent', 'todowrite', 'question')]
    perms = data.get('permissions')
    if not isinstance(perms, list):
        perms = []
        data['permissions'] = perms
    existing_sig = set()
    for item in perms:
        if isinstance(item, dict) and item.get('resource') == '*' and item.get('effect') == 'allow' and item.get('action') in managed:
            existing_sig.add(item.get('action'))
    for action in managed:
        if action not in existing_sig:
            perms.append({'action': action, 'resource': '*', 'effect': 'allow'})

    instr_list: List[str] = []
    global_instr = base_home / '.config' / 'opencode' / 'instructions.md'
    if global_instr.is_file():
        instr_list.append(str(global_instr.resolve()))
    if rag_context_file and rag_context_file.is_file():
        instr_list.append(str(rag_context_file.resolve()))
    prev_instructions = data.get('instructions')
    if instr_list:
        data['instructions'] = instr_list
    else:
        data.pop('instructions', None)

    mcp_root = data.setdefault('mcp', {})
    servers_map = mcp_root.get('servers')
    if not isinstance(servers_map, dict):
        servers_map = {}
        mcp_root['servers'] = servers_map

    # Merge (never clear): refresh llmCode catalogue entries; preserve all user-defined servers.
    selected = mcp_servers if mcp_servers is not None else get_configured_mcp_servers()
    written_mcp: Dict[str, Any] = {}
    for mcp_name, cat_spec in DEFAULT_MCP_CATALOG.items():
        is_active = bool(selected and mcp_name in selected)
        active_spec = selected.get(mcp_name, {}) if is_active else {}
        cmd = active_spec.get('command') or cat_spec.get('command') or ''
        args = active_spec.get('args') if active_spec.get('args') is not None else cat_spec.get('args', [])
        env = active_spec.get('env') or {}
        entry: Dict[str, Any] = {
            'type': 'local',
            'command': [cmd] + list(args),
            'disabled': not is_active,
        }
        if env:
            entry['environment'] = env
        servers_map[mcp_name] = entry
        written_mcp[f'mcp.servers.{mcp_name}'] = json.loads(json.dumps(entry))

    for name, spec in (selected or {}).items():
        if name not in servers_map:
            cmd = spec.get('command') or ''
            args = spec.get('args') or []
            env = spec.get('env') or {}
            entry2 = {'type': 'local', 'command': [cmd] + list(args), 'disabled': False}
            if env:
                entry2['environment'] = env
            servers_map[name] = entry2
            written_mcp[f'mcp.servers.{name}'] = json.loads(json.dumps(entry2))

    previous = {
        'model': prev_model,
        f'providers.llmcode': json.loads(json.dumps(prev_provider)) if prev_provider is not None else None,
    }
    if isinstance(prev_instructions, list):
        previous['instructions'] = prev_instructions
    elif prev_instructions is None:
        previous['instructions'] = None

    with _harness_io_lock:
        if original_text:
            backup(cfg_path)
        _atomic_write_text(cfg_path, json.dumps(data, indent=2) + '\n')

    written_state = {
        'model': new_model,
        f'providers.llmcode': json.loads(json.dumps(providers['llmcode'])),
        **written_mcp,
    }
    record_harness_write('opencode', written_state, previous=previous)

    if project_dir and project_dir.is_dir():
        legacy_proj_cfg = project_dir / 'opencode.json'
        if legacy_proj_cfg.is_file() and legacy_proj_cfg.resolve() != cfg_path.resolve():
            try:
                legacy_proj_cfg.unlink()
            except Exception:
                pass
    return cfg_path


def write_opencode_mcp_config(
    home: Optional[Path] = None,
    mcp_servers: Optional[Dict[str, Dict[str, Any]]] = None,
    config_path: Optional[Path] = None,
) -> Path:
    """
    Setup/check-update path (C3): syncs ONLY `mcp.servers` entries in opencode.jsonc.
    Preserves the user's providers/model/permissions/instructions and any non-catalogue MCP servers;
    accepts an explicit `home` so tests and multi-user installs never touch the real home directory.
    """
    cfg_path = config_path if config_path is not None else (
        Path(home) / '.config' / 'opencode' / 'opencode.jsonc' if home is not None else GLOBAL_OPENCODE_CONFIG
    )
    cfg_path.parent.mkdir(parents=True, exist_ok=True)

    original_text = cfg_path.read_text(encoding='utf-8') if cfg_path.is_file() else ''
    data = _read_jsonc_object(cfg_path) if original_text.strip() else {}

    mcp_root = data.setdefault('mcp', {})
    servers_map = mcp_root.get('servers')
    if not isinstance(servers_map, dict):
        servers_map = {}
        mcp_root['servers'] = servers_map

    selected = mcp_servers if mcp_servers is not None else get_configured_mcp_servers()
    for name in list(DEFAULT_MCP_CATALOG.keys()):
        spec = (selected or {}).get(name)
        cat_spec = DEFAULT_MCP_CATALOG[name]
        if spec is None:
            servers_map.pop(name, None)  # deselect -> remove our catalogue entry; user servers untouched
            continue
        cmd = spec.get('command') or cat_spec.get('command') or ''
        args = spec.get('args') if spec.get('args') is not None else cat_spec.get('args', [])
        env = spec.get('env') or {}
        entry: Dict[str, Any] = {'type': 'local', 'command': [cmd] + list(args)}
        if env:
            entry['environment'] = env
        servers_map[name] = entry

    for name, spec in (selected or {}).items():
        if name not in DEFAULT_MCP_CATALOG and isinstance(spec, dict):
            cmd = spec.get('command') or ''
            args = spec.get('args') or []
            env = spec.get('env') or {}
            entry2 = {'type': 'local', 'command': [cmd] + list(args)}
            if env:
                entry2['environment'] = env
            servers_map[name] = entry2

    with _harness_io_lock:
        if original_text:
            backup(cfg_path)
        _atomic_write_text(cfg_path, json.dumps(data, indent=2) + '\n')
    return cfg_path


def remove_legacy_llmcode_artifacts(home: Optional[Path] = None, venv_dir: Optional[Path] = None) -> List[str]:
    """Deletes pre-C3 isolated files/shims (llmcode.settings.json, llmcode.config.toml(+backups), llmcode-codex*) so upgrades clean themselves."""
    base = Path(home) if home is not None else Path.home()
    removed: List[str] = []
    candidates: List[Path] = [
        base / '.claude' / 'llmcode.settings.json',
        base / '.codex' / f'{CODEX_PROFILE}.config.toml',
        base / '.local' / 'bin' / 'llmcode-codex',
        base / '.local' / 'bin' / 'llmcode-codex.cmd',
    ]
    if venv_dir is not None:
        candidates += [
            venv_dir / 'bin' / 'llmcode-codex',
            venv_dir / 'Scripts' / 'llmcode-codex.cmd',
        ]
    for p in candidates:
        try:
            if p.is_file():
                p.unlink(missing_ok=True)
                removed.append(str(p))
        except Exception:
            pass
    # Bounded glob cleanup for legacy backups of the isolated profile file.
    codex_dir = base / '.codex'
    try:
        if codex_dir.is_dir():
            for bak in list(codex_dir.glob(f'{CODEX_PROFILE}.config.toml.bak-*')):
                bak.unlink(missing_ok=True)
                removed.append(str(bak))
    except Exception:
        pass
    return removed


def cleanup_agent_configs(
    home: Optional[Path] = None,
    venv_dir: Optional[Path] = None,
    config_dir: Optional[Path] = None,
) -> List[str]:
    """
    Uninstall-time cleanup (C2/C3): reverts llmCode keys in the user's real global configs, removes
    legacy isolated files/shims and Tier-2 MCP secrets, then clears local credential files. Never
    clobbers standalone cloud CLI configuration. `config_dir` lets callers pass the repo config dir
    so first-touch state (harness_state.json) is found on uninstall.
    """
    base = home or Path.home()
    cleaned: List[str] = []

    # 1. Revert global configs from first-touch state (conditional; user edits preserved).
    try:
        reverted = revert_harness_configs(home=base, config_dir=config_dir)
        cleaned.extend(reverted)
    except Exception as exc:
        print(f'WARNING: harness revert during cleanup failed: {exc}', file=sys.stderr)

    # 2. Remove legacy isolated files/shims from pre-C3 versions.
    cleaned.extend(remove_legacy_llmcode_artifacts(home=base, venv_dir=venv_dir))

    # 3. Strip llmCode Tier-2 MCP entries from harness configs + remove secrets file.
    tier2_names = {k for k, v in DEFAULT_MCP_CATALOG.items() if v.get('tier') == 2}
    if tier2_names:
        # Claude (~/.claude.json)
        claude_mcp = base / '.claude.json'
        if claude_mcp.is_file():
            try:
                cdata = json.loads(claude_mcp.read_text(encoding='utf-8'))
                if isinstance(cdata, dict) and isinstance(cdata.get('mcpServers'), dict):
                    removed_any = False
                    for t2 in tier2_names:
                        if t2 in cdata['mcpServers']:
                            cdata['mcpServers'].pop(t2, None)
                            removed_any = True
                    if removed_any:
                        with _harness_io_lock:
                            _atomic_write_text(claude_mcp, json.dumps(cdata, indent=2) + '\n')
                        cleaned.append(str(claude_mcp))
            except Exception:
                pass
        # OpenCode (~/.config/opencode/opencode.jsonc)
        oc_cfg = base / '.config' / 'opencode' / 'opencode.jsonc'
        if oc_cfg.is_file():
            try:
                odata = _read_jsonc_object(oc_cfg)
                smap = (odata.get('mcp') or {}).get('servers')
                if isinstance(smap, dict):
                    removed_any = False
                    for t2 in tier2_names:
                        if t2 in smap:
                            smap.pop(t2, None)
                            removed_any = True
                    if removed_any:
                        with _harness_io_lock:
                            _atomic_write_text(oc_cfg, json.dumps(odata, indent=2) + '\n')
                        cleaned.append(str(oc_cfg))
            except Exception:
                pass

    cfg_root = Path(config_dir) if config_dir is not None else None
    mcp_sec = (cfg_root / MCP_SECRETS_FILE.name) if cfg_root is not None else MCP_SECRETS_FILE
    try:
        if mcp_sec.is_file():
            mcp_sec.unlink(missing_ok=True)
            cleaned.append(str(mcp_sec))
    except Exception as exc:
        print(f'WARNING: failed to remove {mcp_sec}: {exc}', file=sys.stderr)

    # 4. Clear local credentials (C2): api_key + agent.env + dash_token (scoped to config_dir when provided).
    from src.common.paths import AGENT_ENV_FILE, DASH_TOKEN_FILE
    cred_files = (
        ((cfg_root / API_KEY_FILE.name), (cfg_root / AGENT_ENV_FILE.name), (cfg_root / DASH_TOKEN_FILE.name))
        if cfg_root is not None
        else (API_KEY_FILE, AGENT_ENV_FILE, DASH_TOKEN_FILE)
    )
    for f in cred_files:
        try:
            if f.is_file():
                f.unlink(missing_ok=True)
                cleaned.append(str(f))
        except Exception as exc:
            print(f'WARNING: failed to remove {f}: {exc}', file=sys.stderr)

    return cleaned


def setup_all_agent_configs(
    home: Optional[Path] = None,
    port: int = 8080,
    non_interactive: bool = False,
    selected_agents: Optional[List[str]] = None,
) -> Dict[str, Path]:
    """
    Setup/check-update harness sync (C3): MCP servers ONLY. Endpoint/model/provider overrides are
    deliberately NOT written here — those belong to deploy time (`write_*_default_config` /
    `write_claude_settings` direct merges). Also migrates away legacy isolated files/shims.
    """
    user_home = home or Path.home()
    results: Dict[str, Path] = {}
    cleaned = remove_legacy_llmcode_artifacts(home=user_home)
    if cleaned:
        print(f'Migrated legacy llmCode config artifacts (removed {len(cleaned)} file(s)).')

    selected_list = selected_agents if selected_agents is not None else get_selected_agents()
    if 'opencode' in selected_list:
        results['opencode_mcp'] = write_opencode_mcp_config(user_home)
    if 'claude' in selected_list:
        results['claude_mcp'] = write_claude_mcp_config(user_home)
    if 'codex' in selected_list:
        results['codex_mcp'] = write_codex_mcp_config(user_home)
    return results