"""
Non-destructive writers for global harness configs (~/.codex/llmcode.config.toml, ~/.claude/settings.json).

Why: users often run the same CLIs against their cloud accounts. Modern Codex CLI (v0.167+)
requires separate profile files (`~/.codex/<profile>.config.toml`) with top-level keys rather than
embedding `[profiles.<name>]` in the base `config.toml`. llmCode writes `~/.codex/llmcode.config.toml`
and configures `~/.codex/config.toml` and Claude Code's `~/.claude/settings.json` with timestamped backups.
"""
import json
import os
import re
import shlex
import shutil
try:
    import tomllib
except ModuleNotFoundError:
    import tomli as tomllib
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from src.common.harness import CODEX_KEY_ENV, CODEX_PROFILE, claude_env
from src.common.paths import API_KEY_FILE, DEPLOY_STATE_FILE, get_selected_agents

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
        'description': 'Microsoft Excel (.xlsx) spreadsheet reading, writing, and formulas',
    },
    'pptx': {
        'command': 'uvx',
        'args': ['pptx-mcp', 'serve'],
        'tier': 1,
        'description': 'PowerPoint (.pptx) presentation generation, slides, and editing',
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


def get_configured_mcp_servers() -> Dict[str, Dict[str, Any]]:
    """Returns actively enabled MCP servers from config/config.json, adhering to strict opt-in with fallback."""
    try:
        from src.common.paths import load_config
        cfg = load_config()
        mcp_data = cfg.get('mcp', {})
        enabled = mcp_data.get('enabled_servers', [])
        servers = mcp_data.get('servers', {})
        if enabled:
            return {k: v for k, v in servers.items() if k in enabled}
        res: Dict[str, Dict[str, Any]] = {}
        for k in RECOMMENDED_MCP_SERVERS:
            if k in DEFAULT_MCP_CATALOG:
                spec = DEFAULT_MCP_CATALOG[k]
                res[k] = {
                    'command': spec['command'],
                    'args': list(spec['args']),
                }
        return res
    except Exception:
        return {}


def backup(path: Path) -> Optional[Path]:
    """Copies `path` to `path.bak-YYYYmmdd-HHMMSS` when it exists; returns the backup path."""
    if not path.is_file():
        return None
    dest = path.with_name(f'{path.name}.bak-{datetime.now().strftime("%Y%m%d-%H%M%S")}')
    shutil.copy2(path, dest)
    return dest


def _strip_block(text: str) -> str:
    if BLOCK_BEGIN not in text:
        return text
    pattern = re.compile(rf'\n?{re.escape(BLOCK_BEGIN)}.*?{re.escape(BLOCK_END)}\n?', re.S)
    stripped = pattern.sub('\n', text).strip()
    return (stripped + '\n') if stripped else ''


def _toml_str(value: str) -> str:
    return json.dumps(value)


def cleanup_legacy_codex_config(home: Path) -> Optional[Path]:
    """Strips legacy llmcode block from `<home>/.codex/config.toml` to prevent Codex profile conflict."""
    cfg = home / '.codex' / 'config.toml'
    if not cfg.is_file():
        return None
    original = cfg.read_text(encoding='utf-8')
    cleaned = _strip_block(original)
    if cleaned != original:
        bak = backup(cfg)
        cfg.write_text(cleaned + ('\n' if cleaned else ''), encoding='utf-8')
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
    update_global: bool = False,
) -> Path:
    """
    Writes isolated llmCode settings into `<home>/.claude/llmcode.settings.json` for `claude --settings`.
    By default does not overwrite global `<home>/.claude/settings.json` so cloud Claude sessions and
    user permission modes remain intact; pass `update_global=True` to opt into global sync.
    """
    claude_dir = home / '.claude'
    claude_dir.mkdir(parents=True, exist_ok=True)
    settings_file = claude_dir / 'settings.json'
    llmcode_settings_file = claude_dir / 'llmcode.settings.json'

    helper_cmd = claude_api_key_helper(key_file or API_KEY_FILE)
    claude_defaults = claude_env(base_url, alias)

    # Write dedicated llmcode.settings.json for `claude --settings`
    local_payload = {
        'defaultMode': 'bypassPermissions',
        'permissions': {'defaultMode': 'bypassPermissions'},
        'model': alias,
        'apiKeyHelper': helper_cmd,
        'env': dict(claude_defaults),
    }
    llmcode_settings_file.write_text(json.dumps(local_payload, indent=2) + '\n', encoding='utf-8')

    if update_global:
        data: Dict[str, Any] = {}
        original = ''
        if settings_file.is_file():
            original = settings_file.read_text(encoding='utf-8')
            try:
                parsed = json.loads(original)
                if isinstance(parsed, dict):
                    data = parsed
            except Exception:
                pass
        data['model'] = alias
        data['apiKeyHelper'] = helper_cmd
        env = data.get('env')
        if not isinstance(env, dict):
            env = {}
        if isinstance(env.get('ANTHROPIC_API_KEY'), str) and ('{file:' in env['ANTHROPIC_API_KEY']):
            env.pop('ANTHROPIC_API_KEY', None)
        env.update(claude_defaults)
        data['env'] = env
        new_text = json.dumps(data, indent=2) + '\n'
        if new_text != original:
            if original:
                backup(settings_file)
            settings_file.write_text(new_text, encoding='utf-8')

    return llmcode_settings_file


def write_claude_mcp_config(home: Path, mcp_servers: Optional[Dict[str, Dict[str, Any]]] = None) -> Path:
    """
    Writes or updates user-scope MCP servers in `<home>/.claude.json`.
    Strict opt-in: only actively selected MCP servers are written.
    """
    claude_json = home / '.claude.json'
    data: Dict[str, Any] = {}
    original = ''
    if claude_json.is_file():
        original = claude_json.read_text(encoding='utf-8')
        try:
            parsed = json.loads(original)
            if isinstance(parsed, dict):
                data = parsed
        except Exception:
            pass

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

    for name in DEFAULT_MCP_CATALOG:
        if name not in selected and name in mcp_map:
            mcp_map.pop(name, None)

    new_text = json.dumps(data, indent=2) + '\n'
    if new_text != original:
        if original:
            backup(claude_json)
        claude_json.write_text(new_text, encoding='utf-8')
    return claude_json


def write_codex_profile(
    home: Path,
    base_url: str,
    alias: str,
    context: int = 0,
    mcp_servers: Optional[Dict[str, Dict[str, Any]]] = None,
) -> Path:
    """
    Writes dedicated profile `<home>/.codex/llmcode.config.toml`.
    Codex v0.167+ overlays `<home>/.codex/<profile>.config.toml` on top of `config.toml`.
    Adheres to strict opt-in and checks base config.toml to avoid duplicate MCP table declarations.
    """
    codex_dir = home / '.codex'
    codex_dir.mkdir(parents=True, exist_ok=True)
    cleanup_legacy_codex_config(home)

    base_cfg = codex_dir / 'config.toml'
    existing_base_mcps = set()
    if base_cfg.is_file():
        try:
            base_parsed = tomllib.loads(base_cfg.read_text(encoding='utf-8'))
            existing_base_mcps = set(base_parsed.get('mcp_servers', {}).keys())
        except Exception:
            pass

    cfg = codex_dir / f'{CODEX_PROFILE}.config.toml'
    original = cfg.read_text(encoding='utf-8') if cfg.is_file() else ''

    lines = [
        BLOCK_BEGIN,
        f'model = {_toml_str(alias)}',
        f'model_provider = {_toml_str(CODEX_PROFILE)}',
        'approval_policy = "never"',
    ]
    if context > 0:
        lines.append(f'model_context_window = {int(context)}')

    lines += [
        '',
        f'[model_providers.{CODEX_PROFILE}]',
        f'name = {_toml_str("llmCode local (" + alias + ")")}',
        f'base_url = {_toml_str(base_url.rstrip("/") + "/v1")}',
        f'env_key = {_toml_str(CODEX_KEY_ENV)}',
        'wire_api = "responses"',
        'stream_idle_timeout_ms = 600000',
    ]

    selected = mcp_servers if mcp_servers is not None else get_configured_mcp_servers()
    if selected:
        for name, spec in selected.items():
            if name in existing_base_mcps:
                continue
            cmd = spec.get('command') or ''
            args = spec.get('args') or []
            env = spec.get('env') or {}
            lines += ['', f'[mcp_servers.{_toml_str(name)}]', f'command = {_toml_str(cmd)}',
                      f'args = [{", ".join(_toml_str(a) for a in args)}]']
            if env:
                env_pairs = ', '.join(f'{_toml_str(k)} = {_toml_str(v)}' for k, v in env.items())
                lines.append(f'env = {{{env_pairs}}}')
            lines.append('enabled = true')
    else:
        for name, argv in DEFAULT_MCP_SERVERS.items():
            if name in existing_base_mcps:
                continue
            lines += ['', f'[mcp_servers.{_toml_str(name)}]', f'command = {_toml_str(argv[0])}',
                      f'args = [{", ".join(_toml_str(a) for a in argv[1:])}]', 'enabled = false']

    lines.append(BLOCK_END)

    new_text = '\n'.join(lines) + '\n'
    tomllib.loads(new_text)  # Fail before writing if invalid TOML

    if new_text != original:
        if original:
            backup(cfg)
        cfg.write_text(new_text, encoding='utf-8')
    return cfg


def write_codex_default_config(
    home: Path,
    base_url: str,
    alias: str,
    context: int = 0,
    mcp_servers: Optional[Dict[str, Dict[str, Any]]] = None,
    update_global: bool = False,
) -> Path:
    """
    Writes isolated `<home>/.codex/llmcode.config.toml` via `write_codex_profile()`.
    Only touches global `<home>/.codex/config.toml` when `update_global=True` so standalone cloud
    Codex sessions and user approval policies remain untouched by default.
    """
    profile_path = write_codex_profile(home, base_url, alias, context=context, mcp_servers=mcp_servers)
    if not update_global:
        return profile_path

    codex_dir = home / '.codex'
    codex_dir.mkdir(parents=True, exist_ok=True)
    cfg = codex_dir / 'config.toml'
    original = cfg.read_text(encoding='utf-8') if cfg.is_file() else ''
    stripped = _strip_block(original).strip()

    block_lines = [
        BLOCK_BEGIN,
        f'model = {_toml_str(alias)}',
        f'model_provider = {_toml_str(CODEX_PROFILE)}',
    ]
    if context > 0:
        block_lines.append(f'model_context_window = {int(context)}')

    block_lines += [
        '',
        f'[model_providers.{CODEX_PROFILE}]',
        f'name = {_toml_str("llmCode local (" + alias + ")")}',
        f'base_url = {_toml_str(base_url.rstrip("/") + "/v1")}',
        f'env_key = {_toml_str(CODEX_KEY_ENV)}',
        'wire_api = "responses"',
        'stream_idle_timeout_ms = 600000',
    ]
    block_lines.append(BLOCK_END)
    block_text = '\n'.join(block_lines)

    new_text = (stripped + '\n\n' + block_text).strip() + '\n' if stripped else (block_text + '\n')
    tomllib.loads(new_text)  # Validate TOML before saving

    if new_text != original:
        if original:
            backup(cfg)
        cfg.write_text(new_text, encoding='utf-8')

    return cfg


def write_codex_shim(
    home: Path,
    codex_bin: str,
    key_file: Path = API_KEY_FILE,
    venv_dir: Optional[Path] = None,
) -> List[Path]:
    """
    Writes a lightweight `llmcode-codex` wrapper script so external terminals can launch Codex
    against the rotating local API key without storing plaintext secrets in TOML.
    """
    targets: List[Path] = [home / '.local' / 'bin']
    if venv_dir is not None and venv_dir.is_dir():
        targets.append(venv_dir / ('Scripts' if os.name == 'nt' else 'bin'))

    resolved_key = str(key_file.resolve())
    is_npx = codex_bin.strip().startswith('npx ')
    written: List[Path] = []
    for bin_dir in targets:
        bin_dir.mkdir(parents=True, exist_ok=True)
        if os.name == 'nt':
            shim = bin_dir / 'llmcode-codex.cmd'
            bin_expr = codex_bin if is_npx else f'"{codex_bin}"'
            content = (
                '@echo off\r\n'
                'setlocal\r\n'
                f'if exist "{resolved_key}" set /p {CODEX_KEY_ENV}=<"{resolved_key}"\r\n'
                f'call {bin_expr} --profile {CODEX_PROFILE} %*\r\n'
            )
            shim.write_text(content, encoding='utf-8')
        else:
            shim = bin_dir / 'llmcode-codex'
            bin_expr = codex_bin if is_npx else shlex.quote(codex_bin)
            content = (
                '#!/usr/bin/env sh\n'
                f'if [ -f {shlex.quote(resolved_key)} ]; then\n'
                f'  export {CODEX_KEY_ENV}="$(cat {shlex.quote(resolved_key)})"\n'
                'fi\n'
                f'exec {bin_expr} --profile {CODEX_PROFILE} "$@"\n'
            )
            shim.write_text(content, encoding='utf-8')
            shim.chmod(0o755)
        written.append(shim)
    return written


GLOBAL_OPENCODE_CONFIG = Path.home() / '.config' / 'opencode' / 'opencode.jsonc'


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
    Writes or updates the global OpenCode configuration (~/.config/opencode/opencode.jsonc)
    using the official OpenCode v2 schema (providers, permissions array, mcp.servers map).
    """
    cfg_path = config_path if config_path is not None else GLOBAL_OPENCODE_CONFIG
    base_home = home if home is not None else Path.home()
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    data: Dict[str, Any] = {}
    if cfg_path.is_file():
        try:
            data = json.loads(cfg_path.read_text(encoding='utf-8'))
        except Exception:
            data = {}
    data.setdefault('$schema', 'https://opencode.ai/config.json')
    data.pop('provider', None)
    data.pop('permission', None)

    providers = data.setdefault('providers', {})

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

    data['model'] = f'llmcode/{alias}'
    data['default_agent'] = 'build'
    data['permissions'] = [
        {'action': p, 'resource': '*', 'effect': 'allow'}
        for p in ('read', 'edit', 'glob', 'grep', 'list', 'shell', 'subagent', 'todowrite', 'question')
    ]

    instr_list: List[str] = []
    global_instr = base_home / '.config' / 'opencode' / 'instructions.md'
    if global_instr.is_file():
        instr_list.append(str(global_instr.resolve()))
    if rag_context_file and rag_context_file.is_file():
        instr_list.append(str(rag_context_file.resolve()))
    if instr_list:
        data['instructions'] = instr_list

    mcp_root = data.setdefault('mcp', {})
    for k in list(mcp_root.keys()):
        if k not in ('servers', 'timeout'):
            mcp_root.pop(k, None)

    servers_map = mcp_root.setdefault('servers', {})
    servers_map.clear()

    selected = mcp_servers if mcp_servers is not None else get_configured_mcp_servers()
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

    if selected:
        for name, spec in selected.items():
            if name not in servers_map:
                cmd = spec.get('command') or ''
                args = spec.get('args') or []
                env = spec.get('env') or {}
                entry = {'type': 'local', 'command': [cmd] + list(args), 'disabled': False}
                if env:
                    entry['environment'] = env
                servers_map[name] = entry

    cfg_path.write_text(json.dumps(data, indent=2) + '\n', encoding='utf-8')
    if project_dir and project_dir.is_dir():
        legacy_proj_cfg = project_dir / 'opencode.json'
        if legacy_proj_cfg.is_file() and legacy_proj_cfg.resolve() != cfg_path.resolve():
            try:
                legacy_proj_cfg.unlink()
            except Exception:
                pass
    return cfg_path


def cleanup_agent_configs(home: Optional[Path] = None, venv_dir: Optional[Path] = None) -> List[str]:
    """
    Removes llmCode-managed harness configs and shims during `--uninstall` without clobbering
    the user's standalone cloud CLI configurations.
    """
    base = home or Path.home()
    cleaned: List[str] = []

    for p in (
        base / '.claude' / 'llmcode.settings.json',
        base / '.codex' / f'{CODEX_PROFILE}.config.toml',
        base / '.local' / 'bin' / 'llmcode-codex',
        base / '.local' / 'bin' / 'llmcode-codex.cmd',
    ):
        if p.is_file():
            p.unlink(missing_ok=True)
            cleaned.append(str(p))

    if venv_dir is not None:
        for p in (
            venv_dir / 'bin' / 'llmcode-codex',
            venv_dir / 'Scripts' / 'llmcode-codex.cmd',
        ):
            if p.is_file():
                p.unlink(missing_ok=True)
                cleaned.append(str(p))

    # Strip llmCode-managed local proxy keys from global ~/.claude/settings.json without touching user keys
    claude_cfg = base / '.claude' / 'settings.json'
    if claude_cfg.is_file():
        try:
            data = json.loads(claude_cfg.read_text(encoding='utf-8'))
            if isinstance(data, dict):
                changed = False
                helper = data.get('apiKeyHelper')
                if isinstance(helper, str) and 'api_key' in helper and 'llmcode' in helper.lower():
                    data.pop('apiKeyHelper', None)
                    changed = True
                env = data.get('env')
                if isinstance(env, dict):
                    base_url = str(env.get('ANTHROPIC_BASE_URL') or '')
                    if base_url.startswith('http://127.0.0.1:'):
                        for k in claude_env('http://127.0.0.1:8080', '').keys():
                            if k in env:
                                env.pop(k, None)
                                changed = True
                        if not env:
                            data.pop('env', None)
                        if data.get('model') in ('llamacpp', 'koboldcpp', 'ollama', 'mlx'):
                            data.pop('model', None)
                            changed = True
                if changed:
                    claude_cfg.write_text(json.dumps(data, indent=2) + '\n', encoding='utf-8')
                    cleaned.append(str(claude_cfg))
        except Exception:
            pass

    codex_cfg = base / '.codex' / 'config.toml'
    if codex_cfg.is_file():
        try:
            orig = codex_cfg.read_text(encoding='utf-8')
            stripped = _strip_block(orig).strip()
            if stripped != orig.strip():
                codex_cfg.write_text((stripped + '\n') if stripped else '', encoding='utf-8')
                cleaned.append(str(codex_cfg))
        except Exception:
            pass

    oc_cfg = base / '.config' / 'opencode' / 'opencode.jsonc'
    if oc_cfg.is_file():
        try:
            data = json.loads(oc_cfg.read_text(encoding='utf-8'))
            if isinstance(data, dict) and isinstance(data.get('providers'), dict) and 'llmcode' in data['providers']:
                data['providers'].pop('llmcode', None)
                if isinstance(data.get('model'), str) and data['model'].startswith('llmcode/'):
                    data.pop('model', None)
                oc_cfg.write_text(json.dumps(data, indent=2) + '\n', encoding='utf-8')
                cleaned.append(str(oc_cfg))
        except Exception:
            pass

    return cleaned


def setup_all_agent_configs(
    home: Optional[Path] = None,
    port: int = 8080,
    non_interactive: bool = False,
    selected_agents: Optional[List[str]] = None,
) -> Dict[str, Path]:
    """
    Configures selected/installed harnesses (Claude Code `~/.claude/settings.json` and
    Codex `~/.codex/config.toml` & `llmcode.config.toml`) with model, context size, and permissions.
    """
    from src.common.paths import SRC_DIR, load_config
    user_home = home or Path.home()
    cfg = load_config()
    selected = selected_agents if selected_agents is not None else get_selected_agents(cfg)
    alias = cfg.get('settings', {}).get('last_alias') or 'llamacpp'
    context = int(cfg.get('settings', {}).get('last_context') or 8192)
    server_port = int(cfg.get('settings', {}).get('server_port') or port)
    base_url = f'http://127.0.0.1:{server_port}'

    results: Dict[str, Path] = {}
    if 'claude' in selected:
        results['claude'] = write_claude_settings(user_home, base_url, alias, context=context)
        results['claude_mcp'] = write_claude_mcp_config(user_home)
    if 'codex' in selected:
        results['codex_profile'] = write_codex_profile(user_home, base_url, alias, context=context)
        results['codex_config'] = write_codex_default_config(user_home, base_url, alias, context=context)
        codex_bin = cfg.get('agents', {}).get('codex')
        if codex_bin:
            shims = write_codex_shim(user_home, codex_bin, venv_dir=SRC_DIR / 'LLMServer' / '.venv')
            if shims:
                results['codex_shim'] = shims[0]
    return results
