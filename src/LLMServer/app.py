import concurrent.futures
from contextlib import asynccontextmanager
import json, os, re, secrets, shlex, struct, subprocess, threading, time, urllib.request, urllib.parse, urllib.error, shutil, signal, uuid
from pathlib import Path, PurePosixPath
from datetime import datetime
from typing import Any, Dict, List, Optional, Set, Tuple
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel, Field

import sys
REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.common.paths import (
    API_KEY_FILE,
    AGENT_ENV_FILE,
    BASALT_RUNTIME_CONFIG,
    DASH_TOKEN_FILE,
    CONFIG_DIR as STORE,
    CONFIG_FILE,
    DAEMON_LOG_FILE,
    DEPLOY_STATE_FILE,
    HARDWARE_FILE,
    MODEL_DIR,
    LOG_FILE,
    STRATA_RUNTIME_CONFIG,
    _atomic_write_json,
    apply_blackwell_long_context_guards,
    build_binary_env,
    get_basalt_binary,
    get_basalt_convert_script,
    get_llama_server_binary,
    get_mlx_python,
    get_selected_agents,
    get_standard_alias,
    get_strata_binary,
    get_strata_server_script,
    get_unsloth_cli,
    get_unsloth_python,
    get_unsloth_studio_dir,
    is_apple_silicon,
    is_basalt_supported,
    is_blackwell_gpu,
    is_unsloth_supported,
    load_config,
    load_hardware,
    no_window_kwargs,
    save_config,
    sync_config,
    write_secret,
)
from src.common.dflash import (
    DFLASH_FAMILY_SPEC_TYPES,
    detect_dflash_spec_type,
    find_sibling_dflash_draft,
    is_dflash_sidecar_name,
    resolve_dflash_spec_type,
)
from src.common.binary_flags import FORBIDDEN_CUSTOM_FLAGS, get_binary_supported_flags, parse_and_sanitize_custom_flags, serialize_flags  # noqa: F401 (re-exported for llmcode.py parity + tests)
from src.common.process import detect_terminal, spawn_in_terminal, kill_process_tree, register_role_pid, clear_role_pid, role_running, _quote_bin, _env_prefix
from src.common.ssl_utils import get_ssl_context
from src.common.rag import (
    RAG_CONTEXT_FILE,
    RAG_INDEX_FILE,
    generate_rag_context_file,
    index_workspace,
    retrieve_chunks,
)
from src.common.harness import (
    HARNESSES,
    get_harness,
    build_launch_command,
    context_warning,
    CODEX_PROFILE,
)
from src.common.harness_config import (
    GLOBAL_OPENCODE_CONFIG,
    write_opencode_config as _write_opencode_config,
    write_codex_default_config,
    write_claude_settings,
    write_claude_mcp_config,
    get_configured_mcp_servers,
    DEFAULT_MCP_CATALOG,
    DEFAULT_MCP_SERVERS,
    load_harness_state,
    revert_harness_configs,
)
from src.common.endpoint import PROXY_PORT_OFFSET, ensure_litellm_proxy, resolve_base_url, stop_litellm_proxy, proxy_status

HOME = Path.home()
ROOT = Path(__file__).resolve().parent
_initial_cfg = load_config()
PORT = int(os.environ.get('LLAMA_PORT', str(_initial_cfg.get('settings', {}).get('server_port', 8080))))
DASH_TOKEN = os.environ.get('LLMCODE_DASH_TOKEN') or secrets.token_urlsafe(24)
lock = threading.RLock()
downloads_lock = threading.RLock()
_poller_stop = threading.Event()
_poller_started = False
proc = None
log_handle = None
harness_procs: Dict[str, List[Dict[str, Any]]] = {
    'opencode': [],
    'claude': [],
    'codex': [],
}
opencode_proc = None
opencode_procs: List[Dict[str, Any]] = harness_procs['opencode']
def _prune_agent_procs(proc_list: List[Dict[str, Any]], legacy_proc: Any = None) -> List[Dict[str, Any]]:
    """Filters active agent processes whose Popen handles are still alive."""
    alive_list: List[Dict[str, Any]] = []
    seen_pids: Set[int] = set()
    for item in proc_list:
        p = item.get('proc')
        if p is not None and p.poll() is None:
            alive_list.append(item)
            if getattr(p, 'pid', None):
                seen_pids.add(p.pid)
    if legacy_proc is not None and legacy_proc.poll() is None and getattr(legacy_proc, 'pid', None) not in seen_pids:
        alive_list.append({
            'pid': legacy_proc.pid,
            'proc': legacy_proc,
            'project_dir': '',
            'started_at': '',
        })
    return alive_list


def strip_incompatible_parallel_flags(custom_args: List[str], parallel_slots: int) -> Tuple[List[str], bool]:
    """Removes `--spec-type draft-mtp` (and standalone `--spec-type`) when `parallel_slots > 1`."""
    if parallel_slots <= 1 or not custom_args:
        return list(custom_args), False
    cleaned: List[str] = []
    stripped = False
    i = 0
    while i < len(custom_args):
        arg = custom_args[i]
        if arg == '--spec-type':
            stripped = True
            if i + 1 < len(custom_args) and not custom_args[i + 1].startswith('-'):
                i += 2
            else:
                i += 1
            continue
        if arg.startswith('--spec-type='):
            stripped = True
            i += 1
            continue
        cleaned.append(arg)
        i += 1
    return cleaned, stripped


def sanitize_managed_custom_flags(
    custom_args: List[str],
    strip_spec: bool = True,
    strip_mmproj: bool = True,
    strip_ple: bool = True,
    preserve_draft_tuning: bool = False,
) -> List[str]:
    """
    Removes CLI flags managed by structured speculative (MTP/DSpark), mmproj, and PLE/lazy-mode
    controls so legacy `custom_flags` do not pass duplicates or stale paths.
    When `preserve_draft_tuning=True` (used for DSpark), explicit `--spec-draft-n-max`, `--spec-draft-n-min`,
    and `--spec-draft-p-min` overrides in `custom_flags` are kept.
    """
    if not custom_args:
        return []
    spec_opts = {
        '--spec-type',
        '--spec-draft-model',
        '--model-draft',
        '-md',
        '--spec-draft-ngl',
        '-ngld',
        '--gpu-layers-draft',
        '--n-gpu-layers-draft',
        '--draft-p-min',
        '--draft-max',
        '--draft',
    }
    if not preserve_draft_tuning:
        spec_opts.update({
            '--spec-draft-n-max',
            '--spec-draft-n-min',
            '--spec-draft-p-min',
        })
    mmproj_opts = {'--mmproj'}
    ple_opts = {'--ple', '--shard', '--lazy-mode', '-lzm'}
    cleaned: List[str] = []
    i = 0
    while i < len(custom_args):
        arg = custom_args[i]
        if strip_spec and (arg in spec_opts or any(arg.startswith(f'{o}=') for o in spec_opts)):
            if '=' not in arg and i + 1 < len(custom_args) and not custom_args[i + 1].startswith('-'):
                i += 2
            else:
                i += 1
            continue
        if strip_mmproj and (arg in mmproj_opts or any(arg.startswith(f'{o}=') for o in mmproj_opts)):
            if '=' not in arg and i + 1 < len(custom_args) and not custom_args[i + 1].startswith('-'):
                i += 2
            else:
                i += 1
            continue
        if strip_ple and (arg in ple_opts or any(arg.startswith(f'{o}=') for o in ple_opts)):
            if '=' not in arg and i + 1 < len(custom_args) and not custom_args[i + 1].startswith('-'):
                i += 2
            else:
                i += 1
            continue
        cleaned.append(arg)
        i += 1
    return cleaned


def _persist_deploy_settings(params: Any, model_path_override: Optional[str] = None) -> None:
    """P1-11: single settings dict shared by /api/start and launch_harness_by_id so persisted state never diverges."""
    active_info = runtime_state.get('active') or {}
    dspark_active = bool(active_info.get('dspark_active'))
    model_path = model_path_override if model_path_override is not None else (params.model_path or load_settings().get('last_model_path', ''))
    data: Dict[str, Any] = {
        'last_model_path': model_path,
        'last_backend': params.backend,
        'last_alias': params.alias,
        'last_layers': params.layers,
        'last_context': params.context,
        'last_parallel': params.parallel,
        'last_threads': params.threads,
        'last_threads_batch': params.threads_batch,
        'last_batch': params.batch,
        'last_ubatch': params.ubatch,
        'last_flash_attn': params.flash_attn,
        'last_kv_cache': params.kv_cache,
        'last_context_extend': params.context_extend,
        'last_rag_enabled': params.rag_enabled,
        'last_temp': params.temp,
        'last_top_p': params.top_p,
        'last_top_k': params.top_k,
        'last_min_p': params.min_p,
        'last_repeat_penalty': params.repeat_penalty,
        'last_main_gpu': params.main_gpu,
        'last_split_mode': params.split_mode,
        'last_lan_access': params.lan_access,
        'last_reasoning': params.reasoning,
        'last_mtp_mode': params.mtp_mode,
        'last_spec_draft_n_max': params.spec_draft_n_max,
        'last_spec_draft_p_min': params.spec_draft_p_min,
        'last_mmproj_mode': params.mmproj_mode,
        'last_ple_mode': params.ple_mode,
        'last_lazy_mode': params.lazy_mode,
        'last_mlx_max_tokens': getattr(params, 'mlx_max_tokens', 4096),
        'last_mlx_draft_model': getattr(params, 'mlx_draft_model', ''),
        'last_mlx_trust_remote_code': bool(getattr(params, 'mlx_trust_remote_code', False)),
        'last_unsloth_load_in_4bit': bool(getattr(params, 'unsloth_load_in_4bit', True)),
        'last_unsloth_dtype': getattr(params, 'unsloth_dtype', 'auto'),
        'last_unsloth_max_tokens': int(getattr(params, 'unsloth_max_tokens', 4096) or 4096),
        'last_unsloth_trust_remote_code': bool(getattr(params, 'unsloth_trust_remote_code', False)),
        'last_basalt_ple_io': getattr(params, 'basalt_ple_io', 'auto'),
        # P1-11: keep explicit DSpark draft-tuning overrides in persisted custom_flags while that run is active.
        'last_custom_flags': serialize_flags(sanitize_managed_custom_flags(
            parse_and_sanitize_custom_flags(params.custom_flags or ''), preserve_draft_tuning=dspark_active,
        )),
    }
    project_dir = getattr(params, 'project_dir', None)
    if project_dir:
        data['last_project_dir'] = str(project_dir)
    save_settings(data)


def load_downloads():
    """Load persisted downloads state from config/config.json."""
    cfg = load_config()
    dl = cfg.get('downloads', {})
    changed = False
    for d in dl.values():
        if isinstance(d, dict) and d.get('state') == 'downloading':
            d['state'] = 'error'
            d['error'] = 'Interrupted by server restart'
            changed = True
    if changed:
        cfg['downloads'] = dl
        save_config(cfg)
    return dl


downloads: Dict[str, Any] = {}
runtime_state = {'active': None, 'pid': None}
# Monotonic deploy counter: bumped on every /api/start and /api/stop so background harness-sync threads can
# detect that their deploy was superseded (a stop happened mid-flight) and abort instead of writing stale configs.
_deploy_generation = 0


def next_deploy_generation() -> int:
    """Returns the new value of `_deploy_generation` after incrementing it."""
    global _deploy_generation
    with lock:
        _deploy_generation += 1
        return _deploy_generation


def _wait_engine_ready(proc_ref, deploy_gen: Optional[int] = None, timeout: float = 90.0) -> bool:
    """
    Bounded /health readiness wait for the engine started by this dashboard process.

    Aborts early when `_deploy_generation` moved (a newer start/stop superseded this deploy) or the child
    exited. `proc_ref=None` returns True immediately so unit tests that mock the launcher never block here.
    """
    if proc_ref is None:
        return True
    deadline = time.time() + timeout
    while time.time() < deadline:
        if deploy_gen is not None and _deploy_generation != deploy_gen:
            return False
        try:
            if proc_ref.poll() is not None:
                return False
        except Exception:
            return False
        for health_path in ('/health', '/api/health'):
            try:
                with urllib.request.urlopen(f'http://127.0.0.1:{PORT}{health_path}', timeout=2):
                    return True
            except Exception:
                continue
        time.sleep(0.5)
    return False


def _clear_llmcode_secrets_and_revert(context_tag: str, clear_dash_token: bool = False) -> None:
    """C2 stop contract: clear api_key/agent.env (and dash_token on shutdown) and revert global harness overrides (idempotent)."""
    try:
        revert_harness_configs(HOME)
    except Exception as exc:
        append_log(f'[{context_tag}] harness config revert failed: {exc}')
    clear_api_key()
    if clear_dash_token:
        try:
            if DASH_TOKEN_FILE.is_file():
                DASH_TOKEN_FILE.unlink(missing_ok=True)
        except Exception:
            pass


@asynccontextmanager
async def _lifespan(_app: FastAPI):
    global downloads, _poller_started, proc, log_handle
    sync_config()
    with downloads_lock:
        downloads = load_downloads()
    _poller_stop.clear()
    if not _poller_started:
        _poller_started = True
        threading.Thread(target=_status_poller, daemon=True, name='status-poller').start()

    # C1/P0-1: register this dashboard process in the per-role PID registry (ownership for stop paths).
    dash_host = os.environ.get('LLMCODE_DASH_HOST', '127.0.0.1') or '127.0.0.1'
    try:
        dash_port = int(os.environ.get('LLMCODE_DASH_PORT') or load_config().get('settings', {}).get('dash_port') or 7860)
    except Exception:
        dash_port = 7860
    register_role_pid('dash', os.getpid(), exe=sys.executable, port=dash_port, host=dash_host)

    # C2 stale startup recovery: a previous session died without cleanup - revert harness overrides and
    # drop credentials when the registry shows no live engine to serve them.
    try:
        state = load_harness_state()
        any_active = bool(state) and any(isinstance(v, dict) and v.get('active') for v in state.values())
        if any_active and not role_running('engine'):
            append_log('[startup] Stale harness overrides detected with no live engine; reverting configs and clearing secrets.')
            _clear_llmcode_secrets_and_revert('startup-recovery')
    except Exception as exc:
        append_log(f'[startup] Stale-state recovery check failed: {exc}')

    try:
        yield
    finally:
        _poller_stop.set()
        with lock:
            stop_litellm_proxy()
            if proc is not None and proc.poll() is None:
                kill_process_tree(proc.pid)
                proc = None
            clear_role_pid('engine')
            runtime_state['active'] = None
            runtime_state['pid'] = None
            if log_handle is not None:
                try:
                    log_handle.close()
                except Exception:
                    pass
                log_handle = None
        # C2: dashboard shutdown always reverts global harness configs and clears secrets, even with 0 live PIDs.
        _clear_llmcode_secrets_and_revert('shutdown', clear_dash_token=True)
        clear_role_pid('dash')


app = FastAPI(title='llmCode', docs_url='/api/docs', openapi_url='/api/openapi.json', lifespan=_lifespan)

_LOOPBACK_HOSTS = {'127.0.0.1', 'localhost', '::1'}


def _is_loopback_bind() -> bool:
    return os.environ.get('LLMCODE_DASH_HOST', '127.0.0.1').strip().lower() in ('127.0.0.1', 'localhost', '::1', '')


@app.middleware('http')
async def security_guard_middleware(request: Request, call_next):
    """Enforces Host/Origin CSRF checks on loopback and Bearer/Header token auth on non-loopback binds."""
    path = request.url.path
    if path == '/api/health':
        return await call_next(request)

    is_loopback = _is_loopback_bind()
    if is_loopback:
        host_hdr = (request.headers.get('host') or '').strip().lower()
        hostname = host_hdr.split(']')[0].lstrip('[') if host_hdr.startswith('[') else host_hdr.split(':')[0]
        # P0-8: 'testserver' is only trusted for Starlette TestClient requests (client host 'testclient');
        # a remote peer must never spoof it to bypass the Host allow-list.
        allowed = set(_LOOPBACK_HOSTS)
        if request.client and request.client.host == 'testclient':
            allowed.add('testserver')
        if hostname and hostname not in allowed:
            return JSONResponse(status_code=403, content={'detail': 'Invalid Host header'})
        if path.startswith('/api/') and request.method.upper() not in ('GET', 'HEAD', 'OPTIONS'):
            for hdr_name in ('origin', 'referer'):
                hdr_val = request.headers.get(hdr_name)
                if hdr_val:
                    parsed = urllib.parse.urlparse(hdr_val)
                    if (parsed.hostname or '').lower() not in _LOOPBACK_HOSTS:
                        return JSONResponse(status_code=403, content={'detail': 'Cross-origin request blocked'})
    elif path.startswith('/api/'):
        expected = os.environ.get('LLMCODE_DASH_TOKEN') or DASH_TOKEN
        auth_hdr = request.headers.get('authorization') or ''
        tok = request.headers.get('x-llmcode-token') or (auth_hdr[7:].strip() if auth_hdr.lower().startswith('bearer ') else '')
        if not tok or not secrets.compare_digest(tok, expected):
            return JSONResponse(status_code=401, content={'detail': 'Dashboard session token required for non-loopback access'})

    return await call_next(request)


@app.get('/api/health')
def dash_health():
    """Unauthenticated liveness probe for CLI startup checks without exposing secrets."""
    return {'ok': True}


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    """Logs validation errors to llama-server.log and returns a clean human-readable message."""
    msgs = []
    for err in exc.errors():
        loc = '.'.join(str(x) for x in err.get('loc', []) if x != 'body')
        msg = err.get('msg', 'invalid value')
        inp = err.get('input', '')
        msgs.append(f"{loc}: {msg} (got {inp!r})")
    summary = '; '.join(msgs) or str(exc)
    append_log(f"[VALIDATION ERROR] {request.url.path} -> {summary}")
    return JSONResponse(status_code=422, content={'detail': summary, 'errors': exc.errors()})


@app.exception_handler(HTTPException)
async def http_exception_handler(request: Request, exc: HTTPException):
    """Logs HTTPExceptions to llama-server.log so UI Console Logs always record the failure reason."""
    append_log(f"[HTTP {exc.status_code}] {request.url.path} -> {exc.detail}")
    return JSONResponse(status_code=exc.status_code, content={'detail': exc.detail})


def save_downloads():
    """Persist downloads state into config/config.json."""
    try:
        cfg = load_config()
        cfg['downloads'] = downloads
        save_config(cfg)
    except Exception:
        pass


def load_settings():
    """Load persisted settings from config/config.json, automatically purging any legacy permanent api_key."""
    cfg = load_config()
    st = cfg.get('settings', {})
    if 'api_key' in st:
        st.pop('api_key', None)
        save_config(cfg)
    return st


_current_api_key: Optional[str] = None
_key_rotated_at: Optional[str] = None
_unsloth_log_offset: int = 0

UNSLOTH_API_KEY_RE = re.compile(r'\bsk-unsloth-[A-Za-z0-9_-]{8,}\b')


def set_active_api_key(key: str) -> str:
    """Persists an active session API key (rotated or engine-minted) into config/api_key and config/agent.env."""
    global _current_api_key, _key_rotated_at
    clean = (key or '').strip()
    if not clean:
        return ''
    write_secret(API_KEY_FILE, clean)
    agent_env_content = (
        f"OPENAI_API_KEY={clean}\n"
        f"OPENAI_API_BASE=http://127.0.0.1:{PORT}/v1\n"
        f"UNSLOTH_API_KEY={clean}\n"
        f"UNSLOTH_STUDIO_AUTH_TOKEN={clean}\n"
        f"OPENCODE_DISABLE_CLAUDE_CODE_SKILLS=1\n"
    )
    write_secret(AGENT_ENV_FILE, agent_env_content)
    _current_api_key = clean
    _key_rotated_at = datetime.now().isoformat(timespec='seconds')
    return clean


def rotate_api_key() -> str:
    """Generates a fresh random API key on each deploy and saves to restricted config/api_key and config/agent.env."""
    return set_active_api_key(f"sk-{secrets.token_urlsafe(32)}")


def discover_unsloth_studio_key(log_offset: int = 0, studio_dir: Optional[Path] = None) -> Optional[str]:
    """Extracts Unsloth Studio's minted `sk-unsloth-...` key from server log output or Studio's auth directory."""
    if LOG_FILE.is_file():
        try:
            with open(LOG_FILE, 'rb') as fh:
                if log_offset > 0:
                    fh.seek(log_offset)
                chunk = fh.read(512_000).decode('utf-8', errors='replace')
            matches = UNSLOTH_API_KEY_RE.findall(chunk)
            if matches:
                return matches[-1]
        except Exception:
            pass

    auth_dirs: List[Path] = []
    if studio_dir is not None:
        auth_dirs.append(Path(studio_dir) / 'auth')
    else:
        auth_dirs.append(get_unsloth_studio_dir() / 'auth')
    home_auth = Path.home() / '.unsloth' / 'studio' / 'auth'
    if home_auth not in auth_dirs:
        auth_dirs.append(home_auth)

    candidates: List[tuple[int, float, Path]] = []
    for ad in auth_dirs:
        if ad.is_dir():
            try:
                for p in ad.iterdir():
                    if not p.is_file():
                        continue
                    # Skip internal llama-server key files; prioritize Studio's .cli_api_key_* files.
                    if p.name.startswith('llama_api_key'):
                        continue
                    prio = 1 if p.name.startswith('.cli_api_key') else 0
                    candidates.append((prio, p.stat().st_mtime, p))
            except Exception:
                pass
    for _prio, _mtime, p in sorted(candidates, key=lambda x: (x[0], x[1]), reverse=True):
        try:
            text = p.read_text(encoding='utf-8', errors='replace')
            matches = UNSLOTH_API_KEY_RE.findall(text)
            if matches:
                return matches[-1]
        except Exception:
            pass
    return None


def _try_sync_unsloth_api_key() -> Optional[str]:
    """Captures Unsloth Studio's minted API key if available and writes it to config/api_key + config/agent.env."""
    existing = get_current_api_key()
    if existing:
        return existing
    found = discover_unsloth_studio_key(_unsloth_log_offset, get_unsloth_studio_dir())
    if found:
        return set_active_api_key(found)
    return None


def get_current_api_key() -> Optional[str]:
    """Retrieves active API key from memory or config/api_key."""
    global _current_api_key
    if _current_api_key:
        return _current_api_key
    if API_KEY_FILE.is_file():
        try:
            k = API_KEY_FILE.read_text(encoding='utf-8').strip()
            if k:
                _current_api_key = k
                return k
        except Exception:
            pass
    return None


def clear_api_key() -> None:
    """Removes active API key and deletes credentials from disk."""
    global _current_api_key, _key_rotated_at
    _current_api_key = None
    _key_rotated_at = None
    for f in (API_KEY_FILE, AGENT_ENV_FILE):
        if f.is_file():
            try:
                f.unlink(missing_ok=True)
            except Exception:
                pass


def get_or_create_api_key() -> str:
    """Backward-compatible wrapper returning current active API key, generating one if not yet initialized."""
    key = get_current_api_key()
    if not key:
        key = rotate_api_key()
    return key


def mask_command_args(args: list) -> list:
    """Masks sensitive credential values in logged CLI commands so secrets never leak into logs."""
    masked = []
    skip_next = False
    for a in args:
        if skip_next:
            masked.append('***')
            skip_next = False
            continue
        masked.append(a)
        if a in ('--api-key', '--password', '--api-key-file'):
            skip_next = True
    return masked



def save_settings(data):
    """Persist settings into config/config.json."""
    cfg = load_config()
    cfg.setdefault('settings', {}).update(data)
    save_config(cfg)


def append_log(message: str):
    """Writes a timestamped diagnostic event to LOG_FILE so UI console logs always show activity and errors."""
    try:
        LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
        with open(LOG_FILE, 'a', encoding='utf-8') as f:
            f.write(f"[{datetime.now().isoformat(timespec='seconds')}] {message}\n")
    except Exception:
        pass


class Deploy(BaseModel):
    path: str
    backend: str = Field(default='llama.cpp', pattern=r'^(llama\.cpp|unsloth|strata|basalt|mlx)$')
    alias: str = Field(default='llamacpp', pattern=r'^[a-zA-Z0-9_.-]{1,90}$')
    layers: int = Field(default=8, ge=0, le=999)
    context: int = Field(default=8192, ge=512, le=1048576)
    parallel: int = Field(default=1, ge=1, le=32)
    threads: int = Field(default=4, ge=1, le=256)
    threads_batch: int = Field(default=6, ge=1, le=256)
    batch: int = Field(default=2048, ge=32, le=65536)
    ubatch: int = Field(default=256, ge=32, le=16384)
    reasoning: bool = True
    flash_attn: str = Field(default='on', pattern='^(on|off)$')
    kv_cache: str = Field(default='q8_0', pattern='^(f16|q8_0|q4_0)$')
    context_extend: str = Field(default='none', pattern=r'^(none|linear_2x|yarn_2x|yarn_4x|yarn_8x)$')
    rag_enabled: bool = False
    temp: float = Field(default=0.2, ge=0.0, le=2.0)
    top_p: float = Field(default=0.95, ge=0.0, le=1.0)
    top_k: int = Field(default=40, ge=0, le=500)
    min_p: float = Field(default=0.05, ge=0.0, le=1.0)
    repeat_penalty: float = Field(default=1.05, ge=0.0, le=3.0)
    main_gpu: int = Field(default=0, ge=0, le=16)
    split_mode: str = Field(default='layer', pattern='^(none|layer|row)$')
    lan_access: bool = False
    mtp_mode: str = Field(default='auto', pattern=r'^(auto|on|off|draft-mtp|draft-dspark|draft-dflash|draft-dflash2)$')
    spec_draft_n_max: int = Field(default=16, ge=1, le=64)
    spec_draft_p_min: float = Field(default=0.75, ge=0.0, le=1.0)
    mmproj_mode: str = Field(default='auto', pattern=r'^(auto|off)$')
    ple_mode: str = Field(default='auto', pattern=r'^(auto|off)$')
    lazy_mode: str = Field(default='auto', pattern=r'^(auto|on|off)$')
    mlx_max_tokens: int = Field(default=4096, ge=1, le=1048576)
    mlx_draft_model: str = ''
    mlx_trust_remote_code: bool = False
    unsloth_load_in_4bit: bool = True
    unsloth_dtype: str = Field(default='auto', pattern=r'^(auto|bfloat16|float16)$')
    unsloth_max_tokens: int = Field(default=4096, ge=1, le=1048576)
    unsloth_trust_remote_code: bool = False
    basalt_ple_io: str = Field(default='auto', pattern=r'^(auto|ram|gpu)$')
    mlx_draft_model: str = ''
    mlx_trust_remote_code: bool = False
    unsloth_load_in_4bit: bool = True
    unsloth_dtype: str = Field(default='auto', pattern=r'^(auto|bfloat16|float16)$')
    unsloth_max_tokens: int = Field(default=4096, ge=1, le=1048576)
    unsloth_trust_remote_code: bool = False
    basalt_ple_io: str = Field(default='auto', pattern=r'^(auto|ram|gpu)$')
    custom_flags: str = ''


class BasaltConvertRequest(BaseModel):
    gguf_path: str
    mmproj_path: str = ''
    mtp_path: str = ''
    out_name: str = ''
    name: str = ''


class Download(BaseModel):
    repo: str
    filename: str = ''
    format: str = Field(default='gguf', pattern=r'^(gguf|mlx|strata|basalt)$')


class RAGIndexRequest(BaseModel):
    project_dir: str = ''


class RAGQueryRequest(BaseModel):
    project_dir: str = ''
    query: str = ''
    top_k: int = Field(default=6, ge=1, le=30)


class HarnessLaunch(BaseModel):
    harness: str = Field(default='opencode', pattern=r'^(opencode|claude|codex)$')
    project_dir: str
    model_path: str = ''
    backend: str = Field(default='llama.cpp', pattern=r'^(llama\.cpp|unsloth|strata|basalt|mlx)$')
    alias: str = Field(default='llamacpp', pattern=r'^[a-zA-Z0-9_.-]{1,90}$')
    layers: int = Field(default=8, ge=0, le=999)
    context: int = Field(default=8192, ge=512, le=1048576)
    parallel: int = Field(default=1, ge=1, le=32)
    threads: int = Field(default=4, ge=1, le=256)
    threads_batch: int = Field(default=6, ge=1, le=256)
    batch: int = Field(default=2048, ge=32, le=65536)
    ubatch: int = Field(default=256, ge=32, le=16384)
    reasoning: bool = True
    flash_attn: str = Field(default='on', pattern='^(on|off)$')
    kv_cache: str = Field(default='q8_0', pattern='^(f16|q8_0|q4_0)$')
    context_extend: str = Field(default='none', pattern=r'^(none|linear_2x|yarn_2x|yarn_4x|yarn_8x)$')
    rag_enabled: bool = False
    temp: float = Field(default=0.2, ge=0.0, le=2.0)
    top_p: float = Field(default=0.95, ge=0.0, le=1.0)
    top_k: int = Field(default=40, ge=0, le=500)
    min_p: float = Field(default=0.05, ge=0.0, le=1.0)
    repeat_penalty: float = Field(default=1.05, ge=0.0, le=3.0)
    main_gpu: int = Field(default=0, ge=0, le=16)
    split_mode: str = Field(default='layer', pattern='^(none|layer|row)$')
    lan_access: bool = False
    mtp_mode: str = Field(default='auto', pattern=r'^(auto|on|off|draft-mtp|draft-dspark|draft-dflash|draft-dflash2)$')
    spec_draft_n_max: int = Field(default=16, ge=1, le=64)
    spec_draft_p_min: float = Field(default=0.75, ge=0.0, le=1.0)
    mmproj_mode: str = Field(default='auto', pattern=r'^(auto|off)$')
    ple_mode: str = Field(default='auto', pattern=r'^(auto|off)$')
    lazy_mode: str = Field(default='auto', pattern=r'^(auto|on|off)$')
    mlx_max_tokens: int = Field(default=4096, ge=1, le=1048576)
    mlx_draft_model: str = ''
    mlx_trust_remote_code: bool = False
    unsloth_load_in_4bit: bool = True
    unsloth_dtype: str = Field(default='auto', pattern=r'^(auto|bfloat16|float16)$')
    unsloth_max_tokens: int = Field(default=4096, ge=1, le=1048576)
    unsloth_trust_remote_code: bool = False
    basalt_ple_io: str = Field(default='auto', pattern=r'^(auto|ram|gpu)$')
    custom_flags: str = ''
    restore_history: bool = False
    session_id: str = Field(default='', pattern=r'^[a-zA-Z0-9_-]{0,128}$')


class BasaltConvertRequest(BaseModel):
    gguf_path: str
    mmproj_path: str = ''
    mtp_path: str = ''
    out_name: str = ''
    name: str = ''


class OpenCodeLaunch(HarnessLaunch):
    pass


class SequenceTaskItem(BaseModel):
    id: str = ''
    prompt: str
    system: str = ''
    max_tokens: int = Field(default=1024, ge=1, le=32768)
    temp: Optional[float] = Field(default=None, ge=0.0, le=2.0)


class SequenceRunRequest(BaseModel):
    items: List[SequenceTaskItem] = Field(..., min_length=1, max_length=64)
    max_concurrency: int = Field(default=0, ge=0, le=32)
    join_policy: str = Field(default='all_required', pattern=r'^(all_required|best_effort)$')
    timeout_sec: int = Field(default=300, ge=5, le=3600)


HF_REPO_RE = re.compile(r'^[a-zA-Z0-9][a-zA-Z0-9_.-]*/[a-zA-Z0-9][a-zA-Z0-9_.-]*$')
HF_GGUF_REF_RE = re.compile(r'^[a-zA-Z0-9][a-zA-Z0-9_.-]*/[a-zA-Z0-9][a-zA-Z0-9_.-]*(?::[a-zA-Z0-9_.-]+)?$')


def is_valid_hf_repo(repo: str) -> bool:
    """Validates Hugging Face org/repo identifiers while blocking path traversal segments."""
    raw = (repo or '').strip()
    if not HF_REPO_RE.fullmatch(raw):
        return False
    org, name = raw.split('/', 1)
    return '..' not in org and '..' not in name and org not in ('.', '..') and name not in ('.', '..')


def is_valid_hf_gguf_ref(ref: str) -> bool:
    """Validates Hugging Face GGUF refs (`org/repo` or `org/repo:QUANT`) while blocking traversal segments."""
    raw = (ref or '').strip()
    if not HF_GGUF_REF_RE.fullmatch(raw):
        return False
    repo_part = raw.split(':', 1)[0]
    if ':' in raw:
        quant_part = raw.split(':', 1)[1]
        if '..' in quant_part or quant_part in ('.', '..'):
            return False
    return is_valid_hf_repo(repo_part)


def is_hf_model_dir(d: Path) -> bool:
    """Returns True when directory holds an HF/MLX safetensors model (config.json + *.safetensors)."""
    if not d.is_dir() or not (d / 'config.json').is_file():
        return False
    return any(d.glob('*.safetensors'))


def get_hf_dir_metadata(d: Path) -> Dict[str, Any]:
    """Reads config.json and safetensors weight sizes from an HF/MLX model directory."""
    meta: Dict[str, Any] = {
        'architecture': '',
        'context_length': 0,
        'quantization_bits': 0,
        'block_count': 0,
        'head_count_kv': 0,
        'size_bytes': 0,
        'size_gb': 0.0,
    }
    try:
        total_bytes = sum(f.stat().st_size for f in d.glob('*.safetensors') if f.is_file())
        meta['size_bytes'] = total_bytes
        meta['size_gb'] = round(total_bytes / 1e9, 2)
    except Exception:
        pass
    try:
        cfg = json.loads((d / 'config.json').read_text(encoding='utf-8'))
        if isinstance(cfg, dict):
            text_cfg = cfg.get('text_config') if isinstance(cfg.get('text_config'), dict) else {}
            meta['architecture'] = str(cfg.get('model_type') or text_cfg.get('model_type') or '')
            meta['context_length'] = int(
                cfg.get('max_position_embeddings')
                or text_cfg.get('max_position_embeddings')
                or 0
            )
            meta['block_count'] = int(
                cfg.get('num_hidden_layers')
                or text_cfg.get('num_hidden_layers')
                or 0
            )
            meta['head_count_kv'] = int(
                cfg.get('num_key_value_heads')
                or text_cfg.get('num_key_value_heads')
                or cfg.get('num_attention_heads')
                or text_cfg.get('num_attention_heads')
                or 0
            )
            q = cfg.get('quantization') or cfg.get('quantization_config') or {}
            if isinstance(q, dict) and q.get('bits'):
                meta['quantization_bits'] = int(q['bits'])
    except Exception:
        pass
    return meta


def is_strata_sidecar_name(name: str) -> bool:
    """Returns True for Strata vision/MTP sidecar packs that cannot run as standalone primary models."""
    low = (name or '').lower()
    if not low.endswith('.strata'):
        return False
    return bool(re.search(r'(?:^|[-_.])(vision|mtp)(?:[-_.]|$)', low[:-7]))


def safe_model_path(path, backend: str = 'llama.cpp'):
    """Validates a GGUF file, .basalt pack, HF GGUF ref (Unsloth Studio), or HF safetensors dir / repo ID (MLX)."""
    raw = str(path or '').strip()
    if backend == 'mlx':
        if is_valid_hf_repo(raw) and not Path(raw).is_absolute():
            # Allow HF repo ID passthrough unless it points to an existing local dir inside MODEL_DIR
            local_cand = (MODEL_DIR / raw).resolve()
            if local_cand.is_relative_to(MODEL_DIR) and is_hf_model_dir(local_cand):
                return local_cand
            return raw
        p = Path(raw).expanduser().resolve()
        if not p.is_relative_to(MODEL_DIR) or not is_hf_model_dir(p):
            raise HTTPException(
                400,
                'Choose an existing mlx model directory (config.json + *.safetensors) under models/ or a valid Hugging Face repo ID (org/repo)',
            )
        return p
    if backend == 'unsloth':
        if is_valid_hf_gguf_ref(raw) and not Path(raw).is_absolute():
            return raw
        p = Path(raw).expanduser().resolve()
        if not p.is_relative_to(MODEL_DIR) or not p.is_file() or p.suffix.lower() != '.gguf':
            raise HTTPException(
                400,
                'Choose an existing GGUF under models/ or a valid Hugging Face GGUF ref (org/repo or org/repo:QUANT)',
            )
        low_name = p.name.lower()
        if 'mmproj' in low_name or is_dflash_sidecar_name(p.name) or is_ple_sidecar_name(p.name) or is_mtp_sidecar_name(p.name):
            raise HTTPException(400, f'Selected file is a sidecar, not a runnable model: {p.name}')
        split_info = split_gguf_info(p.name)
        if split_info and int(split_info[1]) > 1:
            raise HTTPException(400, f'Select shard 1 of split GGUF instead of secondary shard: {p.name}')
        return p
    if backend == 'basalt':
        p = Path(raw).expanduser().resolve()
        if not p.is_relative_to(MODEL_DIR) or not p.exists() or p.suffix.lower() != '.basalt':
            raise HTTPException(400, 'Choose an existing .basalt model pack from the configured model directory')
        return p
    if backend == 'strata':
        p = Path(raw).expanduser().resolve()
        if not p.is_relative_to(MODEL_DIR) or not p.exists():
            raise HTTPException(400, 'Choose an existing .strata pack or .gguf model from the configured model directory')
        ext = p.suffix.lower()
        if ext == '.strata':
            if is_strata_sidecar_name(p.name):
                raise HTTPException(400, f'Selected file is a Strata sidecar, not a runnable model: {p.name}')
            return p
        if ext != '.gguf' or not p.is_file():
            raise HTTPException(400, 'Choose an existing .strata pack or .gguf model from the configured model directory')
        low_name = p.name.lower()
        if 'mmproj' in low_name or low_name.startswith('dspark-') or is_ple_sidecar_name(p.name) or is_mtp_sidecar_name(p.name):
            raise HTTPException(400, f'Selected file is a sidecar, not a runnable model: {p.name}')
        split_info = split_gguf_info(p.name)
        if split_info and int(split_info[1]) > 1:
            raise HTTPException(400, f'Select shard 1 of split GGUF instead of secondary shard: {p.name}')
        return p
    p = Path(raw).expanduser().resolve()
    if not p.is_relative_to(MODEL_DIR) or not p.is_file() or p.suffix.lower() != '.gguf':
        raise HTTPException(400, 'Choose an existing GGUF from the configured model directory')
    low_name = p.name.lower()
    if 'mmproj' in low_name or is_dflash_sidecar_name(p.name) or is_ple_sidecar_name(p.name) or is_mtp_sidecar_name(p.name):
        raise HTTPException(400, f'Selected file is a sidecar, not a runnable model: {p.name}')
    split_info = split_gguf_info(p.name)
    if split_info and int(split_info[1]) > 1:
        raise HTTPException(400, f'Select shard 1 of split GGUF instead of secondary shard: {p.name}')
    return p


def alive():
    global proc
    return bool(proc is not None and proc.poll() is None)


def http_json(url, timeout=8):
    with urllib.request.urlopen(urllib.request.Request(url, headers={'User-Agent': 'LocalLLM-Control-Center/0.1'}), timeout=timeout, context=get_ssl_context()) as r:
        return json.loads(r.read(3_000_000))


def server_health():
    curr_key = get_current_api_key()
    headers = {'Authorization': f'Bearer {curr_key}'} if curr_key else {}
    for path in ('/health', '/api/health', '/v1/models'):
        try:
            with urllib.request.urlopen(urllib.request.Request(f'http://127.0.0.1:{PORT}{path}', headers=headers), timeout=2) as r:
                return json.loads(r.read(3_000_000))
        except Exception:
            continue
    return None


def system_status():
    global harness_procs, opencode_proc
    gpu = {'available': False}
    try:
        if sys.platform == 'darwin':
            res = subprocess.run(['system_profiler', 'SPDisplaysDataType'], capture_output=True, text=True, timeout=4)
            if res.returncode == 0:
                m = re.search(r'Chipset Model:\s*(.+)', res.stdout)
                name = m.group(1).strip() if m else 'Apple Metal GPU'
                gpu = {'available': True, 'name': name, 'total_mb': 0, 'used_mb': 0, 'util_pct': 0, 'temperature_c': 0}
        else:
            smi_bin = shutil.which('nvidia-smi')
            if not smi_bin and os.name == 'nt':
                for c in (
                    Path(os.environ.get('SystemRoot', r'C:\Windows')) / 'System32' / 'nvidia-smi.exe',
                    Path(os.environ.get('ProgramFiles', r'C:\Program Files')) / 'NVIDIA Corporation' / 'NVSMI' / 'nvidia-smi.exe',
                ):
                    if c.is_file():
                        smi_bin = str(c)
                        break
            if smi_bin:
                r = subprocess.run(
                    [smi_bin, '--query-gpu=name,memory.total,memory.used,utilization.gpu,temperature.gpu', '--format=csv,noheader,nounits'],
                    capture_output=True, text=True, timeout=4, **no_window_kwargs()
                )
                if r.returncode == 0 and r.stdout.strip():
                    v = [x.strip() for x in r.stdout.splitlines()[0].split(',')]
                    if len(v) >= 5:
                        def _safe_int(val: str) -> int:
                            m_i = re.search(r'(\d+)', val or '')
                            return int(m_i.group(1)) if m_i else 0
                        gpu = {
                            'available': True,
                            'name': v[0],
                            'total_mb': _safe_int(v[1]),
                            'used_mb': _safe_int(v[2]),
                            'util_pct': _safe_int(v[3]),
                            'temperature_c': _safe_int(v[4]),
                        }
    except Exception:
        pass
    if not gpu.get('available'):
        hw_gpu = load_hardware().get('gpu', {})
        if hw_gpu.get('available'):
            gpu = {
                'available': True,
                'name': hw_gpu.get('name', 'GPU'),
                'total_mb': int(hw_gpu.get('vram_mb', 0)),
                'used_mb': 0,
                'util_pct': 0,
                'temperature_c': 0,
            }

    mem = {}
    try:
        if os.name == 'nt':
            import ctypes
            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ('dwLength', ctypes.c_ulong),
                    ('dwMemoryLoad', ctypes.c_ulong),
                    ('ullTotalPhys', ctypes.c_ulonglong),
                    ('ullAvailPhys', ctypes.c_ulonglong),
                    ('ullTotalPageFile', ctypes.c_ulonglong),
                    ('ullAvailPageFile', ctypes.c_ulonglong),
                    ('ullTotalVirtual', ctypes.c_ulonglong),
                    ('ullAvailVirtual', ctypes.c_ulonglong),
                    ('sullAvailExtendedVirtual', ctypes.c_ulonglong),
                ]
            stat = MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                mem = {
                    'total_mb': int(stat.ullTotalPhys // (1024 * 1024)),
                    'available_mb': int(stat.ullAvailPhys // (1024 * 1024))
                }
        elif sys.platform == 'darwin':
            total_b = int(subprocess.check_output(['sysctl', '-n', 'hw.memsize'], text=True, timeout=2).strip())
            vm_out = subprocess.check_output(['vm_stat'], text=True, timeout=2)
            page_size = 4096
            try:
                page_size = int(os.sysconf('SC_PAGE_SIZE'))
            except Exception:
                pm = re.search(r'page size of (\d+) bytes', vm_out)
                if pm:
                    page_size = int(pm.group(1))
            free_pages = 0
            for line in vm_out.splitlines():
                if 'Pages free' in line or 'Pages inactive' in line or 'Pages speculative' in line:
                    m = re.search(r':\s*(\d+)', line)
                    if m:
                        free_pages += int(m.group(1))
            mem = {
                'total_mb': total_b // (1024 * 1024),
                'available_mb': (free_pages * page_size) // (1024 * 1024),
            }
        else:
            rows = {}
            for line in Path('/proc/meminfo').read_text().splitlines():
                k, _, v = line.partition(':')
                rows[k] = int(v.strip().split()[0])
            mem = {'total_mb': rows['MemTotal'] // 1024, 'available_mb': rows['MemAvailable'] // 1024}
    except Exception:
        pass

    server_bin = get_llama_server_binary()
    total_active_sessions = 0
    for hid, procs in harness_procs.items():
        legacy = opencode_proc if hid == 'opencode' else None
        alive_procs = _prune_agent_procs(procs, legacy)
        harness_procs[hid] = alive_procs
        total_active_sessions += len(alive_procs)
    return {
        'gpu': gpu,
        'ram': mem,
        'binary': str(server_bin),
        'binary_exists': server_bin.is_file(),
        'model_dir': str(MODEL_DIR),
        'model_dir_exists': MODEL_DIR.is_dir(),
        'config_file': str(CONFIG_FILE),
        'server_port': PORT,
        'api_key': get_current_api_key(),
        'key_rotated_at': _key_rotated_at,
        'agents_running': total_active_sessions > 0,
        'agent_session_count': total_active_sessions,
        'platform': sys.platform,
    }


@app.get('/', response_class=HTMLResponse)
def index():
    return (ROOT / 'static' / 'index.html').read_text(encoding='utf-8')


_status_cache = {'health': None, 'system': {'gpu': {'available': False}, 'ram': {}}}
_status_cache_lock = threading.Lock()
_diagnosed_crashed_pid: Optional[int] = None


def diagnose_engine_crash_log(log_path: Path, tail_bytes: int = 8192) -> Optional[str]:
    """Inspects the tail of llama-server.log for CUDA/Blackwell crash signatures and returns an actionable hint."""
    try:
        if not log_path.is_file():
            return None
        size = log_path.stat().st_size
        with open(log_path, 'rb') as f:
            if size > tail_bytes:
                f.seek(-tail_bytes, os.SEEK_END)
            tail = f.read().decode('utf-8', errors='replace')
    except Exception:
        return None
    if 'CUDA error: unknown error' in tail or 'ggml_backend_cuda_buffer_set_tensor' in tail:
        return (
            "CUDA unknown error detected (often Windows WDDM TDR reset / nvlddmkm Event 14/153 or Blackwell sm_120 graph hang). "
            "Check Event Viewer -> System (nvlddmkm), ensure TdrDelay >= 30s, keep GGML_CUDA_DISABLE_GRAPHS=1, and reduce -b (e.g. <= 1024) or context."
        )
    if 'CUDA error:' in tail or 'ggml-cuda.cu' in tail:
        return "CUDA kernel/memory error detected in llama-server.log; try lowering context/batch (-b) or disabling CUDA graphs (GGML_CUDA_DISABLE_GRAPHS=1)."
    return None


def _check_unexpected_engine_crash() -> None:
    """Logs a single diagnostic hint when the managed engine process exits with a non-zero return code."""
    global _diagnosed_crashed_pid
    with lock:
        p = proc
        if p is None:
            return
        rc = p.poll()
        if rc is None or rc == 0 or _diagnosed_crashed_pid == p.pid:
            return
        _diagnosed_crashed_pid = p.pid
    hint = diagnose_engine_crash_log(LOG_FILE)
    if hint:
        append_log(f"[DIAG] Engine PID {p.pid} exited (code={rc}): {hint}")
    else:
        append_log(f"[DIAG] Engine PID {p.pid} exited unexpectedly (code={rc}).")


def _status_poller(interval=3.0):
    """Refreshes slow probes off the request path so /api/status never blocks on llama-server or nvidia-smi."""
    while not _poller_stop.is_set():
        try:
            _check_unexpected_engine_crash()
            health = server_health()
            system = system_status()
            with _status_cache_lock:
                _status_cache['health'] = health
                _status_cache['system'] = system
        except Exception:
            pass
        _poller_stop.wait(interval)


@app.get('/api/status')
def status():
    with lock:
        running = alive()
        managed_pid = proc.pid if running else None
        active = runtime_state.get('active') if running else None
    if running and active and active.get('backend') == 'unsloth' and not get_current_api_key():
        _try_sync_unsloth_api_key()
    with _status_cache_lock:
        health = _status_cache['health']
        system = dict(_status_cache['system'])
    system['api_key'] = get_current_api_key()
    system['key_rotated_at'] = _key_rotated_at
    return {
        'managed_running': running,
        'managed_pid': managed_pid,
        'active': active,
        'health': health,
        'apple_silicon': is_apple_silicon(),
        'mlx_ready': bool(is_apple_silicon() and get_mlx_python().is_file()),
        'unsloth_supported': is_unsloth_supported(),
        'unsloth_ready': get_unsloth_cli().is_file(),
        'strata_ready': bool(get_strata_server_script().is_file() and get_strata_binary().is_file()),
        'basalt_supported': is_basalt_supported(),
        'basalt_ready': get_basalt_binary().is_file(),
        'proxy': proxy_status(),
        **system,
    }


@app.get('/api/hardware')
def hardware():
    """Returns scanned hardware profile and build/runtime recommendations from config/hardware.json."""
    return load_hardware()


_gguf_meta_cache: Dict[str, Tuple[float, Dict[str, Any]]] = {}


def find_sibling_mmproj(model_path: Path) -> Optional[Dict[str, Any]]:
    """Locates a sibling mmproj*.gguf file in the same directory as `model_path`."""
    try:
        parent = Path(model_path).resolve().parent
        if not parent.is_dir():
            return None
        for cand in sorted(parent.glob('*.gguf')):
            if cand.is_file() and 'mmproj' in cand.name.lower() and cand.resolve() != Path(model_path).resolve():
                st = cand.stat()
                return {
                    'path': str(cand),
                    'name': cand.name,
                    'size_gb': round(st.st_size / 1e9, 2),
                    'size_bytes': st.st_size,
                }
    except Exception:
        pass
    return None


def find_sibling_dspark(model_path: Path) -> Optional[Dict[str, Any]]:
    """Locates a sibling dspark-*.gguf or dflash-*.gguf draft sidecar in the same directory as `model_path`."""
    return find_sibling_dflash_draft(model_path)


def is_ple_sidecar_name(name: str) -> bool:
    """Returns True if filename matches a standalone Engram/PLE sidecar (.gguf or .gguf_file)."""
    low = name.lower()
    if not (low.endswith('.gguf') or low.endswith('.gguf_file')):
        return False
    return 'engram' in low or low.startswith('ple-') or '-ple-' in low or '-ple.' in low


def find_sibling_ple(model_path: Path) -> Optional[Dict[str, Any]]:
    """Locates a sibling Engram/PLE sidecar (.gguf or .gguf_file) in the same directory as `model_path`."""
    try:
        parent = Path(model_path).resolve().parent
        if not parent.is_dir():
            return None
        resolved = Path(model_path).resolve()
        candidates = sorted(
            list(parent.glob('*.gguf')) + list(parent.glob('*.gguf_file')),
            key=lambda c: c.name.lower(),
        )
        for cand in candidates:
            if cand.is_file() and is_ple_sidecar_name(cand.name) and cand.resolve() != resolved:
                st = cand.stat()
                return {
                    'path': str(cand),
                    'name': cand.name,
                    'size_gb': round(st.st_size / 1e9, 2),
                    'size_bytes': st.st_size,
                }
    except Exception:
        pass
    return None


def get_gguf_metadata(model_path: Path) -> Dict[str, Any]:
    """
    Extracts architecture, native context_length, nextn_predict_layers (MTP), block_count,
    and attention dimensions from GGUF binary header without loading weights into RAM.
    """
    default_meta: Dict[str, Any] = {
        'architecture': '',
        'context_length': 0,
        'nextn_predict_layers': 0,
        'block_count': 0,
        'head_count_kv': 0,
        'key_length': 128,
        'value_length': 128,
        'full_attention_interval': 0,
        'sliding_window': 0,
        'full_attention_layers': 0,
        'swa_layers': 0,
        'loop_count': 0,
        'sibling_mmproj': None,
        'sibling_dspark': None,
        'sibling_ple': None,
    }
    try:
        p = Path(model_path).resolve()
        if not p.is_file() or p.stat().st_size < 32:
            return default_meta
        mtime = p.stat().st_mtime
        cache_key = str(p)
        cached = _gguf_meta_cache.get(cache_key)
        if cached and cached[0] == mtime:
            res = dict(cached[1])
            res['sibling_mmproj'] = find_sibling_mmproj(p)
            res['sibling_dspark'] = find_sibling_dspark(p)
            res['sibling_ple'] = find_sibling_ple(p)
            return res

        raw_kv: Dict[str, Any] = {}
        with open(p, 'rb') as f:
            if f.read(4) != b'GGUF':
                return default_meta
            version = struct.unpack('<I', f.read(4))[0]
            if version not in (2, 3):
                return default_meta
            _tensor_count = struct.unpack('<Q', f.read(8))[0]
            kv_count = struct.unpack('<Q', f.read(8))[0]
            scalar_sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
            for _ in range(min(kv_count, 1024)):
                klen_bytes = f.read(8)
                if len(klen_bytes) < 8:
                    break
                klen = struct.unpack('<Q', klen_bytes)[0]
                if klen > 1024:
                    break
                key = f.read(klen).decode('utf-8', errors='ignore')
                vtype_bytes = f.read(4)
                if len(vtype_bytes) < 4:
                    break
                vtype = struct.unpack('<I', vtype_bytes)[0]
                if vtype in (4, 5):
                    val_b = f.read(4)
                    if len(val_b) < 4:
                        break
                    raw_kv[key] = struct.unpack('<I' if vtype == 4 else '<i', val_b)[0]
                elif vtype in (10, 11):
                    val_b = f.read(8)
                    if len(val_b) < 8:
                        break
                    raw_kv[key] = struct.unpack('<Q' if vtype == 10 else '<q', val_b)[0]
                elif vtype == 8:
                    slen_b = f.read(8)
                    if len(slen_b) < 8:
                        break
                    slen = struct.unpack('<Q', slen_b)[0]
                    if key == 'general.architecture' and slen <= 256:
                        raw_kv[key] = f.read(slen).decode('utf-8', errors='ignore')
                    else:
                        f.seek(slen, os.SEEK_CUR)
                elif vtype in scalar_sizes:
                    f.seek(scalar_sizes[vtype], os.SEEK_CUR)
                elif vtype == 9:
                    atype_b = f.read(4)
                    alen_b = f.read(8)
                    if len(atype_b) < 4 or len(alen_b) < 8:
                        break
                    atype = struct.unpack('<I', atype_b)[0]
                    alen = struct.unpack('<Q', alen_b)[0]
                    sz = scalar_sizes.get(atype)
                    if sz:
                        want_arr = (
                            alen <= 4096
                            and (
                                key.endswith('.attention.head_count_kv')
                                or key.endswith('.attention.sliding_window_pattern')
                            )
                        )
                        if want_arr and atype in (4, 5, 7, 10, 11):
                            arr_bytes = f.read(sz * alen)
                            if len(arr_bytes) < sz * alen:
                                break
                            fmt_map = {4: 'I', 5: 'i', 7: '?', 10: 'Q', 11: 'q'}
                            raw_kv[key] = list(struct.unpack(f'<{alen}{fmt_map[atype]}', arr_bytes))
                        else:
                            f.seek(sz * alen, os.SEEK_CUR)
                    elif atype == 8:
                        for _ in range(alen):
                            slen_b = f.read(8)
                            if len(slen_b) < 8:
                                break
                            slen = struct.unpack('<Q', slen_b)[0]
                            f.seek(slen, os.SEEK_CUR)
                    else:
                        break
                else:
                    break

        arch = str(raw_kv.get('general.architecture', '') or '')
        meta = dict(default_meta)
        meta['architecture'] = arch
        if arch:
            block_count = int(raw_kv.get(f'{arch}.block_count', 0) or 0)
            head_kv_raw = raw_kv.get(f'{arch}.attention.head_count_kv', 0)
            if isinstance(head_kv_raw, list):
                pos_heads = [int(h) for h in head_kv_raw if int(h) > 0]
                head_count_kv = int(round(sum(pos_heads) / len(pos_heads))) if pos_heads else 0
            else:
                head_count_kv = int(head_kv_raw or 0)

            full_attn_interval = int(raw_kv.get(f'{arch}.full_attention_interval', 0) or 0)
            sliding_window = int(raw_kv.get(f'{arch}.attention.sliding_window', 0) or 0)
            swa_pattern = raw_kv.get(f'{arch}.attention.sliding_window_pattern')
            loop_count = int(raw_kv.get(f'{arch}.loop.count', 0) or 0)
            loop_start = int(raw_kv.get(f'{arch}.loop.start', 0) or 0)
            loop_end = int(raw_kv.get(f'{arch}.loop.end', 0) or 0)
            valid_loop = loop_count > 1 and 0 <= loop_start < loop_end <= block_count

            full_attn_layers = 0
            swa_layers = 0
            if block_count > 0:
                if isinstance(swa_pattern, list) and len(swa_pattern) == block_count:
                    expanded = [bool(x) for x in swa_pattern]
                    if valid_loop:
                        expanded.extend(expanded[loop_start:loop_end] * (loop_count - 1))
                    swa_layers = sum(1 for is_swa in expanded if is_swa)
                    full_attn_layers = len(expanded) - swa_layers
                else:
                    effective_blocks = block_count + ((loop_count - 1) * (loop_end - loop_start) if valid_loop else 0)
                    if full_attn_interval > 0:
                        full_attn_layers = max(1, (effective_blocks + full_attn_interval - 1) // full_attn_interval)
                        swa_layers = max(0, effective_blocks - full_attn_layers) if sliding_window > 0 else 0
                    else:
                        full_attn_layers = effective_blocks

            meta['context_length'] = int(raw_kv.get(f'{arch}.context_length', 0) or 0)
            meta['nextn_predict_layers'] = int(raw_kv.get(f'{arch}.nextn_predict_layers', 0) or 0)
            meta['block_count'] = block_count
            meta['head_count_kv'] = head_count_kv
            meta['key_length'] = int(raw_kv.get(f'{arch}.attention.key_length', 128) or 128)
            meta['value_length'] = int(raw_kv.get(f'{arch}.attention.value_length', 128) or 128)
            meta['full_attention_interval'] = full_attn_interval
            meta['sliding_window'] = sliding_window
            meta['full_attention_layers'] = full_attn_layers
            meta['swa_layers'] = swa_layers
            meta['loop_count'] = loop_count
        _gguf_meta_cache[cache_key] = (mtime, dict(meta))
        meta['sibling_mmproj'] = find_sibling_mmproj(p)
        meta['sibling_dspark'] = find_sibling_dspark(p)
        meta['sibling_ple'] = find_sibling_ple(p)
        return meta
    except Exception:
        return default_meta


def get_gguf_architecture(model_path: Path) -> str:
    """Extracts general.architecture string from GGUF binary header."""
    return get_gguf_metadata(model_path).get('architecture', '')


_SPLIT_GGUF_RE = re.compile(r'^(?P<prefix>.+)-(?P<idx>\d{5})-of-(?P<total>\d{5})\.gguf$')


def split_gguf_info(name: str) -> Optional[Tuple[str, int, int]]:
    """Returns (prefix, idx, total) when `name` is one shard of a strictly-numbered split GGUF set."""
    m = _SPLIT_GGUF_RE.match(name or '')
    if not m:
        return None
    return m.group('prefix'), int(m.group('idx')), int(m.group('total'))


def is_mtp_sidecar_name(name: str) -> bool:
    """True for `mtp-*.gguf` MTP weight sidecars that are never standalone launch targets."""
    low = (name or '').lower()
    return low.startswith('mtp-') and low.endswith('.gguf')


@app.get('/api/models')
def models():
    found = []
    if MODEL_DIR.exists():
        # P0-5: per-parent-dir split-shard census grouped by (parent, prefix, total) so shard 1 sums only its own siblings.
        shard_census: Dict[Tuple[str, str, str], List[Dict[str, Any]]] = {}
        for p in sorted(MODEL_DIR.rglob('*.gguf')):
            try:
                if not p.is_file():
                    continue
            except Exception:
                continue
            info = split_gguf_info(p.name)
            if info and 1 <= int(info[1]) <= int(info[2]):
                shard_census.setdefault((str(p.parent), info[0], info[2]), []).append(
                    {'path': str(p), 'size_bytes': p.stat().st_size, 'idx': int(info[1])}
                )
        for p in sorted(MODEL_DIR.rglob('*.gguf')):
            if p.is_file():
                st = p.stat()
                is_mmproj = 'mmproj' in p.name.lower()
                is_dspark = is_dflash_sidecar_name(p.name)
                dflash_spec_type = detect_dflash_spec_type(p) if is_dspark else ''
                is_ple = is_ple_sidecar_name(p.name)
                split_info = None if (is_mmproj or is_dspark or is_ple) else split_gguf_info(p.name)
                is_split_shard = bool(split_info and 1 < int(split_info[1]) <= int(split_info[2]))
                is_mtp_sidecar = not (is_mmproj or is_dspark or is_ple or is_split_shard) and is_mtp_sidecar_name(p.name)
                size_bytes = st.st_size
                if split_info and int(split_info[1]) == 1:
                    siblings = shard_census.get((str(p.parent), split_info[0], split_info[2]), [])
                    summed = sum(s['size_bytes'] for s in siblings)
                    if summed > size_bytes:
                        size_bytes = summed
                meta = get_gguf_metadata(p) if not (is_mmproj or is_dspark or is_ple or is_split_shard or is_mtp_sidecar) else {}
                found.append({
                    'format': 'gguf',
                    'path': str(p),
                    'name': p.name,
                    'relative': p.relative_to(MODEL_DIR).as_posix(),
                    'size_gb': round(size_bytes / 1e9, 2),
                    'size_bytes': size_bytes,
                    'modified': datetime.fromtimestamp(st.st_mtime).isoformat(timespec='minutes'),
                    'mmproj': is_mmproj,
                    'dspark': is_dspark,
                    'dflash_spec_type': dflash_spec_type,
                    'ple': is_ple,
                    'split_shard': is_split_shard,
                    'mtp_sidecar': is_mtp_sidecar,
                    'architecture': meta.get('architecture', ''),
                    'context_length': meta.get('context_length', 0),
                    'nextn_predict_layers': meta.get('nextn_predict_layers', 0),
                    'block_count': meta.get('block_count', 0),
                    'head_count_kv': meta.get('head_count_kv', 0),
                    'key_length': meta.get('key_length', 128),
                    'value_length': meta.get('value_length', 128),
                    'full_attention_interval': meta.get('full_attention_interval', 0),
                    'sliding_window': meta.get('sliding_window', 0),
                    'full_attention_layers': meta.get('full_attention_layers', 0),
                    'swa_layers': meta.get('swa_layers', 0),
                    'loop_count': meta.get('loop_count', 0),
                    'sibling_mmproj': meta.get('sibling_mmproj'),
                    'sibling_dspark': meta.get('sibling_dspark'),
                    'sibling_ple': meta.get('sibling_ple'),
                })
            if len(found) >= 500:
                break
        # Discover local HF/MLX safetensors model directories (reusable by mlx-lm, vLLM, SGLang)
        seen_dirs: Set[Path] = set()
        for cfg_file in sorted(MODEL_DIR.rglob('config.json')):
            if len(found) >= 500:
                break
            d = cfg_file.parent
            if d in seen_dirs or any(part.startswith('.') for part in d.relative_to(MODEL_DIR).parts):
                continue
            if is_hf_model_dir(d):
                seen_dirs.add(d)
                st = cfg_file.stat()
                meta = get_hf_dir_metadata(d)
                found.append({
                    'format': 'mlx',
                    'path': str(d),
                    'name': d.name,
                    'relative': d.relative_to(MODEL_DIR).as_posix(),
                    'size_gb': meta['size_gb'],
                    'size_bytes': meta['size_bytes'],
                    'modified': datetime.fromtimestamp(st.st_mtime).isoformat(timespec='minutes'),
                    'mmproj': False,
                    'dspark': False,
                    'split_shard': False,
                    'mtp_sidecar': False,
                    'architecture': meta['architecture'],
                    'context_length': meta['context_length'],
                    'quantization_bits': meta['quantization_bits'],
                    'nextn_predict_layers': 0,
                    'block_count': meta['block_count'],
                    'head_count_kv': meta['head_count_kv'],
                    'key_length': 128,
                    'value_length': 128,
                    'full_attention_interval': 0,
                    'sliding_window': 0,
                    'full_attention_layers': 0,
                    'swa_layers': 0,
                    'loop_count': 0,
                    'sibling_mmproj': None,
                    'sibling_dspark': None,
                })
        # Discover converted or downloaded .basalt model packs (files or directories)
        for bp in sorted(MODEL_DIR.rglob('*.basalt')):
            if len(found) >= 500:
                break
            if any(part.startswith('.') for part in bp.relative_to(MODEL_DIR).parts):
                continue
            if bp.is_dir():
                size_bytes = sum(f.stat().st_size for f in bp.rglob('*') if f.is_file())
            elif bp.is_file():
                size_bytes = bp.stat().st_size
            else:
                continue
            st = bp.stat()
            found.append({
                'format': 'basalt',
                'path': str(bp),
                'name': bp.name,
                'relative': bp.relative_to(MODEL_DIR).as_posix(),
                'size_gb': round(size_bytes / 1e9, 2),
                'size_bytes': size_bytes,
                'modified': datetime.fromtimestamp(st.st_mtime).isoformat(timespec='minutes'),
                'mmproj': False,
                'dspark': False,
                'split_shard': False,
                'mtp_sidecar': False,
                'architecture': '',
                'context_length': 0,
                'nextn_predict_layers': 0,
                'block_count': 0,
                'head_count_kv': 0,
                'key_length': 128,
                'value_length': 128,
                'full_attention_interval': 0,
                'sliding_window': 0,
                'full_attention_layers': 0,
                'swa_layers': 0,
                'loop_count': 0,
                'sibling_mmproj': None,
                'sibling_dspark': None,
            })
        # Discover downloaded .strata model packs (files or directories)
        for sp in sorted(MODEL_DIR.rglob('*.strata')):
            if len(found) >= 500:
                break
            if any(part.startswith('.') for part in sp.relative_to(MODEL_DIR).parts):
                continue
            if sp.is_dir():
                size_bytes = sum(f.stat().st_size for f in sp.rglob('*') if f.is_file())
            elif sp.is_file():
                size_bytes = sp.stat().st_size
            else:
                continue
            st = sp.stat()
            low_sp = sp.name.lower()
            is_vision = bool(re.search(r'(?:^|[-_.])vision(?:[-_.]|$)', low_sp[:-7]))
            is_mtp = bool(re.search(r'(?:^|[-_.])mtp(?:[-_.]|$)', low_sp[:-7]))
            found.append({
                'format': 'strata',
                'path': str(sp),
                'name': sp.name,
                'relative': sp.relative_to(MODEL_DIR).as_posix(),
                'size_gb': round(size_bytes / 1e9, 2),
                'size_bytes': size_bytes,
                'modified': datetime.fromtimestamp(st.st_mtime).isoformat(timespec='minutes'),
                'mmproj': is_vision,
                'dspark': False,
                'split_shard': False,
                'mtp_sidecar': is_mtp,
                'architecture': '',
                'context_length': 0,
                'nextn_predict_layers': 0,
                'block_count': 0,
                'head_count_kv': 0,
                'key_length': 128,
                'value_length': 128,
                'full_attention_interval': 0,
                'sliding_window': 0,
                'full_attention_layers': 0,
                'swa_layers': 0,
                'loop_count': 0,
                'sibling_mmproj': None,
                'sibling_dspark': None,
            })
    return {'models': found, 'directory': str(MODEL_DIR)}


@app.post('/api/basalt/convert')
def basalt_convert(req: BasaltConvertRequest):
    """Converts a local GGUF (and optional mmproj/mtp sidecars) into a .basalt pack under MODEL_DIR."""
    convert_script = get_basalt_convert_script()
    if not convert_script.is_file():
        raise HTTPException(400, f'Basalt convert.py not found at {convert_script}. Build basalt first.')
    gguf_path = safe_model_path(req.gguf_path, backend='llama.cpp')
    out_raw = (req.out_name or '').strip()
    if not out_raw:
        stem = re.sub(r'-\d{5}-of-\d{5}$', '', gguf_path.stem)
        out_path = (gguf_path.parent / f'{stem}.basalt').resolve()
    else:
        cand = Path(out_raw)
        if cand.is_absolute() or '..' in cand.parts:
            raise HTTPException(400, 'out_name must be a relative name under models/')
        if not out_raw.lower().endswith('.basalt'):
            out_raw += '.basalt'
        out_path = (gguf_path.parent / out_raw).resolve()
    if not out_path.is_relative_to(MODEL_DIR):
        raise HTTPException(400, 'Output .basalt path escapes models/')

    cmd = [sys.executable, str(convert_script), '--gguf', str(gguf_path), '--out', str(out_path)]
    if req.mmproj_path.strip():
        mm_p = Path(req.mmproj_path).expanduser().resolve()
        if not mm_p.is_relative_to(MODEL_DIR) or not mm_p.is_file():
            raise HTTPException(400, 'Invalid mmproj_path under models/')
        cmd.extend(['--mmproj', str(mm_p)])
    else:
        cmd.append('--no-vision')
    if req.mtp_path.strip():
        mtp_p = Path(req.mtp_path).expanduser().resolve()
        if not mtp_p.is_relative_to(MODEL_DIR) or not mtp_p.is_file():
            raise HTTPException(400, 'Invalid mtp_path under models/')
        cmd.extend(['--mtp-source', str(mtp_p)])
    if req.name.strip():
        cmd.extend(['--name', req.name.strip()])

    res = subprocess.run(cmd, cwd=str(convert_script.parent), capture_output=True, text=True, timeout=1800, **no_window_kwargs())
    if res.returncode != 0:
        raise HTTPException(500, f'Basalt conversion failed: {(res.stderr or res.stdout)[-400:]}')
    return {'ok': True, 'out_path': str(out_path)}


def build_context_extension_flags(backend: str, preset: str, orig_ctx: int = 0) -> list:
    """
    Translates Context Extension preset ('none', 'linear_2x', 'yarn_2x', 'yarn_4x', 'yarn_8x')
    into backend-specific RoPE / YaRN CLI flags, including `--yarn-orig-ctx` when native context is known.
    """
    if not preset or preset == 'none':
        return []
    scale_map = {
        'linear_2x': ('linear', 2, '0.5'),
        'yarn_2x': ('yarn', 2, '0.5'),
        'yarn_4x': ('yarn', 4, '0.25'),
        'yarn_8x': ('yarn', 8, '0.125'),
    }
    if preset not in scale_map:
        return []
    stype, factor, inv_scale = scale_map[preset]

    if backend == 'llama.cpp':
        flags = ['--rope-scaling', stype, '--rope-scale', str(factor)]
        if stype == 'yarn':
            flags.extend(['--yarn-ext-factor', '-1.0'])
            if orig_ctx > 0:
                flags.extend(['--yarn-orig-ctx', str(orig_ctx)])
        return flags
    return []


def launch_backend_process(backend, path, params):
    """Launch llama.cpp, unsloth, strata, basalt, or mlx on port PORT with standard alias and PID registration."""
    global proc, log_handle, _unsloth_log_offset
    sync_config()
    server_bin = get_llama_server_binary()
    unsloth_cli = get_unsloth_cli()
    strata_bin = get_strata_binary()
    strata_srv = get_strata_server_script()
    basalt_bin = get_basalt_binary()
    mlx_py = get_mlx_python()

    # Standardize alias to llamacpp / unsloth / strata / basalt / mlx unless user explicitly customized it
    std_alias = get_standard_alias(backend)
    if not getattr(params, 'alias', '') or params.alias in ('local-qwen', 'llamacpp', 'unsloth', 'strata', 'basalt', 'mlx', 'koboldcpp', 'ollama'):
        params.alias = std_alias

    parallel_slots = max(1, int(getattr(params, 'parallel', 1) or 1))
    per_slot_ctx = int(getattr(params, 'context', 8192) or 8192)
    effective_ctx = per_slot_ctx * parallel_slots

    is_gguf_path = isinstance(path, Path) and path.is_file() and path.suffix.lower() == '.gguf'
    meta = get_gguf_metadata(path) if is_gguf_path else (get_hf_dir_metadata(path) if isinstance(path, Path) and path.is_dir() else {})
    arch = meta.get('architecture', '')
    orig_ctx = int(meta.get('context_length', 0) or 0)
    nextn_layers = int(meta.get('nextn_predict_layers', 0) or 0)
    sibling_mmproj = meta.get('sibling_mmproj')
    sibling_dspark = meta.get('sibling_dspark')
    sibling_ple = meta.get('sibling_ple')

    ctx_ext = getattr(params, 'context_extend', 'none') or 'none'
    rag_on = bool(getattr(params, 'rag_enabled', False))
    mtp_mode = getattr(params, 'mtp_mode', 'auto') or 'auto'
    spec_mode = 'draft-mtp' if mtp_mode == 'on' else mtp_mode
    spec_draft_n_max = int(getattr(params, 'spec_draft_n_max', 16) or 16)
    spec_draft_p_min = float(getattr(params, 'spec_draft_p_min', 0.75) if getattr(params, 'spec_draft_p_min', None) is not None else 0.75)
    mmproj_mode = getattr(params, 'mmproj_mode', 'auto') or 'auto'
    ple_mode = getattr(params, 'ple_mode', 'auto') or 'auto'
    lazy_mode = getattr(params, 'lazy_mode', 'auto') or 'auto'

    ext_flags = build_context_extension_flags(backend, ctx_ext, orig_ctx=orig_ctx)
    raw_custom_args = parse_and_sanitize_custom_flags(getattr(params, 'custom_flags', '') or '')

    dspark_active = False
    dspark_spec_type = 'draft-dspark'
    mtp_active = False
    stripped_spec = False
    if backend == 'llama.cpp':
        has_dspark = bool(sibling_dspark and sibling_dspark.get('path'))
        if spec_mode in DFLASH_FAMILY_SPEC_TYPES or (spec_mode == 'auto' and has_dspark):
            if has_dspark:
                dspark_active = True
                dspark_spec_type, spec_notice = resolve_dflash_spec_type(spec_mode, sibling_dspark)
                if spec_notice:
                    append_log(f"[INFO] {spec_notice}")
            else:
                append_log(f"[WARN] {spec_mode} requested but no sibling dspark-*.gguf or dflash-*.gguf found; skipping speculative decoding.")
        elif spec_mode == 'draft-mtp' or (spec_mode == 'auto' and nextn_layers > 0):
            if parallel_slots > 1:
                stripped_spec = True
                append_log(f"[INFO] Auto-disabled draft-mtp because parallel={parallel_slots} > 1 (incompatible with multi-slot continuous batching)")
            else:
                mtp_active = True

    # Strip managed --spec-type / --spec-draft-model / --mmproj / --ple / --lazy-mode from custom_flags.
    # For DSpark, preserve explicit --spec-draft-n-max / --spec-draft-p-min overrides in custom_flags.
    sanitized_custom = sanitize_managed_custom_flags(
        raw_custom_args,
        strip_spec=(backend == 'llama.cpp'),
        strip_mmproj=(backend == 'llama.cpp'),
        strip_ple=(backend == 'llama.cpp'),
        preserve_draft_tuning=dspark_active,
    )
    custom_args, legacy_stripped = strip_incompatible_parallel_flags(sanitized_custom, parallel_slots)
    stripped_spec = stripped_spec or legacy_stripped

    lan = bool(getattr(params, 'lan_access', False))
    bind_host = '127.0.0.1' if backend in ('mlx', 'basalt') or not lan else '0.0.0.0'
    if backend == 'unsloth':
        clear_api_key()
        key = ''
    else:
        key = rotate_api_key()

    if backend == 'mlx':
        if not is_apple_silicon():
            raise HTTPException(400, 'MLX backend requires Apple Silicon (macOS arm64).')
        if not mlx_py.is_file():
            raise HTTPException(400, f'mlx-lm not installed at {mlx_py}. Run setup on Apple Silicon first.')
        mlx_max_tokens = max(1, int(getattr(params, 'mlx_max_tokens', 4096) or 4096))
        args = [
            str(mlx_py), '-m', 'mlx_lm.server',
            '--model', str(path),
            '--host', '127.0.0.1',
            '--port', str(PORT),
            '--max-tokens', str(mlx_max_tokens),
            '--temp', str(params.temp),
            '--top-p', str(params.top_p),
        ]
        draft_model = (getattr(params, 'mlx_draft_model', '') or '').strip()
        if draft_model:
            draft_ref = safe_model_path(draft_model, backend='mlx')
            args.extend(['--draft-model', str(draft_ref)])
        if getattr(params, 'mlx_trust_remote_code', False):
            if not _is_loopback_bind():
                raise HTTPException(403, 'mlx_trust_remote_code is disabled when dashboard is bound to non-loopback host')
            args.append('--trust-remote-code')
        args.extend(custom_args)

    elif backend == 'unsloth':
        if not unsloth_cli.is_file():
            raise HTTPException(400, f'Unsloth Studio CLI not found at {unsloth_cli}. Run setup with --engines unsloth first.')
        args = [
            str(unsloth_cli),
            'run',
            '--model', str(path),
            '--host', bind_host,
            '--port', str(PORT),
            '--api-only',
            '--disable-tools',
            '--max-seq-length', str(effective_ctx),
            '--parallel', str(parallel_slots),
            '--temperature', str(params.temp),
            '--top-p', str(params.top_p),
            '--top-k', str(params.top_k),
            '--min-p', str(params.min_p),
            '--repetition-penalty', str(params.repeat_penalty),
        ]
        args.extend(custom_args)

    elif backend == 'strata':
        if not strata_srv.is_file():
            raise HTTPException(400, f'Strata server script not found at {strata_srv}. Build strata first.')
        if not strata_bin.is_file():
            raise HTTPException(400, f'Strata binary not found at {strata_bin}. Build strata first.')
        path_obj = Path(path)
        if path_obj.suffix.lower() == '.strata':
            strata_args = ['--pack', str(path_obj), '--max-context', str(effective_ctx)]
        else:
            strata_args = ['--native', str(path_obj), '--max-context', str(effective_ctx), '--prefill', 'auto']
        strata_args.extend(custom_args)
        tok_dir = path_obj.parent / 'tokenizer'
        if not (tok_dir / 'vocab.json').is_file() and path_obj.suffix.lower() == '.gguf':
            tok_tool = strata_srv.parent.parent / 'tools' / 'strata_tokenizer.py'
            if tok_tool.is_file():
                try:
                    subprocess.run(
                        [sys.executable, str(tok_tool), '--gguf', str(path_obj), '--out', str(path_obj.parent)],
                        capture_output=True, text=True, timeout=60, check=True, **no_window_kwargs(),
                    )
                except Exception as exc:
                    append_log(f'[WARN] Strata tokenizer extraction failed: {exc}')
        runtime_cfg = {
            'exe': str(strata_bin),
            'args': strata_args,
            'cwd': str(strata_bin.parent),
            'model_name': params.alias,
            'port': PORT,
            'host': bind_host,
            'model': str(path_obj),
            'alias': params.alias,
            'context': effective_ctx,
            'layers': params.layers,
            'threads': params.threads,
            'parallel': parallel_slots,
            'batch': params.batch,
            'temp': params.temp,
            'top_p': params.top_p,
            'top_k': params.top_k,
            'min_p': params.min_p,
            'repeat_penalty': params.repeat_penalty,
            'extra_args': custom_args,
        }
        if tok_dir.is_dir():
            runtime_cfg['tokenizer'] = str(tok_dir)
        _atomic_write_json(STRATA_RUNTIME_CONFIG, runtime_cfg)
        args = [
            sys.executable,
            str(strata_srv),
            '--engine', 'strata',
            '--config', str(STRATA_RUNTIME_CONFIG),
            '--host', bind_host,
            '--port', str(PORT),
            '--parallel', str(parallel_slots),
        ]

    elif backend == 'basalt':
        if not is_basalt_supported():
            raise HTTPException(400, 'Basalt backend requires Windows/Linux with NVIDIA CUDA GPU.')
        if not basalt_bin.is_file():
            raise HTTPException(400, f'Basalt binary not found at {basalt_bin}. Build basalt first.')
        ple_io = getattr(params, 'basalt_ple_io', 'auto') or 'auto'
        basalt_cfg = {
            'model': str(path),
            'alias': params.alias,
            'server': {'host': '127.0.0.1', 'port': PORT},
            'context': effective_ctx,
            'temp': params.temp,
            'top_p': params.top_p,
            'top_k': params.top_k,
            'ple_io': ple_io,
        }
        _atomic_write_json(BASALT_RUNTIME_CONFIG, basalt_cfg)
        args = [
            str(basalt_bin),
            'serve',
            '--config', str(BASALT_RUNTIME_CONFIG),
            '--host', '127.0.0.1',
            '--port', str(PORT),
        ]
        if ple_io in ('ram', 'gpu'):
            args.extend(['--ple-io', ple_io])
        args.extend(custom_args)

    else:  # default llama.cpp
        if not server_bin.is_file():
            raise HTTPException(400, f'llama-server not found at {server_bin}')
        supported = get_binary_supported_flags(server_bin)
        effective_batch, bw_warnings = apply_blackwell_long_context_guards(effective_ctx, params.batch)
        for w in bw_warnings:
            append_log(f"[WARN] {w}")
        args = [
            str(server_bin), '--model', str(path), '--alias', params.alias,
            '--host', bind_host, '--port', str(PORT),
            '--api-key-file', str(API_KEY_FILE),
            '--ctx-size', str(effective_ctx),
            '--n-gpu-layers', str(params.layers),
            '--threads', str(params.threads),
            '--threads-batch', str(getattr(params, 'threads_batch', params.threads)),
            '-b', str(effective_batch),
            '-ub', str(params.ubatch),
            '--temp', str(params.temp),
            '--top-p', str(params.top_p),
            '--top-k', str(params.top_k),
            '--min-p', str(params.min_p),
            '--repeat-penalty', str(params.repeat_penalty),
            '--parallel', str(parallel_slots),
            '--jinja',
            '-fa', params.flash_attn,
            '-sm', params.split_mode,
            '--main-gpu', str(params.main_gpu),
        ]
        if parallel_slots > 1:
            if not supported or '--cont-batching' in supported:
                args.append('--cont-batching')
            if '-kvu' in supported:
                args.append('-kvu')
            elif '--kv-unified' in supported:
                args.append('--kv-unified')
        if params.kv_cache != 'f16':
            args += ['-ctk', params.kv_cache, '-ctv', params.kv_cache]
        want_reasoning = not (hasattr(params, 'reasoning') and not params.reasoning)
        if not supported or '--reasoning' in supported:
            args += ['--reasoning', 'on' if want_reasoning else 'off']
        elif '--reasoning-budget' in supported:
            args += ['--reasoning-budget', '-1' if want_reasoning else '0']
        if rag_on:
            args += ['--embeddings', '--pooling', 'mean']
        args.extend(ext_flags)
        # Only override native context_length when extending past it so native metadata is never shrunk.
        if orig_ctx > 0 and effective_ctx > orig_ctx and not any('--override-kv' in a for a in custom_args):
            if arch:
                args.extend(['--override-kv', f'{arch}.context_length=int:{effective_ctx}'])
        if dspark_active:
            args.extend([
                '--spec-type', dspark_spec_type,
                '--spec-draft-model', str(sibling_dspark['path']),
                '--spec-draft-ngl', str(params.layers),
            ])
        elif mtp_active:
            args.extend([
                '--spec-type', 'draft-mtp',
                '--spec-draft-n-max', str(spec_draft_n_max),
                '--spec-draft-p-min', str(spec_draft_p_min),
            ])
            if ctx_ext != 'none' or (orig_ctx > 0 and effective_ctx > orig_ctx):
                append_log(
                    f"[WARN] Long-Context MTP Trap: draft-mtp active with extended context ({effective_ctx} > native {orig_ctx}, extend={ctx_ext}). "
                    f"Dense MTP attention scales quadratically and allocates 2x KV contexts."
                )
            elif is_blackwell_gpu() and effective_ctx >= 131072:
                append_log(
                    f"[WARN] Long-Context MTP on Blackwell: draft-mtp active at {effective_ctx} ctx allocates 2x KV contexts and increases prefill/TDR pressure."
                )
        if mmproj_mode == 'auto' and sibling_mmproj and sibling_mmproj.get('path'):
            args.extend(['--mmproj', str(sibling_mmproj['path'])])
        ple_active = bool(ple_mode == 'auto' and sibling_ple and sibling_ple.get('path'))
        # P0-6 fail CLOSED: fork-only flags are emitted only when the probe positively confirmed support.
        if ple_active and '--ple' in supported:
            args.extend(['--ple', str(sibling_ple['path'])])
        lazy_wanted = (ple_active and lazy_mode != 'off') or lazy_mode == 'on'
        if lazy_wanted and '--lazy-mode' in supported and not any('--lazy-mode' in a or a == '-lzm' for a in custom_args):
            args.extend(['--lazy-mode', lazy_mode])
        if lazy_wanted and not any('per_layer_token_embd' in a for a in custom_args) and ('-ot' in supported or '--override-tensor' in supported):
            args.extend(['-ot', 'per_layer_token_embd=CPU'])
        args.extend(custom_args)

    LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
    if backend == 'unsloth':
        _unsloth_log_offset = LOG_FILE.stat().st_size if LOG_FILE.is_file() else 0
    if log_handle is not None:
        try:
            log_handle.close()
        except Exception:
            pass
    log_handle = open(LOG_FILE, 'a', buffering=1, encoding='utf-8')
    masked_args = mask_command_args(args)
    cmd_str = ' '.join(f'"{a}"' if ' ' in a else a for a in masked_args)
    log_handle.write(f'\n===== [{backend}] {datetime.now().isoformat(timespec="seconds")} =====\n')
    log_handle.write(f'[COMMAND] {cmd_str}\n')
    log_handle.flush()

    bin_target = Path(args[1] if len(args) > 1 and args[0] == sys.executable and args[1] != '-m' else args[0]).resolve()
    bin_parent = str(bin_target.parent)
    env = build_binary_env(bin_target)
    if backend == 'unsloth':
        studio_dir = get_unsloth_studio_dir()
        studio_dir.mkdir(parents=True, exist_ok=True)
        env['UNSLOTH_STUDIO_HOME'] = str(studio_dir)
        env['STUDIO_HOME'] = str(studio_dir)
        env['UNSLOTH_DISABLE_TOOLS'] = '1'
        env['PYTHONUNBUFFERED'] = '1'
    elif backend == 'strata':
        env['STRATA_API_KEY'] = key

    try:
        proc = subprocess.Popen(
            args, stdin=subprocess.DEVNULL, stdout=log_handle,
            stderr=subprocess.STDOUT, start_new_session=True, cwd=bin_parent, env=env,
            **no_window_kwargs(),
        )
    except Exception as e:
        if log_handle is not None:
            try:
                log_handle.close()
            except Exception:
                pass
            log_handle = None
        append_log(f"[ERROR] Failed to spawn {backend}: {e}")
        raise HTTPException(500, f"Failed to spawn {backend}: {e}")

    # Wait briefly to catch immediate startup crashes (e.g. missing CUDA DLLs, invalid flags, OOM)
    time.sleep(0.35)
    if proc.poll() is not None:
        exit_code = proc.returncode
        if log_handle is not None:
            try:
                log_handle.close()
            except Exception:
                pass
            log_handle = None
        append_log(f"[ERROR] {backend} exited immediately with code {exit_code} (0x{exit_code & 0xFFFFFFFF:08X})")
        raise HTTPException(
            500,
            f"{backend} exited immediately (code {exit_code}). Check Server Console Logs for details."
        )

    # C1/P0-1: record engine ownership so stop paths can verify (pid, create_time) before killing.
    register_role_pid('engine', proc.pid, exe=str(args[0]), port=PORT, host=bind_host)

    if backend == 'unsloth':
        _try_sync_unsloth_api_key()

    display_name = path.name if isinstance(path, Path) else str(path)
    runtime_state['active'] = {
        'backend': backend,
        'name': display_name,
        'path': str(path),
        'upstream_model': str(path) if backend == 'mlx' else None,
        'alias': params.alias,
        'layers': params.layers,
        'context': per_slot_ctx,
        'parallel': parallel_slots,
        'effective_context': effective_ctx,
        'threads': params.threads,
        'threads_batch': getattr(params, 'threads_batch', params.threads),
        'batch': params.batch,
        'ubatch': params.ubatch,
        'flash_attn': params.flash_attn,
        'kv_cache': params.kv_cache,
        'context_extend': ctx_ext,
        'rag_enabled': rag_on,
        'temp': params.temp,
        'top_p': params.top_p,
        'top_k': params.top_k,
        'min_p': params.min_p,
        'repeat_penalty': params.repeat_penalty,
        'main_gpu': params.main_gpu,
        'split_mode': params.split_mode,
        'lan_access': lan,
        'mtp_mode': mtp_mode,
        'mtp_active': mtp_active,
        'dspark_active': dspark_active,
        'dspark_path': sibling_dspark.get('path') if dspark_active else None,
        'spec_type': dspark_spec_type if dspark_active else ('draft-mtp' if mtp_active else 'none'),
        'spec_draft_n_max': spec_draft_n_max,
        'spec_draft_p_min': spec_draft_p_min,
        'mmproj_mode': mmproj_mode,
        'mmproj_path': sibling_mmproj.get('path') if (mmproj_mode == 'auto' and sibling_mmproj) else None,
        'ple_mode': ple_mode,
        'ple_active': bool(ple_mode == 'auto' and sibling_ple and sibling_ple.get('path')),
        'ple_path': sibling_ple.get('path') if (ple_mode == 'auto' and sibling_ple) else None,
        'lazy_mode': lazy_mode,
        'mlx_max_tokens': int(getattr(params, 'mlx_max_tokens', 4096) or 4096),
        'mlx_draft_model': (getattr(params, 'mlx_draft_model', '') or '').strip(),
        'mlx_trust_remote_code': bool(getattr(params, 'mlx_trust_remote_code', False)),
        'unsloth_load_in_4bit': bool(getattr(params, 'unsloth_load_in_4bit', True)),
        'unsloth_dtype': getattr(params, 'unsloth_dtype', 'auto'),
        'unsloth_max_tokens': int(getattr(params, 'unsloth_max_tokens', 4096) or 4096),
        'unsloth_trust_remote_code': bool(getattr(params, 'unsloth_trust_remote_code', False)),
        'basalt_ple_io': getattr(params, 'basalt_ple_io', 'auto'),
        'custom_flags': serialize_flags(custom_args),
        'spec_auto_disabled': stripped_spec,
    }
    runtime_state['pid'] = proc.pid
    return args


def _sync_harness_configs_sync(
    alias: str,
    context: int,
    backend: str = 'llama.cpp',
    cfg: Optional[Dict[str, Any]] = None,
) -> None:
    """Synchronously writes OpenCode, Claude, and Codex global configs on Deploy.

    Why: users expect all selected/installed harness configs to update immediately on Deploy click.
    Claude points at the LiteLLM proxy (`:8180`) and Codex points at the engine (or proxy for
    mlx/unsloth/basalt); `_sync_external_harnesses` starts the proxy after engine readiness and
    reverts Claude/Codex if engine startup or proxy startup fails.
    """
    cfg_now = cfg if cfg is not None else load_config()
    selected = set(get_selected_agents(cfg_now))
    agents = cfg_now.get('agents', {})
    want_opencode = 'opencode' in selected or bool(agents.get('opencode_installed'))
    want_claude = 'claude' in selected or bool(agents.get('claude_installed'))
    want_codex = 'codex' in selected or bool(agents.get('codex_installed'))

    proxy_port = PORT + PROXY_PORT_OFFSET
    is_loopback_proxied = backend in ('mlx', 'basalt')

    if want_opencode:
        oc_port = proxy_port if is_loopback_proxied else PORT
        try:
            write_opencode_config(None, alias, oc_port, context_limit=context)
        except Exception as exc:
            print(f'[harness-sync] OpenCode config sync failed: {exc}', flush=True)

    if want_claude:
        claude_port = PORT if backend == 'unsloth' else proxy_port
        try:
            write_claude_settings(HOME, f'http://127.0.0.1:{claude_port}', alias, context=context, update_global=True)
        except Exception as exc:
            print(f'[harness-sync] Claude settings sync failed: {exc}', flush=True)

    if want_codex:
        codex_port = proxy_port if is_loopback_proxied else PORT
        try:
            write_codex_default_config(HOME, f'http://127.0.0.1:{codex_port}', alias, context=context, update_global=True)
        except Exception as exc:
            print(f'[harness-sync] Codex config sync failed: {exc}', flush=True)


def _sync_external_harnesses(
    alias: str,
    context: int,
    expected_key: Optional[str],
    backend: str = 'llama.cpp',
    upstream_model: Optional[str] = None,
    lan_access: bool = False,
    deploy_gen: Optional[int] = None,
) -> None:
    """Starts LiteLLM proxy directly on deploy and syncs external Claude/Codex configs."""
    cfg = load_config()
    selected = set(get_selected_agents(cfg))
    want_opencode = 'opencode' in selected or bool(cfg.get('agents', {}).get('opencode_installed'))
    want_claude = 'claude' in selected or bool(cfg.get('agents', {}).get('claude_installed'))
    want_codex = 'codex' in selected or bool(cfg.get('agents', {}).get('codex_installed'))
    is_loopback_proxied = backend in ('mlx', 'basalt')
    need_proxy = is_loopback_proxied and (lan_access or want_opencode or want_claude or want_codex)
    if not (want_claude or want_codex or need_proxy or backend == 'unsloth'):
        return

    # Abort if a newer /api/start or /api/stop superseded this deploy before we began.
    with lock:
        if deploy_gen is not None and _deploy_generation != deploy_gen:
            return

    key = expected_key or ''
    proxy_bind = '0.0.0.0' if (is_loopback_proxied and lan_access) else '127.0.0.1'

    # Engine readiness first: LiteLLM proxy only starts against a verified-live engine.
    if not _wait_engine_ready(proc, deploy_gen):
        append_log('[harness-sync] Aborted: engine not ready or deploy superseded before proxy start.')
        with lock:
            superseded = deploy_gen is not None and _deploy_generation != deploy_gen
        if not superseded:
            revert_targets = [h for h, w in (('claude', want_claude), ('codex', want_codex)) if w]
            if revert_targets:
                try:
                    revert_harness_configs(HOME, harnesses=revert_targets)
                except Exception as exc:
                    append_log(f'[harness-sync] Revert after engine failure failed: {exc}')
        return

    if backend == 'unsloth':
        # Capture Unsloth Studio's minted sk-unsloth-... key into config/api_key + config/agent.env.
        deadline = time.time() + 10.0
        while not key and time.time() < deadline:
            with lock:
                if deploy_gen is not None and _deploy_generation != deploy_gen:
                    return
            found = _try_sync_unsloth_api_key()
            if found:
                key = found
                append_log('[harness-sync] Captured Unsloth Studio API key into config/api_key and config/agent.env.')
                break
            time.sleep(0.25)
        if not (want_claude or want_codex or need_proxy):
            return

    proxy_url: Optional[str] = None
    proxy_failed = False
    # Unsloth Studio natively serves Anthropic /v1/messages on PORT; skip LiteLLM proxy.
    claude_direct = backend == 'unsloth'
    if (want_claude and not claude_direct) or backend not in ('llama.cpp', 'unsloth') or need_proxy:
        try:
            with lock:
                if deploy_gen is not None and _deploy_generation != deploy_gen:
                    append_log('[harness-sync] Aborted: deploy superseded before proxy start.')
                    return
            if is_loopback_proxied:
                proxy_url = ensure_litellm_proxy(
                    f'http://127.0.0.1:{PORT}',
                    PORT,
                    alias,
                    key,
                    upstream_model=upstream_model if backend == 'mlx' else None,
                    bind_host=proxy_bind,
                )
            else:
                proxy_url = ensure_litellm_proxy(f'http://127.0.0.1:{PORT}', PORT, alias, key)
        except Exception as exc:
            proxy_failed = True
            append_log(f'[harness-sync] LiteLLM proxy start failed: {exc}')
            print(f'[harness-sync] LiteLLM proxy start failed: {exc}', flush=True)

        # P1-8: if /api/stop superseded this deploy while ensure_litellm_proxy() was starting, stop the proxy immediately.
        if proxy_url:
            with lock:
                stale_after_proxy = deploy_gen is not None and _deploy_generation != deploy_gen
            if stale_after_proxy:
                append_log('[harness-sync] Aborted: deploy superseded during proxy start; stopping orphaned proxy.')
                stop_litellm_proxy()
                return

    if proxy_failed or (want_claude and not claude_direct and not proxy_url):
        with lock:
            superseded = deploy_gen is not None and _deploy_generation != deploy_gen
        if not superseded:
            revert_targets = []
            if want_claude and not claude_direct:
                revert_targets.append('claude')
            if want_codex and is_loopback_proxied:
                revert_targets.append('codex')
            if revert_targets:
                try:
                    revert_harness_configs(HOME, harnesses=revert_targets)
                except Exception as exc:
                    append_log(f'[harness-sync] Revert after proxy failure failed: {exc}')

    claude_target_url = f'http://127.0.0.1:{PORT}' if claude_direct else proxy_url
    if want_claude and claude_target_url:
        with lock:
            stale = deploy_gen is not None and _deploy_generation != deploy_gen
        if stale:
            append_log('[harness-sync] Aborted: deploy superseded before Claude config write.')
            return
        try:
            # Direct merge into ~/.claude/settings.json; confirms/updates against live endpoint URL.
            write_claude_settings(HOME, claude_target_url, alias, context=context, update_global=True)
        except Exception as exc:
            print(f'[harness-sync] Claude settings sync failed: {exc}', flush=True)

    if want_codex and not (proxy_failed and is_loopback_proxied):
        with lock:
            stale = deploy_gen is not None and _deploy_generation != deploy_gen
        if stale:
            append_log('[harness-sync] Aborted: deploy superseded before Codex config write.')
            return
        try:
            # C3: direct merge into ~/.codex/config.toml root keys + [model_providers.llmcode].
            base_url, _mode = resolve_base_url('responses', PORT, alias, key, upstream_model=upstream_model, bind_host=proxy_bind)
            write_codex_default_config(HOME, base_url, alias, context=context, update_global=True)
        except Exception as exc:
            print(f'[harness-sync] Codex config sync failed: {exc}', flush=True)
            with lock:
                superseded = deploy_gen is not None and _deploy_generation != deploy_gen
            if not superseded:
                try:
                    revert_harness_configs(HOME, harnesses=('codex',))
                except Exception as rev_exc:
                    append_log(f'[harness-sync] Codex revert after resolve failure failed: {rev_exc}')


@app.post('/api/start')
def start(params: Deploy):
    path = safe_model_path(params.path, backend=params.backend)
    gen = next_deploy_generation()
    with lock:
        if alive():
            raise HTTPException(409, 'A server started by this dashboard is already running. Stop it first.')
        import socket as _sock
        with _sock.socket(_sock.AF_INET, _sock.SOCK_STREAM) as _s:
            _s.settimeout(0.3)
            if _s.connect_ex(('127.0.0.1', PORT)) == 0:
                raise HTTPException(409, f'Port {PORT} is already in use by another process. Stop it or change server_port.')
        args = launch_backend_process(params.backend, path, params)
        _persist_deploy_settings(params, model_path_override=str(path))
        cfg_now = load_config()
        _sync_harness_configs_sync(params.alias, params.context, backend=params.backend, cfg=cfg_now)
        threading.Thread(
            target=_sync_external_harnesses,
            args=(params.alias, params.context, get_current_api_key(), params.backend, str(path) if params.backend == 'mlx' else None, params.lan_access),
            kwargs={'deploy_gen': gen},
            daemon=True,
            name='harness-sync',
        ).start()
        return {'ok': True, 'pid': proc.pid, 'command': mask_command_args(args), 'message': f'[{params.backend}] launching; health may take time to become ready.'}


@app.post('/api/stop')
def stop():
    global proc, log_handle
    next_deploy_generation()
    with lock:
        stop_litellm_proxy()
        # C2: always revert harness overrides + clear secrets, even when 0 live PIDs exist.
        _clear_llmcode_secrets_and_revert('api-stop')
        if log_handle is not None:
            try:
                log_handle.close()
            except Exception:
                pass
            log_handle = None
        if not alive():
            proc = None
            runtime_state['active'] = None
            runtime_state['pid'] = None
            return {'ok': True, 'message': 'No dashboard-managed server running'}
        pid = proc.pid
        kill_process_tree(pid)
        clear_role_pid('engine')
        try:
            proc.wait(timeout=3)
        except Exception:
            pass
        proc = None
        runtime_state['active'] = None
        runtime_state['pid'] = None
        return {'ok': True, 'message': f'Stopped dashboard-managed process {pid}'}


@app.get('/api/logs')
def logs(source: str = 'engine'):
    target_file = DAEMON_LOG_FILE if source == 'daemon' else LOG_FILE
    if not target_file.exists():
        return {'text': f'No {source} log yet ({target_file.name}).', 'file': str(target_file)}
    with open(target_file, 'rb') as f:
        f.seek(0, 2)
        f.seek(max(0, f.tell() - 32000))
        data = f.read()
    return {'text': data.decode('utf-8', 'replace')[-30000:], 'file': str(target_file)}


@app.post('/api/logs/clear')
def clear_logs(source: str = 'engine'):
    target_file = DAEMON_LOG_FILE if source == 'daemon' else LOG_FILE
    if target_file.exists():
        target_file.write_text('', encoding='utf-8')
    append_log(f"[INFO] Log cleared ({target_file.name})")
    return {'ok': True}


@app.get('/api/hf/search')
def hf_search(q: str = 'Qwen3.5', limit: int = 20, format: str = 'gguf'):
    limit = max(1, min(limit, 50))
    fmt = (format or 'gguf').strip().lower()
    if fmt not in ('gguf', 'mlx', 'strata', 'basalt'):
        fmt = 'gguf'
    params: Dict[str, Any] = {'limit': limit, 'sort': 'downloads', 'direction': -1}
    raw_q = (q or '').strip()
    if fmt in ('gguf', 'mlx'):
        params['search'] = raw_q
        params['filter'] = fmt
    else:
        # HF API has no official library tag for strata/basalt; use keyword search covering official & community repos.
        if not raw_q:
            params['search'] = fmt
        elif fmt not in raw_q.lower():
            params['search'] = f'{raw_q} {fmt}'
        else:
            params['search'] = raw_q
    query = urllib.parse.urlencode(params)
    try:
        result = http_json('https://huggingface.co/api/models?' + query, timeout=14)
        return {'models': [{'id': r.get('id'), 'downloads': r.get('downloads', 0), 'likes': r.get('likes', 0), 'private': r.get('private', False), 'gated': r.get('gated', False)} for r in result], 'format': fmt}
    except Exception as e:
        raise HTTPException(502, f'Hugging Face query failed: {e}')


def _is_mlx_snapshot_file(rel_path: str) -> bool:
    """Returns True for weight, config, and tokenizer files required in an MLX snapshot."""
    low = rel_path.lower()
    if low.startswith('.') or '/.' in low or low.endswith(('.md', '.txt', '.gitattributes')):
        return False
    return low.endswith((
        '.safetensors', '.json', '.tiktoken', '.model', '.vocab', '.merges', '.py',
    ))


def _is_strata_companion_file(rel_path: str, size_bytes: int) -> bool:
    """Returns True for lightweight tokenizer/config companion files inside a Strata HF repository."""
    if size_bytes > 50_000_000:
        return False
    low = rel_path.lower()
    if low.startswith('.') or '/.' in low or low.endswith(('.md', '.gitattributes', '.svg', '.png', '.jpg')):
        return False
    return low.startswith('tokenizer/') or low in (
        'tokenizer.json', 'tokenizer_config.json', 'generation_config.json', 'chat_template.jinja', 'tiktoken.model',
    )


@app.get('/api/hf/files')
def hf_files(repo: str, format: str = 'gguf'):
    if not is_valid_hf_repo(repo):
        raise HTTPException(400, 'Invalid repo id')
    fmt = (format or 'gguf').strip().lower()
    if fmt not in ('gguf', 'mlx', 'strata', 'basalt'):
        fmt = 'gguf'
    try:
        result = http_json('https://huggingface.co/api/models/' + repo + '/tree/main?recursive=true&expand=false', timeout=20)
        if fmt == 'mlx':
            files = [
                {'filename': f.get('path'), 'size_gb': round((f.get('size') or 0) / 1e9, 2), 'size_bytes': f.get('size') or 0}
                for f in result
                if f.get('type', 'file') == 'file' and _is_mlx_snapshot_file(f.get('path', ''))
            ]
            total_bytes = sum(f['size_bytes'] for f in files)
            return {'files': files, 'format': 'mlx', 'total_bytes': total_bytes, 'total_gb': round(total_bytes / 1e9, 2)}
        if fmt == 'basalt':
            files = [
                {'filename': f.get('path'), 'size_gb': round((f.get('size') or 0) / 1e9, 2), 'size_bytes': f.get('size') or 0}
                for f in result
                if f.get('type', 'file') == 'file' and f.get('path', '').lower().endswith('.basalt')
            ]
            return {'files': files, 'format': 'basalt'}
        if fmt == 'strata':
            files = [
                {'filename': f.get('path'), 'size_gb': round((f.get('size') or 0) / 1e9, 2), 'size_bytes': f.get('size') or 0}
                for f in result
                if f.get('type', 'file') == 'file' and f.get('path', '').lower().endswith(('.strata', '.gguf'))
            ]
            files.sort(key=lambda x: (0 if x['filename'].lower().endswith('.strata') else 1, x['filename'].lower()))
            return {'files': files, 'format': 'strata'}
        files = [{'filename': f.get('path'), 'size_gb': round((f.get('size') or 0) / 1e9, 2), 'size_bytes': f.get('size') or 0} for f in result if f.get('path', '').lower().endswith('.gguf')]
        return {'files': files, 'format': 'gguf'}
    except Exception as e:
        raise HTTPException(502, f'Hugging Face file listing failed: {e}')


@app.post('/api/hf/download')
def hf_download(d: Download):
    if not is_valid_hf_repo(d.repo):
        raise HTTPException(400, 'Invalid repo id')

    dest_dir = MODEL_DIR / d.repo.replace('/', '__')

    if d.format == 'mlx':
        dl_id = f"{d.repo}:mlx-snapshot"
        with downloads_lock:
            if dl_id in downloads and downloads[dl_id]['state'] == 'downloading':
                raise HTTPException(409, 'Download already running')
            downloads[dl_id] = {
                'id': dl_id, 'repo': d.repo, 'filename': '(MLX snapshot)', 'format': 'mlx',
                'dest': str(dest_dir), 'state': 'downloading',
                'received': 0, 'total': 0, 'speed_mb_s': 0,
                'started': datetime.now().isoformat(), 'error': None,
            }
            save_downloads()

        def mlx_worker():
            try:
                tree = http_json('https://huggingface.co/api/models/' + d.repo + '/tree/main?recursive=true&expand=false', timeout=25)
                items = [
                    (f.get('path', ''), int(f.get('size') or 0))
                    for f in tree
                    if f.get('type', 'file') == 'file' and _is_mlx_snapshot_file(f.get('path', ''))
                ]
                if not items:
                    raise RuntimeError('No MLX model files found in repository')
                total = sum(sz for _, sz in items)
                with downloads_lock:
                    downloads[dl_id]['total'] = total
                    save_downloads()
                dest_dir.mkdir(parents=True, exist_ok=True)
                t0 = time.time()
                received = 0
                buf_size = 1024 * 1024
                for rel_path, _sz in items:
                    rel_clean = Path(rel_path)
                    if rel_clean.is_absolute() or '..' in rel_clean.parts:
                        continue
                    target = (dest_dir / rel_clean).resolve()
                    if not target.is_relative_to(dest_dir.resolve()):
                        continue
                    target.parent.mkdir(parents=True, exist_ok=True)
                    part_path = target.with_name(target.name + '.part')
                    url = f"https://huggingface.co/{d.repo}/resolve/main/{urllib.parse.quote(rel_path)}"
                    req = urllib.request.Request(url, headers={'User-Agent': 'llmCode/1.0'})
                    with urllib.request.urlopen(req, timeout=30, context=get_ssl_context()) as resp, open(part_path, 'wb') as f:
                        while True:
                            chunk = resp.read(buf_size)
                            if not chunk:
                                break
                            f.write(chunk)
                            received += len(chunk)
                            elapsed = max(0.1, time.time() - t0)
                            with downloads_lock:
                                downloads[dl_id]['received'] = received
                                downloads[dl_id]['speed_mb_s'] = round((received / elapsed) / 1e6, 2)
                    os.replace(part_path, target)
                with downloads_lock:
                    downloads[dl_id]['state'] = 'complete'
                    downloads[dl_id]['completed'] = datetime.now().isoformat()
                    save_downloads()
            except Exception as e:
                with downloads_lock:
                    downloads[dl_id]['state'] = 'error'
                    downloads[dl_id]['error'] = str(e)
                    save_downloads()

        t = threading.Thread(target=mlx_worker, daemon=True)
        t.start()
        return {'ok': True, 'id': dl_id, 'message': 'MLX snapshot download started in background'}

    # P1-22: HF repos commonly nest large packs in subfolders; allow clean relative POSIX paths but reject
    # absolute paths, drive letters, backslashes, NUL bytes and any '..' component, then double-check containment.
    rel_raw = (d.filename or '').strip()
    allowed_exts = {
        'gguf': ('.gguf',),
        'basalt': ('.basalt',),
        'strata': ('.strata', '.gguf'),
    }.get(d.format, ('.gguf',))
    if not rel_raw.lower().endswith(allowed_exts) or '\\' in rel_raw or '\x00' in rel_raw \
            or rel_raw.startswith('/') or re.match(r'^[A-Za-z]:', rel_raw) \
            or any(part == '..' for part in PurePosixPath(rel_raw).parts):
        ext_label = '/'.join(allowed_exts)
        raise HTTPException(400, f'Invalid filename ({ext_label} file; clean relative subfolders allowed)')

    dest_path = dest_dir / rel_raw
    if not dest_path.resolve().is_relative_to(dest_dir.resolve()):
        raise HTTPException(400, 'Invalid filename (path escapes destination directory)')

    dl_id = f"{d.repo}:{rel_raw}"
    with downloads_lock:
        if dl_id in downloads and downloads[dl_id]['state'] == 'downloading':
            raise HTTPException(409, 'Download already running')
        downloads[dl_id] = {
            'id': dl_id, 'repo': d.repo, 'filename': rel_raw, 'format': d.format,
            'dest': str(dest_path), 'state': 'downloading',
            'received': 0, 'total': 0, 'speed_mb_s': 0,
            'started': datetime.now().isoformat(), 'error': None,
        }
        save_downloads()

    def worker():
        try:
            dest_dir.mkdir(parents=True, exist_ok=True)
            # P1-22: subfolder destinations need their parents created before the .part file lands.
            dest_path.parent.mkdir(parents=True, exist_ok=True)
            part_path = dest_path.with_suffix(dest_path.suffix + '.part')
            url = f"https://huggingface.co/{d.repo}/resolve/main/{urllib.parse.quote(rel_raw, safe='/')}"
            req = urllib.request.Request(url, headers={'User-Agent': 'llmCode/1.0'})
            t0 = time.time()
            with urllib.request.urlopen(req, timeout=30, context=get_ssl_context()) as resp, open(part_path, 'wb') as f:
                total = int(resp.headers.get('Content-Length', 0))
                with downloads_lock:
                    downloads[dl_id]['total'] = total
                    save_downloads()
                buf_size = 1024 * 1024
                received = 0
                while True:
                    chunk = resp.read(buf_size)
                    if not chunk:
                        break
                    f.write(chunk)
                    received += len(chunk)
                    elapsed = max(0.1, time.time() - t0)
                    with downloads_lock:
                        downloads[dl_id]['received'] = received
                        downloads[dl_id]['speed_mb_s'] = round((received / elapsed) / 1e6, 2)
            os.replace(part_path, dest_path)

            # For .strata packs, also fetch lightweight sibling tokenizer/config companion files if present.
            if d.format == 'strata' and rel_raw.lower().endswith('.strata'):
                try:
                    tree = http_json('https://huggingface.co/api/models/' + d.repo + '/tree/main?recursive=true&expand=false', timeout=20)
                    for entry in tree:
                        if entry.get('type', 'file') != 'file':
                            continue
                        comp_rel = entry.get('path', '')
                        comp_sz = int(entry.get('size') or 0)
                        if not _is_strata_companion_file(comp_rel, comp_sz):
                            continue
                        comp_p = Path(comp_rel)
                        if comp_p.is_absolute() or '..' in comp_p.parts:
                            continue
                        comp_target = (dest_dir / comp_p).resolve()
                        if not comp_target.is_relative_to(dest_dir.resolve()) or comp_target.is_file():
                            continue
                        comp_target.parent.mkdir(parents=True, exist_ok=True)
                        comp_part = comp_target.with_name(comp_target.name + '.part')
                        comp_url = f"https://huggingface.co/{d.repo}/resolve/main/{urllib.parse.quote(comp_rel, safe='/')}"
                        comp_req = urllib.request.Request(comp_url, headers={'User-Agent': 'llmCode/1.0'})
                        with urllib.request.urlopen(comp_req, timeout=30, context=get_ssl_context()) as cr, open(comp_part, 'wb') as cf:
                            while True:
                                cchunk = cr.read(262144)
                                if not cchunk:
                                    break
                                cf.write(cchunk)
                        os.replace(comp_part, comp_target)
                except Exception:
                    pass

            with downloads_lock:
                downloads[dl_id]['state'] = 'complete'
                downloads[dl_id]['completed'] = datetime.now().isoformat()
                save_downloads()
        except Exception as e:
            with downloads_lock:
                downloads[dl_id]['state'] = 'error'
                downloads[dl_id]['error'] = str(e)
                save_downloads()

    t = threading.Thread(target=worker, daemon=True)
    t.start()
    return {'ok': True, 'id': dl_id, 'message': 'Download started in background'}


@app.get('/api/downloads')
def list_downloads():
    with downloads_lock:
        return {'downloads': list(downloads.values())}


@app.get('/api/settings')
def get_settings():
    return load_settings()


def _allowed_workspace_roots() -> List[Path]:
    """Returns allowed base roots for directory browsing and RAG indexing."""
    roots = [HOME.resolve(), REPO_ROOT.resolve()]
    extra = os.environ.get('LLMCODE_WORKSPACE_ROOTS', '').strip()
    if extra:
        for item in extra.split(os.pathsep):
            if item.strip():
                try:
                    roots.append(Path(item.strip()).expanduser().resolve())
                except Exception:
                    pass
    return roots


def _safe_workspace_dir(raw_dir: str) -> Path:
    """Validates that a workspace directory exists and sits within an allowed root."""
    target = Path(raw_dir).expanduser().resolve()
    if not target.is_dir():
        raise HTTPException(400, f'Workspace directory does not exist: {target}')
    if not any(target == r or target.is_relative_to(r) for r in _allowed_workspace_roots()):
        raise HTTPException(403, f'Workspace directory outside allowed roots: {target}')
    return target


@app.post('/api/rag/index')
def api_rag_index(req: RAGIndexRequest):
    """Indexes the specified workspace directory into config/rag_index.json & config/rag_context.md."""
    target = _safe_workspace_dir(req.project_dir or load_settings().get('last_project_dir', str(REPO_ROOT)))
    res = index_workspace(target)
    append_log(f"[RAG] Indexed {res['file_count']} files ({res['chunk_count']} chunks) in {target}")
    return res


@app.post('/api/rag/query')
def api_rag_query(req: RAGQueryRequest):
    """Retrieves top relevant workspace chunks for a query and updates config/rag_context.md."""
    target = _safe_workspace_dir(req.project_dir or load_settings().get('last_project_dir', str(REPO_ROOT)))
    ctx_file = generate_rag_context_file(target, query=req.query, top_k=req.top_k)
    chunks = retrieve_chunks(query=req.query, top_k=req.top_k, project_dir=target)
    return {
        'ok': True,
        'project_dir': str(target),
        'query': req.query,
        'chunks': chunks,
        'context_file': str(ctx_file),
    }


@app.get('/api/directories')
def list_directories(base: str = ''):
    roots = _allowed_workspace_roots()
    if base:
        cand = Path(base).expanduser().resolve()
        if not cand.is_dir() or not any(cand == r or cand.is_relative_to(r) for r in roots):
            raise HTTPException(403, 'Directory outside allowed workspace roots')
        current = cand
    else:
        current = HOME.resolve()
    dirs = []
    try:
        for entry in os.scandir(current):
            if entry.is_dir(follow_symlinks=False) and not entry.name.startswith('.'):
                dirs.append({'name': entry.name, 'path': entry.path})
    except PermissionError:
        pass
    dirs.sort(key=lambda d: d['name'].lower())
    parent_allowed = any(current.parent == r or current.parent.is_relative_to(r) for r in roots)
    return {
        'current': str(current),
        'parent': str(current.parent) if (current.parent != current and parent_allowed) else str(current),
        'directories': dirs,
    }


@app.get('/api/harness/status')
def all_harness_status():
    global harness_procs, opencode_proc
    cfg = sync_config()
    agents_cfg = cfg.get('agents', {})
    res = {}
    for hid, hobj in HARNESSES.items():
        procs = harness_procs.setdefault(hid, [])
        legacy = opencode_proc if hid == 'opencode' else None
        alive_procs = _prune_agent_procs(procs, legacy)
        harness_procs[hid] = alive_procs
        running = len(alive_procs) > 0
        found_bin = agents_cfg.get(hid)
        res[hid] = {
            'id': hid,
            'label': hobj.label,
            'api_style': hobj.api_style,
            'running': running,
            'pid': alive_procs[-1]['pid'] if running else None,
            'session_count': len(alive_procs),
            'installed': bool(found_bin),
            'binary': found_bin,
            'active_sessions': [
                {'pid': s['pid'], 'project_dir': s.get('project_dir', ''), 'started_at': s.get('started_at', '')}
                for s in alive_procs
            ],
        }
    return {
        'harnesses': res,
        'proxy': proxy_status(),
        'terminal': detect_terminal(),
    }


@app.get('/api/harness/{harness_id}/status')
def harness_status(harness_id: str):
    if harness_id not in HARNESSES:
        raise HTTPException(400, f"Unknown harness '{harness_id}'")
    st = all_harness_status()
    return {**st['harnesses'][harness_id], 'terminal': st['terminal']}


@app.get('/api/opencode/status')
def opencode_status():
    return harness_status('opencode')


def ensure_git_ignored(project_dir: Path, filename: str = 'opencode.json') -> None:
    """Ensures configuration files with local paths or tokens are gitignored in the project directory."""
    git_dir = project_dir / '.git'
    gitignore_file = project_dir / '.gitignore'
    if git_dir.is_dir() or gitignore_file.is_file():
        existing = ''
        if gitignore_file.is_file():
            try:
                existing = gitignore_file.read_text(encoding='utf-8')
            except Exception:
                existing = ''
        lines = [line.strip() for line in existing.splitlines()]
        if filename not in lines and f'/{filename}' not in lines:
            prefix = '\n' if existing and not existing.endswith('\n') else ''
            try:
                with open(gitignore_file, 'a', encoding='utf-8') as f:
                    f.write(f"{prefix}{filename}\n")
            except Exception:
                pass


GLOBAL_OPENCODE_CONFIG = HOME / '.config' / 'opencode' / 'opencode.jsonc'


def write_opencode_config(
    project_dir: Optional[Path],
    alias: str,
    port: int,
    rag_context_file: Optional[Path] = None,
    context_limit: Optional[int] = None,
    mcp_servers: Optional[Dict[str, Dict[str, Any]]] = None,
) -> Path:
    """Delegates to `src.common.harness_config.write_opencode_config` using app's HOME/GLOBAL_OPENCODE_CONFIG."""
    return _write_opencode_config(
        project_dir, alias, port,
        rag_context_file=rag_context_file,
        context_limit=context_limit,
        mcp_servers=mcp_servers,
        config_path=GLOBAL_OPENCODE_CONFIG,
        home=HOME,
    )


def launch_harness_by_id(harness_id: str, params: HarnessLaunch) -> Dict[str, Any]:
    """Auto-start backend server if needed, configure harness, then spawn CLI in terminal."""
    global harness_procs, opencode_proc, proc, log_handle

    if harness_id not in HARNESSES:
        raise HTTPException(400, f"Unknown harness '{harness_id}'. Choose one of: {', '.join(HARNESSES)}")

    project = Path(params.project_dir).expanduser().resolve()
    if not project.is_dir():
        raise HTTPException(400, f'Project directory does not exist: {project}')

    terminal = detect_terminal()
    if not terminal:
        raise HTTPException(400, 'No supported terminal emulator found')

    std_alias = get_standard_alias(params.backend)
    if not params.alias or params.alias in ('local-qwen', 'llamacpp', 'unsloth', 'strata', 'basalt', 'mlx', 'koboldcpp', 'ollama'):
        params.alias = std_alias

    auto_started_proc = None
    auto_started_gen: Optional[int] = None
    with lock:
        health = server_health()
        if health is None and not alive():
            model_path = params.model_path or load_settings().get('last_model_path', '')
            if not model_path:
                raise HTTPException(400, 'No model selected and no last-used model found. Pick a model first.')
            path = safe_model_path(model_path, backend=params.backend)
            auto_started_gen = next_deploy_generation()
            launch_backend_process(params.backend, path, params)
            auto_started_proc = proc

    if auto_started_proc is not None:
        # P1-23: wait for bounded /health readiness before probing native endpoints or starting LiteLLM proxy.
        _wait_engine_ready(auto_started_proc, auto_started_gen)

    params.project_dir = str(project)  # resolved absolute path persisted by the shared settings helper
    _persist_deploy_settings(params, model_path_override=params.model_path or load_settings().get('last_model_path', ''))

    rag_file = None
    if params.rag_enabled:
        # P1-9: harness-launch indexing must respect the same allowed-workspace-root confinement as /api/rag/*.
        index_workspace(_safe_workspace_dir(str(project)))
        rag_file = RAG_CONTEXT_FILE

    cfg = sync_config()
    curr_api_key = get_current_api_key()
    warning_msg = None
    procs = harness_procs.setdefault(harness_id, [])

    active_info = runtime_state.get('active') or {}
    active_backend = active_info.get('backend', params.backend)
    is_loopback_proxied = active_backend in ('mlx', 'unsloth', 'basalt')
    upstream_model = active_info.get('upstream_model') if active_backend in ('mlx', 'unsloth') else None
    proxy_bind = '0.0.0.0' if (is_loopback_proxied and active_info.get('lan_access')) else '127.0.0.1'

    if harness_id == 'opencode':
        oc_port = PORT
        if is_loopback_proxied:
            ensure_litellm_proxy(f'http://127.0.0.1:{PORT}', PORT, params.alias, curr_api_key, upstream_model=upstream_model, bind_host=proxy_bind)
            oc_port = PORT + PROXY_PORT_OFFSET
        write_opencode_config(project, params.alias, oc_port, rag_context_file=rag_file, context_limit=params.context)
        oc_bin = cfg.get('agents', {}).get('opencode') or 'npx @opencode/cli@latest'
        cmd = _quote_bin(oc_bin) + ' --auto'
        if params.restore_history:
            if params.session_id.strip():
                cmd += f' --session {params.session_id.strip()}'
            else:
                cmd += ' --continue'
        # P1-16: scope the skills-suppression env var to the spawned terminal session instead of leaking it
        # into this server process's os.environ (which would affect every unrelated child we later spawn).
        h_proc = spawn_in_terminal(_env_prefix({'OPENCODE_DISABLE_CLAUDE_CODE_SKILLS': '1'}) + cmd, cwd=project, title="OpenCode v2 CLI")
        opencode_proc = h_proc

    elif harness_id == 'claude':
        claude_bin = cfg.get('agents', {}).get('claude')
        if not claude_bin:
            raise HTTPException(400, 'Claude Code binary not found in venv or PATH. Run setup first.')
        base_url, ep_mode = resolve_base_url('anthropic', PORT, params.alias, curr_api_key, upstream_model=upstream_model, bind_host=proxy_bind)
        warning_msg = context_warning('claude', params.context)
        write_claude_settings(HOME, base_url, params.alias, context=params.context)
        write_claude_mcp_config(HOME)
        cmd = build_launch_command(
            'claude',
            claude_bin,
            params.alias,
            base_url,
            restore=params.restore_history,
            session_id=params.session_id,
            key_file=API_KEY_FILE,
        )
        h_proc = spawn_in_terminal(cmd, cwd=project, title="Claude Code CLI")

    elif harness_id == 'codex':
        codex_bin = cfg.get('agents', {}).get('codex')
        if not codex_bin:
            raise HTTPException(400, 'Codex binary not found in venv or PATH. Run setup first.')
        base_url, ep_mode = resolve_base_url('responses', PORT, params.alias, curr_api_key, upstream_model=upstream_model, bind_host=proxy_bind)
        warning_msg = context_warning('codex', params.context)
        # C3: direct merge into ~/.codex/config.toml root keys + [model_providers.llmcode]; no profile/shim.
        write_codex_default_config(HOME, base_url, params.alias, context=params.context)
        cmd = build_launch_command(
            'codex',
            codex_bin,
            params.alias,
            base_url,
            restore=params.restore_history,
            session_id=params.session_id,
            key_file=API_KEY_FILE,
        )
        h_proc = spawn_in_terminal(cmd, cwd=project, title="Codex CLI")

    procs[:] = _prune_agent_procs(procs)
    procs.append({
        'pid': h_proc.pid,
        'proc': h_proc,
        'project_dir': str(project),
        'started_at': datetime.now().isoformat(timespec='seconds'),
    })

    label = HARNESSES[harness_id].label
    msg = f'{label} launching in terminal (model: {params.alias}).'
    if warning_msg:
        msg += f' Warning: {warning_msg}'

    return {
        'ok': True,
        'harness': harness_id,
        'message': msg,
        'warning': warning_msg,
        'terminal': terminal,
        'project_dir': str(project),
        'pid': h_proc.pid,
        'session_count': len(procs),
    }


@app.post('/api/harness/{harness_id}/launch')
def launch_harness_endpoint(harness_id: str, params: HarnessLaunch):
    params.harness = harness_id
    return launch_harness_by_id(harness_id, params)


@app.post('/api/opencode/launch')
def launch_opencode(params: OpenCodeLaunch):
    return launch_harness_by_id('opencode', params)


_sequence_state: Dict[str, Any] = {
    'running': False,
    'last_run': None,
}


def run_parallel_sequence(req: SequenceRunRequest) -> Dict[str, Any]:
    """Executes a fan-out / fan-in batch of prompts concurrently across active backend slots."""
    active_info = runtime_state.get('active') or {}
    st = load_settings()
    slot_budget = int(active_info.get('parallel') or st.get('last_parallel', 1) or 1)
    concurrency = max(1, min(32, int(req.max_concurrency) if req.max_concurrency > 0 else slot_budget))
    alias = active_info.get('alias') or st.get('last_alias', 'llamacpp') or 'llamacpp'
    request_model = (active_info.get('upstream_model') or alias) if active_info.get('backend') in ('mlx', 'unsloth') else alias
    default_temp = float(active_info.get('temp', st.get('last_temp', 0.2)))
    api_key = get_current_api_key()

    run_id = f"seq-{uuid.uuid4().hex[:8]}"
    started_ts = time.time()
    cancel_event = threading.Event()

    _sequence_state['running'] = True
    append_log(f"[SEQUENCE {run_id}] Starting {len(req.items)} tasks (concurrency={concurrency}, policy={req.join_policy})")

    def _run_item(idx: int, item: SequenceTaskItem) -> Dict[str, Any]:
        item_id = item.id.strip() or f"task-{idx + 1}"
        t0 = time.time()
        if cancel_event.is_set():
            return {
                'id': item_id,
                'index': idx,
                'status': 'cancelled',
                'content': '',
                'error': 'Cancelled by all_required fail-fast policy',
                'latency_ms': 0,
            }
        messages = []
        if item.system.strip():
            messages.append({'role': 'system', 'content': item.system.strip()})
        messages.append({'role': 'user', 'content': item.prompt})
        payload = {
            'model': request_model,
            'messages': messages,
            'max_tokens': item.max_tokens,
            'temperature': item.temp if item.temp is not None else default_temp,
            'stream': False,
        }
        headers = {'Content-Type': 'application/json'}
        if api_key:
            headers['Authorization'] = f'Bearer {api_key}'
        url = f'http://127.0.0.1:{PORT}/v1/chat/completions'
        try:
            http_req = urllib.request.Request(
                url,
                data=json.dumps(payload).encode('utf-8'),
                headers=headers,
                method='POST',
            )
            with urllib.request.urlopen(http_req, timeout=req.timeout_sec) as resp:
                body = json.loads(resp.read(10_000_000))
            choices = body.get('choices') or []
            msg = (choices[0].get('message') or {}) if choices else {}
            content = msg.get('content') or (choices[0].get('text') if choices else '') or ''
            usage = body.get('usage') or {}
            return {
                'id': item_id,
                'index': idx,
                'status': 'ok',
                'content': content,
                'usage': usage,
                'error': None,
                'latency_ms': int((time.time() - t0) * 1000),
            }
        except Exception as e:
            if req.join_policy == 'all_required':
                cancel_event.set()
            return {
                'id': item_id,
                'index': idx,
                'status': 'error',
                'content': '',
                'error': str(e),
                'latency_ms': int((time.time() - t0) * 1000),
            }

    results: List[Optional[Dict[str, Any]]] = [None] * len(req.items)
    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
        future_map = {
            pool.submit(_run_item, idx, item): idx
            for idx, item in enumerate(req.items)
        }
        for fut in concurrent.futures.as_completed(future_map):
            idx = future_map[fut]
            try:
                res = fut.result()
            except Exception as e:
                res = {
                    'id': req.items[idx].id or f"task-{idx + 1}",
                    'index': idx,
                    'status': 'error',
                    'content': '',
                    'error': str(e),
                    'latency_ms': 0,
                }
            results[idx] = res
            if res['status'] == 'error' and req.join_policy == 'all_required':
                cancel_event.set()
                for pending_fut in future_map:
                    if not pending_fut.done():
                        pending_fut.cancel()

    final_items: List[Dict[str, Any]] = []
    ok_count = 0
    err_count = 0
    cancelled_count = 0
    for idx, r in enumerate(results):
        if r is None:
            r = {
                'id': req.items[idx].id or f"task-{idx + 1}",
                'index': idx,
                'status': 'cancelled',
                'content': '',
                'error': 'Cancelled before execution',
                'latency_ms': 0,
            }
        if r['status'] == 'ok':
            ok_count += 1
        elif r['status'] == 'cancelled':
            cancelled_count += 1
        else:
            err_count += 1
        final_items.append(r)

    if err_count == 0 and cancelled_count == 0:
        verdict = 'completed'
    elif req.join_policy == 'all_required':
        verdict = 'contained_failure'
    elif ok_count > 0:
        verdict = 'degraded'
    else:
        verdict = 'failed'

    total_ms = int((time.time() - started_ts) * 1000)
    summary = {
        'ok': verdict in ('completed', 'degraded'),
        'run_id': run_id,
        'verdict': verdict,
        'join_policy': req.join_policy,
        'concurrency': concurrency,
        'total_items': len(final_items),
        'succeeded': ok_count,
        'failed': err_count,
        'cancelled': cancelled_count,
        'total_latency_ms': total_ms,
        'completed_at': datetime.now().isoformat(timespec='seconds'),
        'results': final_items,
    }
    _sequence_state['running'] = False
    _sequence_state['last_run'] = summary
    append_log(f"[SEQUENCE {run_id}] Verdict={verdict} (ok={ok_count}, err={err_count}, cancelled={cancelled_count}, {total_ms}ms)")
    return summary


@app.post('/api/sequence/run')
def api_sequence_run(req: SequenceRunRequest):
    """Runs a batch of prompts in parallel across active server slots."""
    return run_parallel_sequence(req)


@app.get('/api/sequence/status')
def api_sequence_status():
    """Returns current parallel sequence execution status and most recent run summary."""
    active_info = runtime_state.get('active') or {}
    st = load_settings()
    return {
        'running': _sequence_state['running'],
        'parallel_slots': int(active_info.get('parallel') or st.get('last_parallel', 1) or 1),
        'effective_context': int(active_info.get('effective_context') or st.get('last_context', 8192)),
        'last_run': _sequence_state['last_run'],
    }
