"""
Resolves which local base URL a harness should use.

Why: llama.cpp's llama-server serves `/v1/messages` (Anthropic) and `/v1/responses` (OpenAI Responses)
natively, but unsloth/mlx/strata/basalt and older llama.cpp builds may only speak chat completions. We probe the
engine first and only pay for a LiteLLM translation proxy when the native route is missing.
"""
import json
import os
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from src.common.paths import CONFIG_DIR, LOG_DIR, REPO_ROOT, no_window_kwargs
from src.common.process import clear_role_pid, get_process_create_time, kill_process_tree, register_role_pid

PROXY_PORT_OFFSET = 100
PROXY_CONFIG_FILE = CONFIG_DIR / 'litellm_proxy.yaml'
PROXY_LOG_FILE = LOG_DIR / 'litellm-proxy.log'

_lock = threading.Lock()
_proxy: Dict[str, Any] = {'proc': None, 'signature': None, 'port': None, 'bind_host': '127.0.0.1'}


def probe_native(engine_url: str, style: str, alias: str, api_key: str, timeout: float = 60.0) -> bool:
    """Sends a 1-token request to the native route; any 2xx means the engine handles the protocol itself."""
    if style == 'anthropic':
        # Multi-turn probe: Claude Code sends mid-turn system messages (<system-reminder>, environment context).
        # Engines whose chat templates forbid mid-turn system messages (e.g. Qwen on llama-server) return 500,
        # which triggers the LiteLLM translation proxy that merges them into turn 0.
        path, body = '/v1/messages', {
            'model': alias,
            'max_tokens': 1,
            'system': 'ping',
            'messages': [
                {'role': 'user', 'content': 'ping'},
                {'role': 'system', 'content': 'ping-sys'},
            ],
        }
    elif style == 'responses':
        path, body = '/v1/responses', {'model': alias, 'max_output_tokens': 16, 'input': 'ping'}
    else:
        return True
    key_str = api_key or ''
    req = urllib.request.Request(
        engine_url.rstrip('/') + path,
        data=json.dumps(body).encode(),
        headers={'Content-Type': 'application/json', 'Authorization': f'Bearer {key_str}', 'x-api-key': key_str,
                 'anthropic-version': '2023-06-01'},
        method='POST',
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return 200 <= r.status < 300
    except (urllib.error.URLError, TimeoutError, OSError):
        return False


def _proxy_yaml(engine_url: str, alias: str, upstream_model: Optional[str] = None) -> str:
    """LiteLLM config exposing the alias plus a `*` catch-all so harness-internal model names still route locally."""
    target_model = upstream_model or alias
    entries = []
    for name in (alias, '*'):
        entries.append(
            f'  - model_name: {json.dumps(name)}\n'
            f'    litellm_params:\n'
            f'      model: {json.dumps("openai/" + target_model)}\n'
            f'      api_base: {json.dumps(engine_url.rstrip("/") + "/v1")}\n'
            f'      api_key: os.environ/LLMCODE_ENGINE_KEY\n'
            f'    model_info:\n'
            f'      supports_xhigh_reasoning_effort: true\n'
            f'      reasoning_effort_levels:\n'
            f'        - low\n'
            f'        - medium\n'
            f'        - xhigh\n'
        )
    return (
        'model_list:\n' + ''.join(entries) +
        'litellm_settings:\n'
        '  drop_params: true\n'
        '  callbacks:\n'
        '    - src.common.litellm_hooks.proxy_effort_hook\n'
        'general_settings:\n'
        '  master_key: os.environ/LLMCODE_ENGINE_KEY\n'
        '  dangerously_permit_weak_or_unset_master_key: true\n'
    )


def _litellm_bin() -> Path:
    bin_dir = Path(sys.executable).parent
    return bin_dir / ('litellm.exe' if sys.platform == 'win32' else 'litellm')


def ensure_litellm_proxy(
    engine_url: str,
    engine_port: int,
    alias: str,
    api_key: Optional[str],
    upstream_model: Optional[str] = None,
    bind_host: str = '127.0.0.1',
) -> str:
    """Starts (or reuses) a LiteLLM proxy on engine_port+100; restarts when alias/engine/key/model/host change."""
    port = engine_port + PROXY_PORT_OFFSET
    key_str = api_key or ''
    target_model = upstream_model or alias
    host = '0.0.0.0' if bind_host == '0.0.0.0' else '127.0.0.1'
    signature: Tuple[str, str, str, str, int, str] = (engine_url, alias, target_model, key_str, port, host)
    with _lock:
        p = _proxy['proc']
        if p is not None and p.poll() is None and _proxy['signature'] == signature:
            return f'http://127.0.0.1:{port}'
        _stop_locked()
        exe = _litellm_bin()
        if not exe.is_file():
            raise RuntimeError('LiteLLM proxy not installed in .venv; rerun setup (litellm[proxy]).')
        import tempfile
        PROXY_CONFIG_FILE.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_cfg = tempfile.mkstemp(prefix='.litellm_proxy.', suffix='.tmp', dir=str(PROXY_CONFIG_FILE.parent))
        try:
            with os.fdopen(fd, 'w', encoding='utf-8') as tf:
                tf.write(_proxy_yaml(engine_url, alias, upstream_model=target_model))
            os.replace(tmp_cfg, PROXY_CONFIG_FILE)
        except Exception:
            try:
                Path(tmp_cfg).unlink(missing_ok=True)
            except Exception:
                pass
            raise
        PROXY_LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
        existing_pypath = os.environ.get('PYTHONPATH', '')
        pypath = f'{REPO_ROOT}{os.pathsep}{existing_pypath}' if existing_pypath else str(REPO_ROOT)
        env = {
            **os.environ,
            'PYTHONPATH': pypath,
            'PYTHONUTF8': '1',
            'PYTHONIOENCODING': 'utf-8',
            'LLMCODE_ENGINE_KEY': key_str,
            'LITELLM_MASTER_KEY': key_str,
            'LITELLM_DANGEROUSLY_PERMIT_WEAK_OR_UNSET_MASTER_KEY': 'true',
            # LiteLLM >=1.10x routes openai/ Anthropic traffic via /v1/responses, which skips the
            # system-message merge that Qwen-style templates need; force chat/completions.
            'LITELLM_USE_CHAT_COMPLETIONS_URL_FOR_ANTHROPIC_MESSAGES': 'true',
        }
        with open(PROXY_LOG_FILE, 'a', encoding='utf-8') as log:
            proc_ref = subprocess.Popen(
                [str(exe), '--config', str(PROXY_CONFIG_FILE), '--host', host, '--port', str(port)],
                stdout=log, stderr=subprocess.STDOUT, env=env, start_new_session=(sys.platform != 'win32'),
                **no_window_kwargs(),
            )
        _proxy['proc'] = proc_ref
        _proxy['signature'] = signature
        _proxy['port'] = port
        _proxy['bind_host'] = host
    # C1: record proxy ownership so stop paths can verify (pid, create_time) before killing.
    if isinstance(getattr(proc_ref, 'pid', None), int):
        register_role_pid('proxy', proc_ref.pid, get_process_create_time(proc_ref.pid), exe=str(exe), port=port, host=host)
    try:
        _wait_ready(port, proc_ref)
    except Exception as exc:
        # A proxy that never became healthy is worse than none: kill it and surface the failure.
        stop_litellm_proxy()
        _log_proxy_error(f'proxy failed readiness on port {port}: {exc}')
        raise
    return f'http://127.0.0.1:{port}'


def _log_proxy_error(message: str) -> None:
    """Best-effort error trail for proxy failures; prefers the dashboard's append_log but never fails on it."""
    try:
        from src.LLMServer.app import append_log
        append_log(f'[litellm-proxy] {message}')
    except Exception:
        pass


def _wait_ready(port: int, proc_ref: Optional[subprocess.Popen] = None, timeout: float = 60.0) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        p = proc_ref if proc_ref is not None else _proxy['proc']
        if p is None or p.poll() is not None:
            raise RuntimeError(f'LiteLLM proxy exited early; see {PROXY_LOG_FILE}')
        try:
            with urllib.request.urlopen(f'http://127.0.0.1:{port}/health/liveliness', timeout=2):
                return
        except Exception:
            time.sleep(0.5)
    # Timeout: kill the stalled child so it cannot hold the port or retry with a stale key.
    if proc_ref is not None and isinstance(getattr(proc_ref, 'pid', None), int):
        try:
            kill_process_tree(proc_ref.pid)
        except Exception:
            pass
    raise RuntimeError(f'LiteLLM proxy not ready on port {port} after {int(timeout)}s; see {PROXY_LOG_FILE}')


def _stop_locked() -> None:
    p = _proxy['proc']
    if p is not None and p.poll() is None:
        pid = getattr(p, 'pid', None)
        kill_process_tree(pid)
        try:
            # Reap the child so it does not linger as a zombie holding port/log handles.
            p.wait(timeout=3)
        except Exception:
            pass
    if p is not None:
        clear_role_pid('proxy')
    _proxy.update(proc=None, signature=None, port=None, bind_host='127.0.0.1')


def stop_litellm_proxy() -> None:
    """Stops the proxy; called when the engine stops so no orphan keeps the old API key."""
    with _lock:
        _stop_locked()


def proxy_status() -> Dict[str, Any]:
    with _lock:
        p = _proxy['proc']
        running = p is not None and p.poll() is None
        return {'running': running, 'port': _proxy['port'] if running else None, 'bind_host': _proxy.get('bind_host', '127.0.0.1') if running else None}


def resolve_base_url(
    style: str,
    engine_port: int,
    alias: str,
    api_key: str,
    upstream_model: Optional[str] = None,
    bind_host: str = '127.0.0.1',
) -> Tuple[str, str]:
    """Returns (base_url, mode) where mode is 'native' or 'proxy'."""
    engine_url = f'http://127.0.0.1:{engine_port}'
    if upstream_model is None and probe_native(engine_url, style, alias, api_key):
        return engine_url, 'native'
    if upstream_model is None and bind_host == '127.0.0.1':
        return ensure_litellm_proxy(engine_url, engine_port, alias, api_key), 'proxy'
    return ensure_litellm_proxy(engine_url, engine_port, alias, api_key, upstream_model=upstream_model, bind_host=bind_host), 'proxy'
