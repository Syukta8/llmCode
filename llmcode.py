#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
llmCode - Unified Cross-Platform Local LLM CLI Runner
Provides a single interface for setup, downloading, serving, dashboard
daemon lifecycle, and stopping services across Windows, Linux, and macOS.
"""
import argparse
import json
import os
import re
import secrets
import shlex
import shutil
import subprocess
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path, PurePosixPath

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.common.paths import (
    AGENT_ENV_FILE,
    API_KEY_FILE,
    CONFIG_FILE,
    DAEMON_LOG_FILE,
    DASH_TOKEN_FILE,
    DEPLOY_STATE_FILE,
    LOG_FILE,
    MODEL_DIR,
    PID_FILE,
    discover_agents,
    apply_blackwell_long_context_guards,
    build_binary_env,
    get_llama_server_binary,
    get_mlx_python,
    get_unsloth_cli,
    get_unsloth_studio_dir,
    is_apple_silicon,
    is_blackwell_gpu,
    sync_config,
    write_secret,
)
from src.common.process import (
    _env_prefix,
    _quote_bin,
    clear_role_pid,
    is_pid_alive,
    register_role_pid,
    role_running,
    spawn_in_terminal,
    stop_all_services,
)
from src.common.dflash import (
    DFLASH_FAMILY_SPEC_TYPES,
    find_sibling_dflash_draft,
    is_dflash_sidecar_name,
    resolve_dflash_spec_type,
)
from src.common.ssl_utils import get_ssl_context


def sanitize_system_path() -> None:
    """
    Filters out inaccessible, non-existent, or untrusted mount/junction points
    from os.environ['PATH'] to prevent OSError [WinError 448] on Windows.
    """
    raw_path = os.environ.get("PATH", "")
    if not raw_path:
        return
    valid_parts = []
    for part in raw_path.split(os.pathsep):
        part = part.strip()
        if not part:
            continue
        try:
            p = Path(part)
            if p.is_dir():
                valid_parts.append(part)
        except OSError:
            continue
    os.environ["PATH"] = os.pathsep.join(valid_parts)


def get_python_exe() -> str:
    """Returns path to virtualenv python if available, else sys.executable."""
    venv_dir = REPO_ROOT / 'src' / 'LLMServer' / '.venv'
    if os.name == 'nt':
        vpy = venv_dir / 'Scripts' / 'python.exe'
    else:
        vpy = venv_dir / 'bin' / 'python3'
    if vpy.is_file():
        return str(vpy)
    return sys.executable


def _is_dash_healthy(port: int) -> bool:
    """Checks if llm-dash HTTP endpoint responds on 127.0.0.1:port."""
    try:
        url = f"http://127.0.0.1:{port}/api/health"
        req = urllib.request.Request(url, headers={'User-Agent': 'llmCode-CLI/1.0'})
        with urllib.request.urlopen(req, timeout=1.5) as r:
            return r.status == 200
    except Exception:
        return False


def _open_browser(url: str):
    """Opens URL in the user's default browser across Windows, macOS, and Linux."""
    try:
        if os.name == 'nt':
            os.startfile(url)  # type: ignore[attr-defined]
            return
        elif sys.platform == 'darwin':
            subprocess.Popen(['open', url], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            return
        else:
            for cmd in ('xdg-open', 'sensible-browser'):
                if shutil.which(cmd):
                    subprocess.Popen([cmd, url], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                    return
        import webbrowser
        webbrowser.open(url)
    except Exception:
        pass


def cmd_setup(args):
    """Setup Python environment, compile/download backend binaries, install CLI agents, and sync config.json."""
    if getattr(args, 'uninstall', False):
        from src.build.setup_binaries import uninstall_all
        rm_models = getattr(args, 'full', False) or getattr(args, 'remove_models', False)
        return 0 if uninstall_all(
            non_interactive=getattr(args, 'non_interactive', False),
            remove_models=rm_models,
        ) else 1

    print(f"=== llmCode Setup ({sys.platform}) ===")
    server_dir = REPO_ROOT / 'src' / 'LLMServer'
    venv_dir = server_dir / '.venv'

    if not venv_dir.is_dir():
        print(f"Creating Python virtual environment in {venv_dir}...")
        subprocess.run([sys.executable, '-m', 'venv', str(venv_dir)], check=True)

    py_exe = get_python_exe()
    print("Installing dashboard requirements...")
    subprocess.run([py_exe, '-m', 'pip', 'install', '--upgrade', 'pip', '-q', '--no-warn-script-location'], check=True)
    subprocess.run([py_exe, '-m', 'pip', 'install', '-q', '--no-warn-script-location', '-r', str(server_dir / 'requirements.txt')], check=True)

    from src.build.setup_binaries import main as run_binary_setup
    non_int = getattr(args, 'non_interactive', False) or getattr(args, 'yes', False)
    ok = run_binary_setup(non_interactive=non_int)

    sync_config(apply_hardware_defaults=True)
    if ok is False:
        print("\n[ERROR] Setup failed: one or more selected backend engines did not install.")
        return 1

    from src.build.deploy_state import save_deploy_state
    save_deploy_state(REPO_ROOT)
    print(f"\nSetup completed. Configuration saved to: {CONFIG_FILE}")
    return 0


def _reinstall_module_pip(py_exe: str, server_dir: Path):
    print("\n[Module: pip] Updating dashboard requirements...")
    subprocess.run([py_exe, '-m', 'pip', 'install', '-q', '--no-warn-script-location', '-r', str(server_dir / 'requirements.txt')], check=True)


def _reinstall_module_engines(non_interactive: bool) -> bool:
    from src.build.setup_binaries import main as run_engine_setup
    print("\n[Module: engines] Running backend engine setup...")
    return run_engine_setup(non_interactive=non_interactive) is not False


def _reinstall_module_agents(py_exe: str, non_interactive: bool):
    from src.build.setup_binaries import install_cli_agents, setup_opencode_orchestrator
    print("\n[Module: agents] Installing CLI coding agents in .venv...")
    selected = install_cli_agents(py_exe, non_interactive=non_interactive)
    if 'opencode' in selected:
        setup_opencode_orchestrator()


def _reinstall_module_configs(non_interactive: bool):
    from src.build.setup_binaries import setup_agent_configs
    print("\n[Module: configs] Configuring Claude Code and Codex...")
    setup_agent_configs(non_interactive=non_interactive)
    sync_config(apply_hardware_defaults=True)


def cmd_check_update(args):
    """
    Analyzes current git status / file differences against last deployment state
    and prompts user with a numbered menu to reinstall affected or selected modules.
    """
    from src.build.deploy_state import diff_components, save_deploy_state
    res = diff_components(REPO_ROOT)

    if not res['has_prior_state']:
        print("No prior deployment state found (config/deploy_state.json). Running full setup...")
        return cmd_setup(args)

    steps = res['steps']
    changed = res['changed_files']

    non_interactive = getattr(args, 'yes', False) or getattr(args, 'non_interactive', False)

    # Verify only selected coding agent harnesses are present in .venv on incremental runs
    from src.common.paths import get_selected_agents
    venv_dir = REPO_ROOT / 'src' / 'LLMServer' / '.venv'
    agents = discover_agents()
    selected = get_selected_agents()
    if 'opencode' in selected and not agents.get('opencode_installed'):
        from src.build.setup_binaries import _install_opencode_into_venv, setup_opencode_orchestrator
        print("OpenCode v2 (>= 2.0.0) not detected or legacy v1 present; upgrading to OpenCode v2 in .venv...")
        _install_opencode_into_venv(venv_dir, non_interactive=non_interactive)
        setup_opencode_orchestrator()
    for h_name in ('claude', 'codex'):
        if h_name in selected and not agents.get(f'{h_name}_installed'):
            from src.build.setup_binaries import _install_npm_harness
            _install_npm_harness(venv_dir, h_name, non_interactive=non_interactive)
    sync_config(apply_hardware_defaults=False)

    py_exe = get_python_exe()
    server_dir = REPO_ROOT / 'src' / 'LLMServer'

    if not steps and not changed:
        print("✓ All deployment components are up to date with repository state.")
        if non_interactive:
            save_deploy_state(REPO_ROOT)
            return 0
        ans = input("Do you want to reinstall any modules anyway? [y/N]: ").strip().lower()
        if ans not in ('y', 'yes'):
            save_deploy_state(REPO_ROOT)
            return 0
        choice = '2'
    else:
        print("=== llmCode Incremental Update Check ===")
        print(f"Detected {len(changed)} changed file(s):")
        for f in changed[:10]:
            print(f"  • {f}")
        if len(changed) > 10:
            print(f"  ... and {len(changed) - 10} more.")

        print(f"\nAffected update step(s): {', '.join(steps) if steps else 'None'}")

        if non_interactive:
            choice = '1'
        else:
            print("\nSelect an update action:")
            print("  [1] Reinstall all affected / changed modules (Recommended)")
            print("  [2] Select specific modules to reinstall")
            print("  [3] Full clean reinstall (re-run complete setup)")
            print("  [4] Skip reinstall")
            choice = input("Enter choice [1]: ").strip() or '1'

    engines_ok = True
    if choice == '3':
        print("\nRunning full setup from scratch...")
        return cmd_setup(args)
    elif choice == '4':
        print("\nReinstall skipped.")
        save_deploy_state(REPO_ROOT)
        return 0
    elif choice == '2':
        print("\nSelect modules to reinstall (comma-separated, e.g. 1,3 or 'all'):")
        print("  [1] Python dependencies (requirements.txt)")
        print("  [2] Backend engines (llama.cpp, unsloth, strata, basalt, mlx)")
        print("  [3] Coding agent CLIs (OpenCode, Claude, Codex in .venv)")
        print("  [4] Agent configurations (Claude settings.json, Codex TOML)")
        sub_input = input("Enter selection [1,4]: ").strip() or "1,4"
        sub_choices = set()
        if sub_input.lower() in ('all', 'a', '*'):
            sub_choices = {'1', '2', '3', '4'}
        else:
            for item in sub_input.replace(' ', ',').split(','):
                item = item.strip()
                if item:
                    sub_choices.add(item)
        if '1' in sub_choices:
            _reinstall_module_pip(py_exe, server_dir)
        if '2' in sub_choices:
            engines_ok = _reinstall_module_engines(non_interactive)
        if '3' in sub_choices:
            _reinstall_module_agents(py_exe, non_interactive)
        if '4' in sub_choices:
            _reinstall_module_configs(non_interactive)
    else:  # choice == '1'
        if 'full' in steps:
            print("\nCore setup script or CLI changed. Running full setup...")
            return cmd_setup(args)

        if 'pip' in steps:
            _reinstall_module_pip(py_exe, server_dir)

        if 'config_sync' in steps:
            print("\n[Step: config_sync] Synchronizing configuration database and paths...")
            sync_config(apply_hardware_defaults=True)
            _reinstall_module_configs(non_interactive)

        if 'desktop_entry' in steps:
            from src.build.setup_binaries import render_desktop_entry
            print("\n[Step: desktop_entry] Updating desktop application entry...")
            render_desktop_entry(REPO_ROOT)

        if 'engines' in steps:
            print("\n[Step: engines] Backend engine build scripts changed.")
            print("  Estimated time: Compiling from source may take several minutes; prebuilt binaries take < 1 min.")
            proceed = True
            if not non_interactive:
                ans = input("Re-run backend engine setup now? [y/N]: ").strip().lower()
                proceed = ans in ('y', 'yes')
            if proceed:
                engines_ok = _reinstall_module_engines(non_interactive)
            else:
                print("Skipping engine update.")

    if 'restart_dashboard' in steps:
        # C1/P0-1: dash liveness comes from the per-role PID registry (pid + create_time verified).
        is_running = role_running('dash')

        if is_running:
            print("\n[Step: restart_dashboard] Server or common modules changed and dashboard daemon is active.")
            restart = True
            if not non_interactive:
                ans = input("Restart dashboard services now to load updated code? [y/N]: ").strip().lower()
                restart = ans in ('y', 'yes')
            if restart:
                print("Restarting dashboard daemon...")
                cmd_stop(args)
                time.sleep(1)
                # P0-4: check-update's parser lacks dash attrs; supply a defensive Namespace (port 0 -> falls back to configured dash_port).
                cmd_dash(argparse.Namespace(port=0, host='127.0.0.1', daemon=True, no_browser=True))
            else:
                print("Dashboard restart skipped. Changes will take effect on next launch.")

    if not engines_ok:
        print("\n[ERROR] Update incomplete: backend engine setup failed.")
        return 1

    save_deploy_state(REPO_ROOT)
    print("\n✓ Incremental update completed successfully.")
    return 0


from src.common.binary_flags import (  # noqa: E402  (P0-9: single centralized blocklist/sanitizer, re-exported here)
    FORBIDDEN_CUSTOM_FLAGS as _CLI_FORBIDDEN_FLAGS,
    get_binary_supported_flags,
    parse_and_sanitize_custom_flags as _parse_safe_custom_flags,
)


def _is_valid_hf_repo(repo: str) -> bool:
    """Validates Hugging Face org/repo identifiers while blocking path traversal segments."""
    raw = (repo or '').strip()
    if not re.fullmatch(r'[a-zA-Z0-9][a-zA-Z0-9_.-]*/[a-zA-Z0-9][a-zA-Z0-9_.-]*', raw):
        return False
    org, name = raw.split('/', 1)
    return '..' not in org and '..' not in name


def _download_mlx_snapshot(repo: str, dest_dir: Path) -> int:
    """Downloads an HF MLX safetensors repository snapshot into dest_dir."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    print(f"Downloading MLX snapshot {repo} -> {dest_dir} ...")
    try:
        from huggingface_hub import snapshot_download
        snapshot_download(repo_id=repo, local_dir=str(dest_dir))
        print(f"Download complete: {dest_dir}")
        return 0
    except Exception:
        pass

    tree_url = f"https://huggingface.co/api/models/{repo}/tree/main?recursive=true&expand=false"
    req = urllib.request.Request(tree_url, headers={'User-Agent': 'llmCode/1.0'})
    with urllib.request.urlopen(req, timeout=25, context=get_ssl_context()) as resp:
        tree = json.loads(resp.read(3_000_000))
    items = [
        f.get('path', '')
        for f in tree
        if f.get('type', 'file') == 'file'
        and f.get('path', '').lower().endswith(('.safetensors', '.json', '.tiktoken', '.model', '.vocab', '.merges', '.py'))
        and not f.get('path', '').startswith('.')
    ]
    if not items:
        print(f"Error: No MLX model files found in {repo}.")
        return 1

    for rel_path in items:
        rel_clean = Path(rel_path)
        if rel_clean.is_absolute() or '..' in rel_clean.parts:
            continue
        target = (dest_dir / rel_clean).resolve()
        if not target.is_relative_to(dest_dir.resolve()):
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        part_path = target.with_name(target.name + '.part')
        url = f"https://huggingface.co/{repo}/resolve/main/{urllib.parse.quote(rel_path)}"
        print(f"  - {rel_path}")
        file_req = urllib.request.Request(url, headers={'User-Agent': 'llmCode/1.0'})
        with urllib.request.urlopen(file_req, timeout=30, context=get_ssl_context()) as resp, open(part_path, 'wb') as f:
            shutil.copyfileobj(resp, f)
        os.replace(part_path, target)

    print(f"Download complete: {dest_dir}")
    return 0


def cmd_download(args):
    """Download recommended models or Hugging Face GGUF / MLX repositories."""
    sync_config()
    fmt = getattr(args, 'format', 'auto') or 'auto'
    MLX_MODELS = {
        '4b': 'mlx-community/Qwen2.5-Coder-3B-Instruct-4bit',
        '7b': 'mlx-community/Qwen2.5-Coder-7B-Instruct-4bit',
        '14b': 'mlx-community/Qwen2.5-Coder-14B-Instruct-4bit',
    }
    MODELS = {
        '4b': ('Qwen/Qwen2.5-Coder-7B-Instruct-GGUF', 'qwen2.5-coder-7b-instruct-q4_k_m.gguf'),
        '7b': ('Qwen/Qwen2.5-Coder-7B-Instruct-GGUF', 'qwen2.5-coder-7b-instruct-q4_k_m.gguf'),
        '14b': ('Qwen/Qwen2.5-Coder-14B-Instruct-GGUF', 'qwen2.5-coder-14b-instruct-q4_0.gguf'),
    }

    is_snapshot = fmt in ('mlx', 'hf') or (
        fmt == 'auto'
        and not args.filename
        and (
            (args.repo and 'mlx' in args.repo.lower())
            or (re.fullmatch(r'[\w.-]+/[\w.-]+', args.model or '') and 'mlx' in args.model.lower())
        )
    )

    if is_snapshot:
        repo = args.repo or MLX_MODELS.get(args.model.lower(), args.model if _is_valid_hf_repo(args.model or '') else '')
        if not repo or not _is_valid_hf_repo(repo):
            print(f"Unknown HF/MLX preset '{args.model}'. Choose from: 4b, 7b, 14b, or pass --repo org/repo --format {fmt}.")
            return 1
        dest_dir = MODEL_DIR / repo.replace('/', '__')
        if (dest_dir / 'config.json').is_file() and any(dest_dir.glob('*.safetensors')):
            print(f"HF/MLX model already exists at: {dest_dir}")
            return 0
        return _download_mlx_snapshot(repo, dest_dir)

    repo, filename = MODELS.get(args.model.lower(), (args.repo, args.filename))
    if fmt in ('strata', 'basalt') and not repo and _is_valid_hf_repo(args.model or ''):
        repo = args.model.strip()
    if fmt in ('strata', 'basalt') and repo and not filename:
        # Discover available .strata / .basalt files in the HF repo so CLI users can pick or auto-select.
        try:
            tree_url = f"https://huggingface.co/api/models/{repo}/tree/main?recursive=true&expand=false"
            req = urllib.request.Request(tree_url, headers={'User-Agent': 'llmCode/1.0'})
            with urllib.request.urlopen(req, timeout=20, context=get_ssl_context()) as resp:
                tree = json.loads(resp.read(4_000_000))
            exts = ('.basalt',) if fmt == 'basalt' else ('.strata', '.gguf')
            candidates = [
                f.get('path', '') for f in tree
                if f.get('type', 'file') == 'file' and f.get('path', '').lower().endswith(exts)
                and not re.search(r'(?:^|[-_.])(vision|mtp)(?:[-_.]|$)', Path(f.get('path', '')).stem.lower())
            ]
            if len(candidates) == 1:
                filename = candidates[0]
            elif candidates:
                print(f"Multiple {fmt} files in {repo}; pass --filename <file>:")
                for c in candidates:
                    print(f"  - {c}")
                return 1
            else:
                print(f"No {fmt} model files found in {repo}.")
                return 1
        except Exception as e:
            print(f"Error listing {fmt} files in {repo}: {e}")
            return 1
    if not repo or not filename:
        print(f"Unknown preset '{args.model}'. Choose from: 4b, 7b, 14b, or pass --repo and --filename.")
        return 1
    # P1-22: HF repos commonly nest large GGUFs in subfolders; allow clean relative POSIX paths but reject
    # absolute paths, drive letters, backslashes, NUL bytes and any '..' component, then double-check containment.
    rel = (filename or '').strip()
    if not _is_valid_hf_repo(repo) or '\\' in rel or '\x00' in rel \
            or rel.startswith('/') or re.match(r'^[A-Za-z]:', rel) \
            or any(part == '..' for part in PurePosixPath(rel).parts):
        print("Error: Invalid Hugging Face repo ID or filename.")
        return 1

    repo_dir = MODEL_DIR / repo.replace('/', '__')
    dest = repo_dir / rel
    if not dest.resolve().is_relative_to(repo_dir.resolve()):
        print("Error: Filename escapes the destination directory.")
        return 1
    if dest.is_file() and dest.stat().st_size > 100_000_000:
        print(f"Model already exists at: {dest}")
        return 0

    dest.parent.mkdir(parents=True, exist_ok=True)
    url = f"https://huggingface.co/{repo}/resolve/main/{urllib.parse.quote(rel, safe='/')}"
    print(f"Downloading {repo} -> {dest} ...")

    try:
        from huggingface_hub import hf_hub_download
        # P1-22: repo_dir (not dest.parent) keeps subfolder filenames mapped 1:1 under the model directory.
        hf_hub_download(repo_id=repo, filename=rel, local_dir=str(repo_dir))
    except Exception:
        part_path = dest.with_name(dest.name + '.part')
        req = urllib.request.Request(url, headers={'User-Agent': 'llmCode/1.0'})
        with urllib.request.urlopen(req, timeout=30, context=get_ssl_context()) as resp, open(part_path, 'wb') as f:
            shutil.copyfileobj(resp, f)
        os.replace(part_path, dest)

    print(f"Download complete: {dest}")
    return 0


def _find_sibling_mmproj(model_path: Path):
    """Return sibling mmproj*.gguf path in model_path's directory, or None."""
    try:
        resolved = model_path.resolve()
        for cand in sorted(model_path.parent.glob('*.gguf')):
            if cand.is_file() and 'mmproj' in cand.name.lower() and cand.resolve() != resolved:
                return cand
    except Exception:
        pass
    return None


def _find_sibling_dspark(model_path: Path):
    """Return sibling dspark-*.gguf or dflash-*.gguf draft sidecar path in model_path's directory, or None."""
    sib = find_sibling_dflash_draft(model_path)
    return Path(sib['path']) if sib else None


_SPLIT_GGUF_RE = re.compile(r'^(?P<prefix>.+)-(?P<idx>\d{5})-of-(?P<total>\d{5})\.gguf$')


def _is_split_shard_extra(name: str) -> bool:
    """True for shards 2..N of a strictly-numbered split GGUF set (shard 1 stays launchable)."""
    m = _SPLIT_GGUF_RE.match(name or '')
    return bool(m and 1 < int(m.group('idx')) <= int(m.group('total')))


def _is_mtp_sidecar_file(name: str) -> bool:
    """True for `mtp-*.gguf` MTP weight sidecars that are never standalone launch targets."""
    low = (name or '').lower()
    return low.startswith('mtp-') and low.endswith('.gguf')


def _is_ple_sidecar_name(name: str) -> bool:
    """Return True if filename matches a standalone Engram/PLE sidecar (.gguf or .gguf_file)."""
    low = name.lower()
    if not (low.endswith('.gguf') or low.endswith('.gguf_file')):
        return False
    return 'engram' in low or low.startswith('ple-') or '-ple-' in low or '-ple.' in low


def _find_sibling_ple(model_path: Path):
    """Return sibling Engram/PLE sidecar (.gguf or .gguf_file) in model_path's directory, or None."""
    try:
        resolved = model_path.resolve()
        candidates = sorted(
            list(model_path.parent.glob('*.gguf')) + list(model_path.parent.glob('*.gguf_file')),
            key=lambda c: c.name.lower(),
        )
        for cand in candidates:
            if cand.is_file() and _is_ple_sidecar_name(cand.name) and cand.resolve() != resolved:
                return cand
    except Exception:
        pass
    return None


def _has_cli_flag(raw_args, flag: str) -> bool:
    """Return True if flag or flag=... is already present in raw_args."""
    return any(a == flag or a.startswith(f'{flag}=') for a in raw_args)


def _serve_mlx(args):
    """Serve a local MLX safetensors directory or HF repo ID via mlx_lm.server on Apple Silicon."""
    if not is_apple_silicon():
        print("Error: MLX backend requires Apple Silicon (macOS arm64).")
        return 1
    mlx_py = get_mlx_python()
    if not mlx_py.is_file():
        print(f"Error: mlx-lm not installed at {mlx_py}. Run 'python llmcode.py setup' first.")
        return 1

    host = getattr(args, 'host', '127.0.0.1')
    if host not in ('127.0.0.1', 'localhost', '::1'):
        print("Notice: mlx_lm.server has no built-in API key auth; forcing bind host to 127.0.0.1. Use llm-dash LAN proxy for authenticated LAN access.")

    mlx_dirs = [
        cfg.parent for cfg in sorted(MODEL_DIR.rglob('config.json'))
        if any(cfg.parent.glob('*.safetensors'))
    ]
    model_ref = None
    if args.model:
        for d in mlx_dirs:
            if args.model.lower() in d.name.lower():
                model_ref = str(d)
                break
        if not model_ref and _is_valid_hf_repo(args.model.strip()):
            model_ref = args.model.strip()
    if not model_ref:
        if not mlx_dirs:
            print("No MLX models found in models/. Run 'python llmcode.py download 7b --format mlx' or pass a Hugging Face repo ID.")
            return 1
        model_ref = str(mlx_dirs[0])

    max_tokens = int(getattr(args, 'max_tokens', 4096) or 4096)
    print(f"Serving MLX model: {model_ref}")
    print(f"Max Tokens: {max_tokens} | Temp: {args.temp} | Top-p: {args.top_p} | Port: {args.port}")

    cmd = [
        str(mlx_py), '-m', 'mlx_lm.server',
        '--model', model_ref,
        '--host', '127.0.0.1',
        '--port', str(args.port),
        '--max-tokens', str(max_tokens),
        '--temp', str(args.temp),
        '--top-p', str(args.top_p),
    ]
    draft = (getattr(args, 'draft_model', '') or '').strip()
    if draft:
        cmd.extend(['--draft-model', draft])
    if getattr(args, 'trust_remote_code', False):
        cmd.append('--trust-remote-code')
    raw_extra = _parse_safe_custom_flags(args.custom_flags or '')
    if host not in ('127.0.0.1', 'localhost', '::1') and not _has_cli_flag(raw_extra, '--api-key') and not _has_cli_flag(raw_extra, '--api-key-file'):
        import secrets as _secrets
        from src.common.paths import API_KEY_FILE as _API_KEY_FILE
        serve_key = 'sk-local-' + _secrets.token_urlsafe(24)
        write_secret(_API_KEY_FILE, serve_key)
        cmd += ['--api-key-file', str(_API_KEY_FILE)]
        print(f"Non-loopback bind ({host}): generated session API key in {_API_KEY_FILE}")
    cmd.extend(raw_extra)

    try:
        subprocess.run(cmd, cwd=str(mlx_py.resolve().parent), env=build_binary_env(mlx_py))
    except KeyboardInterrupt:
        print("\nServer stopped.")
    return 0


def _is_valid_hf_gguf_ref(ref: str) -> bool:
    """Validates Hugging Face GGUF refs (`org/repo` or `org/repo:QUANT`) while blocking traversal."""
    raw = (ref or '').strip()
    if not re.fullmatch(r'^[a-zA-Z0-9][a-zA-Z0-9_.-]*/[a-zA-Z0-9][a-zA-Z0-9_.-]*(?::[a-zA-Z0-9_.-]+)?$', raw):
        return False
    repo_part = raw.split(':', 1)[0]
    if ':' in raw and '..' in raw.split(':', 1)[1]:
        return False
    return _is_valid_hf_repo(repo_part)


def _serve_unsloth(args):
    """Serve a local GGUF or HF GGUF ref via Unsloth Studio CLI (`unsloth run`), capturing its API key."""
    unsloth_cli = get_unsloth_cli()
    if not unsloth_cli.is_file():
        print(f"Error: Unsloth Studio CLI not found at {unsloth_cli}. Run setup with --engines unsloth first.")
        return 1

    host = getattr(args, 'host', '127.0.0.1') or '127.0.0.1'
    port = int(getattr(args, 'port', 8080) or 8080)
    if host not in ('127.0.0.1', 'localhost', '::1'):
        print(f"Notice: Binding Unsloth Studio server to '{host}' (LAN accessible, API key enforced, --disable-tools).")

    ggufs = [
        p for p in sorted(MODEL_DIR.rglob('*.gguf'))
        if 'mmproj' not in p.name.lower()
        and not is_dflash_sidecar_name(p.name)
        and not _is_ple_sidecar_name(p.name)
        and not _is_split_shard_extra(p.name)
        and not _is_mtp_sidecar_file(p.name)
    ]
    model_ref = None
    if args.model:
        raw = args.model.strip()
        cand = Path(raw).expanduser()
        if cand.is_file() and cand.suffix.lower() == '.gguf':
            model_ref = str(cand.resolve())
        if not model_ref:
            for p in ggufs:
                if raw.lower() in p.name.lower():
                    model_ref = str(p)
                    break
        if not model_ref and _is_valid_hf_gguf_ref(raw):
            model_ref = raw
    if not model_ref:
        if not ggufs:
            print("No GGUF models found in models/. Run 'python llmcode.py download 7b' or pass an HF GGUF ref (org/repo:QUANT).")
            return 1
        model_ref = str(ggufs[0])

    print(f"Serving via Unsloth Studio: {model_ref}")
    print(f"Host: {host} | Port: {port} | Tools: disabled (--disable-tools)")

    parallel_slots = max(1, int(getattr(args, 'parallel', 1) or 1))
    effective_ctx = int(getattr(args, 'context', 8192) or 8192) * parallel_slots
    cmd = [
        str(unsloth_cli),
        'run',
        '--model', model_ref,
        '--host', host,
        '--port', str(port),
        '--api-only',
        '--disable-tools',
        '--max-seq-length', str(effective_ctx),
        '--parallel', str(parallel_slots),
        '--temperature', str(args.temp),
        '--top-p', str(args.top_p),
        '--top-k', str(args.top_k),
        '--min-p', str(args.min_p),
        '--repetition-penalty', str(args.repeat_penalty),
    ]
    raw_extra = _parse_safe_custom_flags(args.custom_flags or '')
    cmd.extend(raw_extra)

    studio_dir = get_unsloth_studio_dir()
    studio_dir.mkdir(parents=True, exist_ok=True)
    env = build_binary_env(unsloth_cli)
    env['UNSLOTH_STUDIO_HOME'] = str(studio_dir)
    env['STUDIO_HOME'] = str(studio_dir)
    env['UNSLOTH_DISABLE_TOOLS'] = '1'
    env['PYTHONUNBUFFERED'] = '1'

    key_re = re.compile(r'\bsk-unsloth-[A-Za-z0-9_-]{8,}\b')
    from src.common.process import kill_process_tree
    proc = None
    try:
        proc = subprocess.Popen(
            cmd,
            cwd=str(unsloth_cli.resolve().parent),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        register_role_pid('engine', proc.pid, exe=str(unsloth_cli), port=port, host=host)
        captured_key = None
        try:
            if proc.stdout is not None:
                for line in proc.stdout:
                    sys.stdout.write(line)
                    sys.stdout.flush()
                    if not captured_key:
                        m = key_re.search(line)
                        if not m:
                            auth_dir = studio_dir / 'auth'
                            if auth_dir.is_dir():
                                for kf in sorted(auth_dir.glob('.cli_api_key*'), key=lambda p: p.stat().st_mtime, reverse=True):
                                    try:
                                        m = key_re.search(kf.read_text(encoding='utf-8', errors='replace'))
                                        if m:
                                            break
                                    except Exception:
                                        pass
                        if m:
                            captured_key = m.group(0)
                            write_secret(API_KEY_FILE, captured_key)
                            write_secret(
                                AGENT_ENV_FILE,
                                f"OPENAI_API_KEY={captured_key}\n"
                                f"OPENAI_API_BASE=http://127.0.0.1:{port}/v1\n"
                                f"UNSLOTH_API_KEY={captured_key}\n"
                                f"UNSLOTH_STUDIO_AUTH_TOKEN={captured_key}\n"
                                f"OPENCODE_DISABLE_CLAUDE_CODE_SKILLS=1\n",
                            )
                            print(f"[llmCode] Captured Unsloth Studio API key -> {API_KEY_FILE}")
            proc.wait()
        except KeyboardInterrupt:
            print("\nServer stopped.")
            if proc.poll() is None:
                kill_process_tree(proc.pid)
                try:
                    proc.wait(timeout=5)
                except Exception:
                    pass
        return 0
    finally:
        clear_role_pid('engine')
        for secret_f in (API_KEY_FILE, AGENT_ENV_FILE):
            try:
                secret_f.unlink(missing_ok=True)
            except Exception:
                pass
        try:
            from src.common.endpoint import stop_litellm_proxy
            stop_litellm_proxy()
        except Exception:
            pass
        if not role_running('dash'):
            try:
                from src.common.harness_config import revert_harness_configs
                changed = revert_harness_configs(Path.home())
                if changed:
                    print(f"Reverted harness configs: {', '.join(changed)}")
            except Exception as exc:
                print(f"Warning: harness config revert failed: {exc}")


def cmd_serve(args):
    """Serve a local GGUF model via llama-server, Unsloth Studio, or MLX via mlx_lm.server."""
    sync_config()
    be = getattr(args, 'backend', 'llama.cpp')
    if be == 'mlx':
        return _serve_mlx(args)
    if be == 'unsloth':
        return _serve_unsloth(args)
    llama_bin = get_llama_server_binary()
    if not llama_bin.is_file():
        print(f"Error: llama-server binary not found at {llama_bin}. Run setup first.")
        return 1

    host = getattr(args, 'host', '127.0.0.1')
    if host not in ('127.0.0.1', 'localhost', '::1'):
        print(f"Notice: Binding server to '{host}' (LAN accessible).")

    ggufs = [
        p for p in sorted(MODEL_DIR.rglob('*.gguf'))
        if 'mmproj' not in p.name.lower()
        and not is_dflash_sidecar_name(p.name)
        and not _is_ple_sidecar_name(p.name)
        # P0-5: split shards >1 and MTP sidecars are never standalone launch targets.
        and not _is_split_shard_extra(p.name)
        and not _is_mtp_sidecar_file(p.name)
    ]
    model_file = None
    if args.model:
        for p in ggufs:
            if args.model.lower() in p.name.lower():
                model_file = p
                break
    if not model_file:
        if not ggufs:
            print("No GGUF models found in models/. Run 'python llmcode.py download 7b' first.")
            return 1
        model_file = ggufs[0]

    parallel_slots = max(1, int(getattr(args, 'parallel', 1) or 1))
    effective_ctx = int(args.context) * parallel_slots
    threads_batch = int(getattr(args, 'threads_batch', args.threads) or args.threads)
    effective_batch, bw_warnings = apply_blackwell_long_context_guards(effective_ctx, args.batch)
    for w in bw_warnings:
        print(f"[WARN] {w}")

    print(f"Serving model: {model_file.name}")
    print(f"Offloading {args.layers} GPU layers | Per-slot Context: {args.context} (Total KV: {effective_ctx} across {parallel_slots} slot(s)) | Batch: {effective_batch} | Port: {args.port}")

    cmd = [
        str(llama_bin),
        '--model', str(model_file),
        '--alias', args.alias or 'llamacpp',
        '--host', host,
        '--port', str(args.port),
        '--ctx-size', str(effective_ctx),
        '--n-gpu-layers', str(args.layers),
        '--threads', str(args.threads),
        '--threads-batch', str(threads_batch),
        '-b', str(effective_batch),
        '-ub', str(args.ubatch),
        '--temp', str(args.temp),
        '--top-p', str(args.top_p),
        '--top-k', str(args.top_k),
        '--min-p', str(args.min_p),
        '--repeat-penalty', str(args.repeat_penalty),
        '--parallel', str(parallel_slots),
        '--jinja',
        '-fa', args.flash_attn,
    ]
    if parallel_slots > 1:
        cmd.append('--cont-batching')
    if args.kv_cache != 'f16':
        cmd += ['-ctk', args.kv_cache, '-ctv', args.kv_cache]

    raw_extra = _parse_safe_custom_flags(args.custom_flags or '')
    if host not in ('127.0.0.1', 'localhost', '::1') and not _has_cli_flag(raw_extra, '--api-key') and not _has_cli_flag(raw_extra, '--api-key-file'):
        import secrets as _secrets
        from src.common.paths import API_KEY_FILE as _API_KEY_FILE
        serve_key = 'sk-local-' + _secrets.token_urlsafe(24)
        write_secret(_API_KEY_FILE, serve_key)
        cmd += ['--api-key-file', str(_API_KEY_FILE)]
        print(f"Non-loopback bind ({host}): generated session API key in {_API_KEY_FILE}")
    reasoning_mode = getattr(args, 'reasoning', 'on') or 'on'
    if not _has_cli_flag(raw_extra, '--reasoning'):
        cmd += ['--reasoning', reasoning_mode]

    mmproj_mode = getattr(args, 'mmproj_mode', 'auto') or 'auto'
    if mmproj_mode == 'auto' and not _has_cli_flag(raw_extra, '--mmproj'):
        sibling_mmproj = _find_sibling_mmproj(model_file)
        if sibling_mmproj:
            cmd += ['--mmproj', str(sibling_mmproj)]

    ple_mode = getattr(args, 'ple_mode', 'auto') or 'auto'
    sibling_ple = None
    if ple_mode == 'auto' and not _has_cli_flag(raw_extra, '--ple') and not _has_cli_flag(raw_extra, '--shard'):
        sibling_ple = _find_sibling_ple(model_file)
    ple_active = bool(sibling_ple)

    # P0-6 fail CLOSED: fork-only flags (--ple / --lazy-mode / -ot per_layer_token_embd=CPU) are emitted
    # only when the binary's own --help positively confirms support; a failed/empty probe emits nothing.
    supported = get_binary_supported_flags(llama_bin)
    if ple_active and '--ple' in supported:
        cmd += ['--ple', str(sibling_ple)]
    elif ple_active:
        print(f"Notice: {llama_bin.name} does not advertise --ple; skipping Engram sidecar (fail-closed).")

    lazy_mode = getattr(args, 'lazy_mode', 'auto') or 'auto'
    # Lazy CPU tensor offload only matters while PLE is active or explicitly requested on.
    lazy_wanted = (ple_active and lazy_mode != 'off') or lazy_mode == 'on'
    if lazy_wanted and '--lazy-mode' in supported and not _has_cli_flag(raw_extra, '--lazy-mode') and not _has_cli_flag(raw_extra, '-lzm'):
        cmd += ['--lazy-mode', lazy_mode]
    if lazy_wanted and not any('per_layer_token_embd' in a for a in raw_extra) and ('-ot' in supported or '--override-tensor' in supported):
        cmd += ['-ot', 'per_layer_token_embd=CPU']

    spec_mode = getattr(args, 'spec_mode', 'auto') or 'auto'
    has_manual_spec = any(
        _has_cli_flag(raw_extra, f)
        for f in ('--spec-type', '--spec-draft-model', '--model-draft', '-md')
    )
    if not has_manual_spec:
        sibling_draft = find_sibling_dflash_draft(model_file)
        if spec_mode in ('auto', *DFLASH_FAMILY_SPEC_TYPES) and sibling_draft:
            resolved_spec, spec_notice = resolve_dflash_spec_type(spec_mode, sibling_draft)
            if spec_notice:
                print(f"Notice: {spec_notice}")
            cmd += [
                '--spec-type', resolved_spec,
                '--spec-draft-model', str(sibling_draft['path']),
                '--spec-draft-ngl', str(args.layers),
            ]
        elif spec_mode in DFLASH_FAMILY_SPEC_TYPES:
            print(f"Warning: --spec-mode {spec_mode} requested but no sibling dspark-*.gguf or dflash-*.gguf found.")
        elif spec_mode == 'draft-mtp':
            if parallel_slots > 1:
                print(f"Notice: Auto-disabled draft-mtp because --parallel {parallel_slots} > 1.")
            else:
                cmd += ['--spec-type', 'draft-mtp']
                if is_blackwell_gpu() and effective_ctx >= 131072:
                    print(
                        f"[WARN] Long-Context MTP on Blackwell: draft-mtp active at {effective_ctx} ctx "
                        f"allocates 2x KV contexts and increases prefill/TDR pressure."
                    )

    if raw_extra:
        if parallel_slots > 1:
            cleaned_extra = []
            i = 0
            while i < len(raw_extra):
                if raw_extra[i] == '--spec-type':
                    nxt = raw_extra[i + 1] if (i + 1 < len(raw_extra) and not raw_extra[i + 1].startswith('-')) else ''
                    if nxt not in DFLASH_FAMILY_SPEC_TYPES:
                        i += 2 if nxt else 1
                        continue
                if raw_extra[i].startswith('--spec-type=') and raw_extra[i].split('=', 1)[1] not in DFLASH_FAMILY_SPEC_TYPES:
                    i += 1
                    continue
                cleaned_extra.append(raw_extra[i])
                i += 1
            raw_extra = cleaned_extra
        cmd.extend(raw_extra)

    bin_parent = str(llama_bin.resolve().parent)
    env = build_binary_env(llama_bin)

    # P0-1/C1: run the engine via Popen and register ownership (pid, create_time) so every stop path can
    # verify it before signalling; C2 finally-block tears down proxy + harness overrides on exit.
    from src.common.process import kill_process_tree
    proc = None
    try:
        proc = subprocess.Popen(cmd, cwd=bin_parent, env=env)
        register_role_pid('engine', proc.pid, exe=str(llama_bin), port=int(getattr(args, 'port', 0) or 8080), host=host)
        try:
            rc = proc.wait()
        except KeyboardInterrupt:
            print("\nServer stopped.")
            if proc.poll() is None:
                kill_process_tree(proc.pid)
                try:
                    proc.wait(timeout=5)
                except Exception:
                    pass
        return 0
    finally:
        clear_role_pid('engine')
        try:
            from src.common.endpoint import stop_litellm_proxy
            stop_litellm_proxy()
        except Exception:
            pass
        if not role_running('dash'):
            try:
                from src.common.harness_config import revert_harness_configs
                changed = revert_harness_configs(Path.home())
                if changed:
                    print(f"Reverted harness configs: {', '.join(changed)}")
            except Exception as exc:
                print(f"Warning: harness config revert failed: {exc}")


def cmd_dash(args):
    """Launch the Web Dashboard (FastAPI server on port 7860) in foreground or background daemon mode."""
    cfg = sync_config()
    # P0-4: defensive getattr - callers like cmd_check_update pass minimal Namespaces.
    port = int(getattr(args, 'port', 0) or 0) or int(cfg.get('settings', {}).get('dash_port', 7860))
    host = getattr(args, "host", None) or "127.0.0.1"
    no_browser = bool(getattr(args, 'no_browser', False))

    # P0-8: non-loopback binds require a dashboard session token (X-LLMCode-Token). Generate once and
    # persist to config/dash_token so CLI tools (stop/sequence) can authenticate; print on stdout ONLY.
    dash_token = ''
    if host not in ('127.0.0.1', 'localhost', '::1'):
        env_tok = os.environ.get('LLMCODE_DASH_TOKEN') or ''
        if env_tok:
            dash_token = env_tok.strip()
        elif DASH_TOKEN_FILE.is_file():
            try:
                dash_token = DASH_TOKEN_FILE.read_text(encoding='utf-8').strip()
            except Exception:
                dash_token = ''
        if not dash_token:
            dash_token = secrets.token_urlsafe(24)
        try:
            write_secret(DASH_TOKEN_FILE, dash_token)
        except Exception as exc:
            print(f"Warning: could not persist dashboard token to {DASH_TOKEN_FILE}: {exc}")
        print(f"Dashboard token (enter in browser prompt or send as X-LLMCode-Token header): {dash_token}")

    if host not in ('127.0.0.1', 'localhost', '::1'):
        print(f"Notice: Binding dashboard to '{host}' - API access requires the session token above. Restrict with a firewall if possible.")
    url = f"http://{'127.0.0.1' if host == '0.0.0.0' else host}:{port}"

    # Check if already running (C1/P0-1: registry ownership first, then port health probe)
    if role_running('dash'):
        print(f"llm-dash already running at {url}")
        if not no_browser:
            _open_browser(url)
        return 0
    if PID_FILE.is_file():
        try:
            old_pid = int(PID_FILE.read_text(encoding='utf-8').strip())
            if is_pid_alive(old_pid) and _is_dash_healthy(port):
                print(f"llm-dash already running (PID {old_pid}) at {url}")
                if not no_browser:
                    _open_browser(url)
                return 0
            if not is_pid_alive(old_pid):
                # P1-12: drop the stale PID left by a crashed/killed daemon so it never masks a fresh launch.
                PID_FILE.unlink(missing_ok=True)
        except Exception:
            pass
    if _is_dash_healthy(port):
        print(f"llm-dash already running at {url}")
        if not no_browser:
            _open_browser(url)
        return 0

    server_dir = REPO_ROOT / 'src' / 'LLMServer'
    py_exe = get_python_exe()
    cmd = [
        py_exe, '-m', 'uvicorn', 'app:app',
        '--app-dir', str(server_dir),
        '--host', host,
        '--port', str(port),
    ]

    # P0-1/P0-8: pass the bound port and session token to the dashboard process environment.
    dash_env = {**os.environ, 'LLMCODE_DASH_HOST': host, 'LLMCODE_DASH_PORT': str(port)}
    if dash_token:
        dash_env['LLMCODE_DASH_TOKEN'] = dash_token
    daemon_mode = bool(getattr(args, 'daemon', False))
    if daemon_mode:
        DAEMON_LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
        popen_kwargs = {
            'stdin': subprocess.DEVNULL,
            'stderr': subprocess.STDOUT,
            'cwd': str(REPO_ROOT),
            'env': dash_env,
        }
        if os.name == 'nt':
            # CREATE_NO_WINDOW | CREATE_NEW_PROCESS_GROUP prevents daemon and child console popups on Windows
            popen_kwargs['creationflags'] = getattr(subprocess, 'CREATE_NO_WINDOW', 0x08000000) | 0x00000200
        else:
            popen_kwargs['start_new_session'] = True

        with open(DAEMON_LOG_FILE, 'a', encoding='utf-8') as log_f:
            proc = subprocess.Popen(cmd, stdout=log_f, **popen_kwargs)
        PID_FILE.parent.mkdir(parents=True, exist_ok=True)
        PID_FILE.write_text(f"{proc.pid}\n", encoding='utf-8')
        # C1/P0-1: registry entry covers the startup window before app._lifespan registers 'dash' itself.
        register_role_pid('dash_launcher', proc.pid, exe=str(cmd[0]), port=port, host=host)
        print(f"Started llm-dash daemon (PID {proc.pid}) on {url}")

        # P1-12: bounded readiness wait that also breaks when the daemon process DIES (instead of polling a
        # dead port for 10s), cleans up the stale PID/registry entry, prints the daemon log tail, and returns
        # non-zero without opening a browser pointed at nothing.
        healthy = False
        for _ in range(20):
            if proc.poll() is not None:
                break
            if _is_dash_healthy(port):
                healthy = True
                print(f"llm-dash ready at {url}")
                break
            time.sleep(0.5)

        if not healthy:
            try:
                PID_FILE.unlink(missing_ok=True)
            except Exception:
                pass
            clear_role_pid('dash_launcher')
            exit_code = proc.poll()
            print(f"Error: llm-dash daemon failed to become ready on {url}" + (f" (exit code {exit_code})" if exit_code is not None else ""))
            try:
                tail = DAEMON_LOG_FILE.read_text(encoding='utf-8', errors='replace').splitlines()[-25:]
                if tail:
                    print("--- daemon log tail ---")
                    for line in tail:
                        print(line)
            except Exception:
                pass
            return 1

        if not no_browser:
            _open_browser(url)
        return 0
    else:
        if not no_browser:
            _open_browser(url)
        print(f"Starting dashboard at {url} ...")
        try:
            subprocess.run(cmd, env=dash_env)
        except KeyboardInterrupt:
            print("\nDashboard stopped.")
        return 0


def cmd_stop(args):
    """Stop llm-dash daemon and any running inference engines."""
    res = stop_all_services()
    stopped = res.get('stopped', [])
    if stopped:
        print(f"Stopped services: {', '.join(stopped)}")
    else:
        print("No active llm-dash or inference engine services found.")
    return 0


def cmd_harness(args):
    """Spawn a coding agent harness (opencode, claude, codex) connected to the running local server."""
    harness_id = getattr(args, 'harness', '') or args.command
    if not API_KEY_FILE.is_file() and not AGENT_ENV_FILE.is_file():
        print("Error: Local backend server not running or credentials missing.")
        print(f"Deploy a backend engine first before launching {harness_id.title()}.")
        return 1

    cfg = sync_config()
    agent_bin = cfg.get('agents', {}).get(harness_id)
    if not agent_bin:
        print(f"Error: {harness_id} binary not found in .venv or PATH. Run setup first.")
        return 1

    alias = cfg.get('settings', {}).get('last_alias') or 'llamacpp'
    port = int(args.port or cfg.get('settings', {}).get('server_port', 8080))
    context = int(cfg.get('settings', {}).get('last_context', 8192))
    target_dir = Path(args.dir).expanduser().resolve()
    restore = getattr(args, 'continue_session', False)
    session_id = getattr(args, 'session', '') or ''

    from src.common.harness import HARNESSES, build_launch_command, context_warning
    from src.common.harness_config import (
        write_claude_settings,
        write_claude_mcp_config,
        write_codex_default_config,
        write_opencode_config,
    )
    from src.common.endpoint import resolve_base_url

    api_key = API_KEY_FILE.read_text(encoding='utf-8').strip() if API_KEY_FILE.is_file() else ''

    if session_id and not re.fullmatch(r'[a-zA-Z0-9_-]{1,128}', session_id):
        print("Error: --session may only contain letters, digits, '-' and '_'.")
        return 1

    if harness_id == 'opencode':
        write_opencode_config(target_dir, alias, port, context_limit=context)
        # P1-16: quote only the executable token (paths with spaces stay intact; `npx pkg ...` args pass through).
        cmd = _quote_bin(agent_bin) + ' --auto'
        if session_id:
            cmd += f' --session {session_id}'
        elif restore:
            cmd += ' --continue'

    elif harness_id == 'claude':
        base_url, _ = resolve_base_url('anthropic', port, alias, api_key)
        warn = context_warning('claude', context)
        if warn:
            print(f"Warning: {warn}")
        write_claude_settings(Path.home(), base_url, alias, context=context)
        write_claude_mcp_config(Path.home())
        cmd = build_launch_command(
            'claude',
            agent_bin,
            alias,
            base_url,
            restore=restore,
            session_id=session_id,
        )

    elif harness_id == 'codex':
        base_url, _ = resolve_base_url('responses', port, alias, api_key)
        warn = context_warning('codex', context)
        if warn:
            print(f"Warning: {warn}")
        # C3: direct merge into ~/.codex/config.toml root keys + [model_providers.llmcode]; the spawned
        # terminal exports LLMCODE_API_KEY from config/api_key, and external Codex sessions can source
        # config/agent.env (or rerun `llmcode codex`) to get the same credential.
        write_codex_default_config(Path.home(), base_url, alias, context=context)
        cmd = build_launch_command('codex', agent_bin, alias, base_url, restore=restore, session_id=session_id)

    label = HARNESSES.get(harness_id, None)
    label_str = label.label if label else harness_id
    print(f"Launching {label_str} in {target_dir} (model: {alias})...")
    # P1-16: scope the skills-suppression env var to the opencode terminal session via command prefix.
    extra_env = {'OPENCODE_DISABLE_CLAUDE_CODE_SKILLS': '1'} if harness_id == 'opencode' else {}
    spawn_in_terminal(_env_prefix(extra_env) + cmd, cwd=target_dir, title=f"llmCode {label_str}")
    return 0


def cmd_sequence(args):
    """Run a batch of prompts in parallel across active server slots via /api/sequence/run."""
    import json
    cfg = sync_config()
    dash_port = args.dash_port or cfg.get('settings', {}).get('dash_port', 7860)
    items = [{'id': f'slot-{i + 1}', 'prompt': p, 'max_tokens': args.max_tokens} for i, p in enumerate(args.prompts) if p.strip()]
    if not items:
        print("Error: Provide at least one non-empty prompt.")
        return 1

    payload = {
        'items': items,
        'max_concurrency': args.concurrency,
        'join_policy': args.policy,
        'timeout_sec': args.timeout,
    }
    url = f"http://127.0.0.1:{dash_port}/api/sequence/run"
    # P0-8: non-loopback dashboards require the session token; prefer env, then config/dash_token.
    headers = {'Content-Type': 'application/json', 'User-Agent': 'llmCode-CLI/1.0'}
    tok = (os.environ.get('LLMCODE_DASH_TOKEN') or '').strip()
    if not tok and DASH_TOKEN_FILE.is_file():
        try:
            tok = DASH_TOKEN_FILE.read_text(encoding='utf-8').strip()
        except Exception:
            tok = ''
    if tok:
        headers['X-LLMCode-Token'] = tok
    try:
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode('utf-8'),
            headers=headers,
            method='POST',
        )
        with urllib.request.urlopen(req, timeout=args.timeout + 10) as resp:
            summary = json.loads(resp.read(10_000_000))
    except Exception as e:
        print(f"Error calling parallel sequence runner at {url}: {e}")
        return 1

    print(f"=== Parallel Sequence [{summary.get('run_id')}] Verdict: {summary.get('verdict', '').upper()} ===")
    print(f"Concurrency: {summary.get('concurrency')} | Succeeded: {summary.get('succeeded')}/{summary.get('total_items')} | Total: {summary.get('total_latency_ms')}ms\n")
    for item in summary.get('results', []):
        print(f"--- [{item['id']}] ({item['status'].upper()} - {item['latency_ms']}ms) ---")
        if item['status'] == 'ok':
            print(item.get('content', '').strip())
        else:
            print(f"ERROR: {item.get('error')}")
        print()
    return 0 if summary.get('ok') else 1


def main():
    sanitize_system_path()
    parser = argparse.ArgumentParser(description="llmCode - Cross-Platform Local LLM Runner")
    subparsers = parser.add_subparsers(dest="command", required=True)

    # setup
    p_setup = subparsers.add_parser("setup", help="Set up environment, backend engines, and CLI agents")
    p_setup.add_argument("-y", "--non-interactive", action="store_true", help="Run setup with default choices without prompting")
    # P1-1: `--yes` alias so scripts/CI can pass the conventional flag name; both dest into non_interactive.
    p_setup.add_argument("--yes", dest="non_interactive", action="store_true", help="Alias for --non-interactive (accept default choices without prompting)")
    p_setup.add_argument("--uninstall", action="store_true", help="Uninstall llmCode components, binaries, venv, and configs (prompts before removing models/)")
    p_setup.add_argument("--full", action="store_true", help="Full setup, or with --uninstall also remove downloaded models/")
    p_setup.add_argument("--remove-models", action="store_true", help="With --uninstall, also remove downloaded models/")
    p_setup.set_defaults(func=cmd_setup)

    # check-update
    p_check = subparsers.add_parser("check-update", help="Check for git/file updates and run incremental deployment steps")
    p_check.add_argument("-y", "--yes", action="store_true", help="Automatically accept recommended update steps without prompting")
    p_check.add_argument("--non-interactive", action="store_true", help="Run without interactive confirmation")
    p_check.set_defaults(func=cmd_check_update)

    # download
    p_dl = subparsers.add_parser("download", help="Download GGUF, MLX, Strata, or Basalt model")
    p_dl.add_argument("model", nargs="?", default="7b", help="Preset: 4b, 7b, 14b, or HF repo ID")
    p_dl.add_argument("--repo", default="", help="Hugging Face repo ID")
    p_dl.add_argument("--filename", default="", help="Model filename (.gguf, .strata, or .basalt)")
    p_dl.add_argument("--format", default="auto", choices=["auto", "gguf", "mlx", "hf", "strata", "basalt"], help="Model format (auto, gguf, mlx, hf, strata, basalt)")
    p_dl.set_defaults(func=cmd_download)

    # serve
    p_serve = subparsers.add_parser("serve", help="Run llama-server, unsloth, strata, basalt, or mlx_lm.server")
    p_serve.add_argument("model", nargs="?", default="", help="Model name, substring, or HF repo ID (for MLX/Unsloth)")
    p_serve.add_argument("--backend", default="llama.cpp", choices=["llama.cpp", "unsloth", "strata", "basalt", "mlx"], help="Backend engine")
    p_serve.add_argument("--layers", type=int, default=8, help="GPU layers to offload")
    p_serve.add_argument("--context", type=int, default=8192, help="Per-slot context size")
    p_serve.add_argument("--parallel", type=int, default=1, help="Parallel decoding slots (--parallel N)")
    p_serve.add_argument("--threads", type=int, default=4, help="CPU threads")
    p_serve.add_argument("--threads-batch", type=int, default=6, help="CPU threads for batch processing")
    p_serve.add_argument("--batch", type=int, default=2048, help="Batch size")
    p_serve.add_argument("--ubatch", type=int, default=256, help="Physical micro-batch size")
    p_serve.add_argument("--max-tokens", type=int, default=4096, help="Max generation tokens (MLX backend)")
    p_serve.add_argument("--draft-model", default="", help="Speculative decoding draft model path or repo ID (MLX backend)")
    p_serve.add_argument("--trust-remote-code", action="store_true", help="Allow custom tokenizer/model code (MLX backend)")
    p_serve.add_argument("--temp", type=float, default=0.2, help="Sampling temperature")
    p_serve.add_argument("--top-p", type=float, default=0.95, help="Top-p sampling")
    p_serve.add_argument("--top-k", type=int, default=40, help="Top-k sampling")
    p_serve.add_argument("--min-p", type=float, default=0.05, help="Min-p sampling")
    p_serve.add_argument("--repeat-penalty", type=float, default=1.05, help="Repetition penalty")
    p_serve.add_argument("--flash-attn", default="on", choices=["on", "off"], help="Flash attention")
    p_serve.add_argument("--kv-cache", default="q8_0", choices=["f16", "q8_0", "q4_0"], help="KV cache quantization")
    p_serve.add_argument("--port", type=int, default=8080, help="Port to listen on")
    p_serve.add_argument("--host", default="127.0.0.1", help="Host address to bind to (default: 127.0.0.1)")
    p_serve.add_argument("--alias", default="", help="Model alias")
    p_serve.add_argument("--mmproj-mode", default="auto", choices=["auto", "off"], help="Sibling mmproj auto-attachment")
    p_serve.add_argument("--ple-mode", default="auto", choices=["auto", "off"], help="Sibling Engram/PLE sidecar auto-attachment (--ple)")
    p_serve.add_argument("--lazy-mode", default="auto", choices=["auto", "on", "off"], help="PLE lazy disk-streaming mode (--lazy-mode)")
    p_serve.add_argument("--spec-mode", default="auto", choices=["auto", "draft-dspark", "draft-dflash", "draft-dflash2", "draft-mtp", "off"], help="Speculative decoding mode (auto pairs sibling dspark-*.gguf or dflash-*.gguf)")
    p_serve.add_argument("--reasoning", default="on", choices=["on", "off"], help="Reasoning mode (--reasoning on|off)")
    p_serve.add_argument("--custom-flags", default="", help="Additional raw flags to pass")
    p_serve.set_defaults(func=cmd_serve)

    # dash
    p_dash = subparsers.add_parser("dash", help="Start Web Dashboard (llm-dash)")
    p_dash.add_argument("--port", type=int, default=7860, help="Dashboard port")
    p_dash.add_argument("--host", default="127.0.0.1", help="Host address to bind to (default: 127.0.0.1)")
    p_dash.add_argument("--daemon", action="store_true", help="Run dashboard as background daemon")
    p_dash.add_argument("--no-browser", action="store_true", help="Do not auto-open browser")
    p_dash.set_defaults(func=cmd_dash)

    # stop
    p_stop = subparsers.add_parser("stop", help="Stop llm-dash and active backend servers")
    p_stop.set_defaults(func=cmd_stop)

    # coding agent harnesses: opencode, claude, codex
    for h_id, h_label in [('opencode', 'OpenCode CLI'), ('claude', 'Claude Code CLI'), ('codex', 'Codex CLI')]:
        p_h = subparsers.add_parser(h_id, help=f"Launch {h_label}")
        p_h.add_argument("--dir", default=".", help="Project directory")
        p_h.add_argument("--port", type=int, default=0, help="Server port (0 = use saved port)")
        p_h.add_argument("--continue", dest="continue_session", action="store_true", help="Continue previous session")
        p_h.add_argument("--session", default="", help="Specific session ID or resume token")
        p_h.set_defaults(func=cmd_harness, harness=h_id)

    # sequence
    p_seq = subparsers.add_parser("sequence", help="Run multiple prompts in parallel across active server slots")
    p_seq.add_argument("prompts", nargs="+", help="Prompts to execute concurrently")
    p_seq.add_argument("--concurrency", type=int, default=0, help="Max concurrent workers (0 = match active --parallel slots)")
    p_seq.add_argument("--policy", default="all_required", choices=["all_required", "best_effort"], help="Join policy for parallel tasks")
    p_seq.add_argument("--max-tokens", type=int, default=1024, help="Max tokens per task")
    p_seq.add_argument("--timeout", type=int, default=300, help="Timeout in seconds per task")
    p_seq.add_argument("--dash-port", type=int, default=7860, help="Dashboard port")
    p_seq.set_defaults(func=cmd_sequence)

    args = parser.parse_args()
    return args.func(args)


if __name__ == '__main__':
    sys.exit(main() or 0)
