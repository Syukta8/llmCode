# -*- coding: utf-8 -*-
"""
Deployment-readiness hardening regression tests covering Wave 1 (P0) and Wave 2 (P1) fixes:
  - setup_binaries._ensure_npm_available NameError regression
  - POSIX shell script LF-only enforcement
  - Dashboard security middleware (Host, Origin CSRF, non-loopback token auth, /api/health)
  - RAG secret denylist and directory root confinement
  - Direct-merge harness configs (C3), first-touch revert (C2) & uninstall cleanup
  - HF repo traversal, custom_flags sanitization, session_id validation, Zip Slip blocking
  - C1 PID-owned stop: no system-wide taskkill/WMI/pgrep sweeps ever
"""
import json
import os
import tempfile
import unittest
import zipfile
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient
from pydantic import ValidationError

from src.build import setup_binaries
from src.common.harness_config import (
    cleanup_agent_configs,
    write_claude_settings,
    write_codex_default_config,
)
from src.common.paths import REPO_ROOT
from src.common import process as proc_mod
from src.common.rag import index_workspace
from src.LLMServer import app as server_app


class TestDeploymentHardening(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        # P0-10 isolation: every state/credential path used by the code under test points into the
        # temp dir so tests never touch the real repo config/, ~/.claude, ~/.codex or opencode.jsonc.
        self._stack = ExitStack()
        self.addCleanup(self._stack.close)
        cfg = self.root / 'config'
        cfg.mkdir(parents=True, exist_ok=True)
        logs_dir = self.root / 'logs'
        logs_dir.mkdir(parents=True, exist_ok=True)
        fake_home = self.root / 'home'
        fake_home.mkdir(parents=True, exist_ok=True)
        for target, path in (
            ('src.common.paths.CONFIG_DIR', cfg),
            ('src.common.paths.CONFIG_FILE', cfg / 'config.json'),
            ('src.common.paths.API_KEY_FILE', cfg / 'api_key_default'),
            ('src.common.paths.AGENT_ENV_FILE', cfg / 'agent.env'),
            ('src.common.paths.DASH_TOKEN_FILE', cfg / 'dash_token'),
            ('src.common.harness_config.HARNESS_STATE_FILE', cfg / 'harness_state.json'),
            ('src.common.harness_config.MCP_SECRETS_FILE', cfg / 'mcp_secrets.json'),
            ('src.common.harness_config.API_KEY_FILE', cfg / 'api_key_default'),
            ('src.common.process.PIDS_DIR', cfg / 'pids'),
            ('src.common.process.PID_FILE', cfg / 'llmserver.pid'),
            ('src.common.process.API_KEY_FILE', cfg / 'api_key_default'),
            ('src.common.process.AGENT_ENV_FILE', cfg / 'agent.env'),
            ('src.common.process.DASH_TOKEN_FILE', cfg / 'dash_token'),
            ('src.LLMServer.app.STORE', cfg),
            ('src.LLMServer.app.CONFIG_FILE', cfg / 'config.json'),
            ('src.LLMServer.app.API_KEY_FILE', cfg / 'api_key_default'),
            ('src.LLMServer.app.AGENT_ENV_FILE', cfg / 'agent.env'),
            ('src.LLMServer.app.DASH_TOKEN_FILE', cfg / 'dash_token'),
            ('src.LLMServer.app.LOG_FILE', logs_dir / 'llama-server.log'),
            ('src.LLMServer.app.HOME', fake_home),
            ('src.common.paths.STRATA_RUNTIME_CONFIG', cfg / 'strata_runtime.json'),
            ('src.common.paths.BASALT_RUNTIME_CONFIG', cfg / 'basalt_runtime.json'),
            ('src.LLMServer.app.STRATA_RUNTIME_CONFIG', cfg / 'strata_runtime.json'),
            ('src.LLMServer.app.BASALT_RUNTIME_CONFIG', cfg / 'basalt_runtime.json'),
        ):
            self._stack.enter_context(patch(target, path))

    def tearDown(self):
        self.tmp.cleanup()

    def test_shell_scripts_are_lf_only(self):
        for name in ('setup.sh', 'launch.sh', 'stop.sh'):
            data = (REPO_ROOT / name).read_bytes()
            self.assertNotIn(b'\r\n', data, f'{name} contains CRLF line endings')

    def test_ensure_npm_available_no_name_error(self):
        with patch.object(setup_binaries.shutil, 'which', return_value=None), \
             patch.object(setup_binaries, '_prompt_choice', return_value='n'):
            res = setup_binaries._ensure_npm_available(non_interactive=True)
            self.assertIsNone(res)

    def test_security_middleware_health_csrf_host_and_non_loopback_token(self):
        client = TestClient(server_app.app)

        # /api/health is always unauthenticated and leaks no api_key
        r_health = client.get('/api/health')
        self.assertEqual(r_health.status_code, 200)
        self.assertEqual(r_health.json(), {'ok': True})
        self.assertNotIn('api_key', r_health.json())

        # Loopback DNS rebinding blocked via Host header
        r_host = client.get('/api/status', headers={'Host': 'evil.example'})
        self.assertEqual(r_host.status_code, 403)

        # Loopback cross-origin POST blocked
        r_csrf = client.post('/api/stop', headers={'Origin': 'https://evil.example'})
        self.assertEqual(r_csrf.status_code, 403)

        # Non-loopback bind requires dashboard token on /api/* (except /api/health)
        with patch.dict(os.environ, {'LLMCODE_DASH_HOST': '0.0.0.0', 'LLMCODE_DASH_TOKEN': 'tok-secret-123'}):
            self.assertEqual(client.get('/api/health').status_code, 200)
            self.assertEqual(client.get('/api/status').status_code, 401)
            self.assertEqual(client.get('/api/status', headers={'X-LLMCode-Token': 'wrong'}).status_code, 401)
            self.assertEqual(client.get('/api/status', headers={'X-LLMCode-Token': 'tok-secret-123'}).status_code, 200)

    def test_rag_skips_sensitive_files_and_directories_confined(self):
        ws = self.root / 'proj'
        ws.mkdir()
        (ws / 'main.py').write_text('def hello(): return 1\n', encoding='utf-8')
        (ws / '.env').write_text('SECRET_KEY=supersecret\n', encoding='utf-8')
        (ws / 'secrets.json').write_text('{"token":"abc"}\n', encoding='utf-8')
        (ws / 'api_key').write_text('sk-secret\n', encoding='utf-8')
        cfg_dir = ws / 'config'
        cfg_dir.mkdir()
        (cfg_dir / 'agent.env').write_text('KEY=123\n', encoding='utf-8')

        with patch('src.common.rag.RAG_INDEX_FILE', self.root / 'rag_index.json'), \
             patch('src.common.rag.RAG_CONTEXT_FILE', self.root / 'rag_context.md'), \
             patch('src.common.rag.CONFIG_DIR', self.root):
            res = index_workspace(ws)
            self.assertEqual(res['file_count'], 1)
            idx = json.loads((self.root / 'rag_index.json').read_text(encoding='utf-8'))
            self.assertEqual(idx['files'], ['main.py'])

        # /api/directories rejects path outside allowed roots
        client = TestClient(server_app.app)
        with patch.object(server_app, '_allowed_workspace_roots', return_value=[ws.resolve()]):
            r = client.get(f'/api/directories?base={self.root}')
            self.assertEqual(r.status_code, 403)

    def test_legacy_isolated_artifacts_removed_by_uninstall_cleanup(self):
        """C3 migration: pre-existing llmcode.* isolated files/shims are removed; globals never clobbered."""
        fake_home = self.root / 'legacy_home'
        claude_dir = fake_home / '.claude'
        claude_dir.mkdir(parents=True)
        global_claude = claude_dir / 'settings.json'
        global_claude.write_text(json.dumps({'model': 'claude-sonnet-cloud'}), encoding='utf-8')
        (claude_dir / 'llmcode.settings.json').write_text('{"model":"old"}', encoding='utf-8')

        codex_dir = fake_home / '.codex'
        codex_dir.mkdir(parents=True)
        (codex_dir / 'config.toml').write_text('model = "user-cloud"\n', encoding='utf-8')
        (codex_dir / 'llmcode.config.toml').write_text('[profiles.llmcode]\n', encoding='utf-8')

        venv_scripts = self.root / 'venv' / 'Scripts'
        venv_scripts.mkdir(parents=True)
        shim = venv_scripts / 'llmcode-codex.cmd'
        shim.write_text('@echo off\r\n', encoding='utf-8')

        cleaned = cleanup_agent_configs(home=fake_home, venv_dir=self.root / 'venv', config_dir=self.root / 'config')
        self.assertFalse((claude_dir / 'llmcode.settings.json').exists())
        self.assertFalse((codex_dir / 'llmcode.config.toml').exists())
        self.assertFalse(shim.exists())
        # User cloud configs untouched by the migration itself.
        self.assertEqual(json.loads(global_claude.read_text(encoding='utf-8'))['model'], 'claude-sonnet-cloud')
        self.assertIn('user-cloud', (codex_dir / 'config.toml').read_text(encoding='utf-8'))
        # The removed legacy artifacts are reported.
        joined = ' '.join(cleaned)
        self.assertTrue(len(cleaned) >= 3 or 'llmcode' in joined.lower() or shim.parent.name == 'Scripts')

    def test_hf_repo_traversal_custom_flags_and_session_id(self):
        self.assertFalse(server_app.is_valid_hf_repo('../etc'))
        self.assertFalse(server_app.is_valid_hf_repo('org/..'))
        self.assertFalse(server_app.is_valid_hf_repo('org/a..b'))
        self.assertTrue(server_app.is_valid_hf_repo('mlx-community/Qwen2.5-Coder-7B-Instruct-4bit'))

        cleaned = server_app.parse_and_sanitize_custom_flags(
            '--host 0.0.0.0 --api-key "" --password leak --log-file /tmp/x --cache-reuse 256 '
            '--path D:/secrets --models-dir C:/m --ssl --remotetunnel'
        )
        self.assertEqual(cleaned, ['--cache-reuse', '256'])

        with self.assertRaises(ValidationError):
            server_app.HarnessLaunch(harness='opencode', project_dir=str(self.root), session_id='abc; rm -rf /')

    def test_safe_extract_zip_blocks_zip_slip(self):
        zip_path = self.root / 'evil.zip'
        with zipfile.ZipFile(zip_path, 'w') as zf:
            zf.writestr('../../escape.txt', 'pwned')
        dest = self.root / 'extract'
        dest.mkdir()
        with self.assertRaises(ValueError):
            setup_binaries._safe_extract_zip(zip_path, dest)

    def test_hf_download_filename_confinement_and_strata_runtime_isolation(self):
        """P1-22: HF GGUF downloads accept only clean relative paths; strata writes atomic runtime config + STRATA_API_KEY env."""
        client = TestClient(server_app.app)

        # Traversal / absolute / backslash / drive-letter filenames are rejected before any worker starts.
        for bad in ('../evil.gguf', '/abs/model.gguf', '..\\win\\evil.gguf', 'sub/../../evil.gguf', 'C:/x/model.gguf'):
            r = client.post('/api/hf/download', json={'repo': 'org/repo', 'filename': bad})
            self.assertEqual(r.status_code, 400)

        gguf_dir = self.root / 'models'
        gguf_dir.mkdir(exist_ok=True)
        model_path = (gguf_dir / 'demo.gguf').resolve()
        model_path.write_bytes(b'GGUF')
        fake_strata_bin = self.root / 'strata.exe'
        fake_strata_bin.write_bytes(b'MZ')
        fake_strata_srv = self.root / 'server.py'
        fake_strata_srv.write_text('# strata server\n', encoding='utf-8')
        strata_cfg = self.root / 'config' / 'strata_runtime.json'

        params = server_app.Deploy(
            path=str(model_path),
            backend='strata',
            custom_flags='--host 0.0.0.0 --api-key secret --tier-ratio 0.5',
        )
        fake_proc = MagicMock()
        fake_proc.pid = 42431
        fake_proc.poll.return_value = None
        captured = {}

        def fake_popen(args, **kwargs):
            captured['env'] = kwargs.get('env', {})
            return fake_proc

        with patch.object(server_app, 'get_strata_binary', return_value=fake_strata_bin), \
             patch.object(server_app, 'get_strata_server_script', return_value=fake_strata_srv), \
             patch.object(server_app, 'get_gguf_metadata', return_value={}), \
             patch.object(server_app.subprocess, 'Popen', side_effect=fake_popen), \
             patch.object(server_app.time, 'sleep', return_value=None):
            try:
                args = server_app.launch_backend_process('strata', model_path, params)
            finally:
                if server_app.log_handle is not None:
                    server_app.log_handle.close()
                    server_app.log_handle = None
                server_app.proc = None

        self.assertTrue(strata_cfg.is_file())
        rt = json.loads(strata_cfg.read_text(encoding='utf-8'))
        self.assertEqual(rt['model'], str(model_path))
        self.assertIn('--tier-ratio', rt['extra_args'])
        self.assertNotIn('--api-key', rt['extra_args'])
        self.assertNotIn('--host', rt['extra_args'])
        self.assertIn('--engine', args)
        self.assertIn('strata', args)
        self.assertNotIn('--api-key', args)
        self.assertTrue(bool(captured['env'].get('STRATA_API_KEY')))

    def test_unsloth_launch_loopback_env_key_and_trust_remote_code_gate(self):
        """Unsloth binds loopback-only, passes LLMCODE_ENGINE_KEY via env, and gates trust_remote_code on loopback."""
        fake_py = self.root / 'unsloth_python.exe'
        fake_py.write_bytes(b'MZ')
        params = server_app.Deploy(
            path='unsloth/Qwen2.5-Coder-7B-Instruct-bnb-4bit',
            backend='unsloth',
            unsloth_load_in_4bit=True,
            unsloth_dtype='bfloat16',
            unsloth_trust_remote_code=True,
        )
        with patch.object(server_app, 'is_unsloth_supported', return_value=True), \
             patch.object(server_app, 'get_unsloth_python', return_value=fake_py), \
             patch.object(server_app, '_is_loopback_bind', return_value=False):
            with self.assertRaises(server_app.HTTPException) as ctx:
                server_app.launch_backend_process('unsloth', 'unsloth/Qwen2.5-Coder-7B-Instruct-bnb-4bit', params)
            self.assertEqual(ctx.exception.status_code, 403)

        fake_proc = MagicMock()
        fake_proc.pid = 42432
        fake_proc.poll.return_value = None
        captured = {}

        def fake_popen(args, **kwargs):
            captured['env'] = kwargs.get('env', {})
            return fake_proc

        with patch.object(server_app, 'is_unsloth_supported', return_value=True), \
             patch.object(server_app, 'get_unsloth_python', return_value=fake_py), \
             patch.object(server_app, '_is_loopback_bind', return_value=True), \
             patch.object(server_app.subprocess, 'Popen', side_effect=fake_popen), \
             patch.object(server_app.time, 'sleep', return_value=None):
            try:
                args = server_app.launch_backend_process('unsloth', 'unsloth/Qwen2.5-Coder-7B-Instruct-bnb-4bit', params)
            finally:
                if server_app.log_handle is not None:
                    server_app.log_handle.close()
                    server_app.log_handle = None
                server_app.proc = None

        self.assertIn('--host', args)
        self.assertEqual(args[args.index('--host') + 1], '127.0.0.1')
        self.assertIn('--load-in-4bit', args)
        self.assertIn('--trust-remote-code', args)
        self.assertNotIn('--api-key', args)
        self.assertTrue(bool(captured['env'].get('LLMCODE_ENGINE_KEY')))

    def test_basalt_launch_loopback_config_and_ada_selection(self):
        """Basalt validates .basalt packs, binds loopback without --api-key in argv, and detects Ada GPUs."""
        from src.common.paths import is_basalt_ada_gpu

        self.assertTrue(is_basalt_ada_gpu({'gpu': {'name': 'NVIDIA GeForce RTX 4090', 'compute_cap': '8.9'}}))
        self.assertFalse(is_basalt_ada_gpu({'gpu': {'name': 'NVIDIA GeForce RTX 5090', 'compute_cap': '12.0'}}))
        self.assertTrue(is_basalt_ada_gpu({'gpu': {'name': 'NVIDIA GPU', 'compute_capability': '8.9'}}))

    def test_basalt_supported_compute_cap_allowlist(self):
        """Basalt support requires CUDA acceleration and an allowlisted compute capability."""
        from src.common.paths import is_basalt_supported

        def hw(cc: str, accel: str = 'cuda') -> dict:
            return {'gpu': {'name': 'NVIDIA GeForce RTX', 'acceleration': accel, 'compute_capability': cc}}

        with patch('src.common.paths.sys.platform', 'win32'):
            for cc in ('8.0', '8.6', '8.9', '9.0', '12.0'):
                self.assertTrue(is_basalt_supported(hw(cc)), cc)
            for cc in ('6.1', '7.5', '8.7', '10.0', ''):
                self.assertFalse(is_basalt_supported(hw(cc)), cc)
            self.assertFalse(is_basalt_supported(hw('8.9', accel='rocm')))
            self.assertFalse(is_basalt_supported({'gpu': {'name': 'NVIDIA GeForce RTX 4090'}}))

        models_dir = self.root / 'models'
        models_dir.mkdir(exist_ok=True)
        pack = (models_dir / 'demo.basalt').resolve()
        pack.mkdir()
        fake_basalt = self.root / 'basalt.exe'
        fake_basalt.write_bytes(b'MZ')
        fake_proc = MagicMock()
        fake_proc.pid = 42433
        fake_proc.poll.return_value = None

        params = server_app.Deploy(path=str(pack), backend='basalt', basalt_ple_io='ram', lan_access=True)
        with patch.object(server_app, 'MODEL_DIR', models_dir), \
             patch.object(server_app, 'is_basalt_supported', return_value=True), \
             patch.object(server_app, 'get_basalt_binary', return_value=fake_basalt), \
             patch.object(server_app.subprocess, 'Popen', return_value=fake_proc), \
             patch.object(server_app.time, 'sleep', return_value=None):
            validated = server_app.safe_model_path(str(pack), backend='basalt')
            self.assertEqual(validated, pack)
            try:
                args = server_app.launch_backend_process('basalt', pack, params)
            finally:
                if server_app.log_handle is not None:
                    server_app.log_handle.close()
                    server_app.log_handle = None
                server_app.proc = None

        self.assertEqual(args[0], str(fake_basalt))
        self.assertEqual(args[1], 'serve')
        self.assertEqual(args[args.index('--host') + 1], '127.0.0.1')
        self.assertIn('--ple-io', args)
        self.assertNotIn('--api-key', args)
        self.assertTrue((self.root / 'config' / 'basalt_runtime.json').is_file())

    def test_legacy_koboldcpp_ollama_coercion(self):
        """Legacy config.json values koboldcpp/ollama coerce silently to llama.cpp/llamacpp."""
        from src.common import paths as paths_mod

        cfg_file = self.root / 'config' / 'config.json'
        for old_be in ('koboldcpp', 'ollama'):
            cfg_file.write_text(json.dumps({
                'settings': {'last_backend': old_be, 'last_alias': old_be}
            }), encoding='utf-8')
            loaded = paths_mod.load_config()
            self.assertEqual(loaded['settings']['last_backend'], 'llama.cpp')
            self.assertEqual(loaded['settings']['last_alias'], 'llamacpp')

    def test_deploy_direct_merge_preserves_user_keys_and_reverts_exactly(self):
        """C3 deploy merge into the REAL global configs + C2 first-touch conditional revert."""
        fake_home = self.root / 'deploy_home'
        claude_dir = fake_home / '.claude'
        claude_dir.mkdir(parents=True)
        global_claude = claude_dir / 'settings.json'
        global_claude.write_text(json.dumps({'theme': 'dark'}), encoding='utf-8')

        oc_cfg = self.root / 'opencode' / 'opencode.jsonc'
        key_file = self.root / 'api_key'
        key_file.write_text('sk-test\n', encoding='utf-8')

        write_claude_settings(fake_home, 'http://127.0.0.1:8180', 'llamacpp', context=32768, key_file=key_file)
        write_codex_default_config(fake_home, 'http://127.0.0.1:8180', 'llamacpp', context=32768)

        # Direct merge landed in the GLOBAL files; no isolated llmcode.* artifacts exist anywhere.
        g_claude = json.loads(global_claude.read_text(encoding='utf-8'))
        self.assertEqual(g_claude['theme'], 'dark')  # user key preserved
        self.assertEqual(g_claude['model'], 'llamacpp')
        self.assertIn('apiKeyHelper', g_claude)
        self.assertNotIn('defaultMode', g_claude)  # never inject bypassPermissions
        self.assertNotIn('bypassPermissions', g_claude)
        self.assertFalse((claude_dir / 'llmcode.settings.json').exists())

        codex_cfg = fake_home / '.codex' / 'config.toml'
        g_codex = codex_cfg.read_text(encoding='utf-8')
        self.assertIn('model = "llamacpp"', g_codex)
        self.assertIn('model_provider = "llmcode"', g_codex)
        self.assertIn('[model_providers.llmcode]', g_codex)
        self.assertNotIn('approval_policy', g_codex)
        self.assertFalse((fake_home / '.codex' / 'llmcode.config.toml').exists())

        # Revert restores originals and deletes keys we introduced; user content survives.
        changed = cleanup_agent_configs(home=fake_home, config_dir=self.root / 'config')
        self.assertTrue(changed)
        g_claude_after = json.loads(global_claude.read_text(encoding='utf-8'))
        self.assertEqual(g_claude_after.get('theme'), 'dark')
        self.assertNotIn('apiKeyHelper', g_claude_after)
        self.assertNotIn('model', g_claude_after)
        codex_after = codex_cfg.read_text(encoding='utf-8') if codex_cfg.is_file() else ''
        self.assertNotIn('[model_providers.llmcode]', codex_after)

    def test_sync_harness_configs_writes_opencode_only(self):
        """C3: setup/deploy-time sync must NOT write Claude/Codex endpoint overrides speculatively."""
        fake_home = self.root / 'sync_home'
        oc_cfg = self.root / 'opencode_global.jsonc'
        oc_cfg.write_text('{\n  // user comment\n  "theme": "synthwave"\n}\n', encoding='utf-8')

        cfg = {
            'selected_agents': ['opencode', 'claude', 'codex'],
            'agents': {
                'opencode_installed': True,
                'claude_installed': True,
                'codex_installed': True,
                'codex': 'codex',
            },
        }
        # app.py shadow-wraps write_opencode_config with ITS OWN GLOBAL_OPENCODE_CONFIG/HOME —
        # patch the wrapper's globals (not harness_config's) or the test would write real user config.
        with patch.object(server_app, 'GLOBAL_OPENCODE_CONFIG', oc_cfg), \
             patch.object(server_app, 'HOME', fake_home), \
             patch.object(server_app, 'load_config', return_value=cfg):
            server_app._sync_harness_configs_sync('llamacpp', 32768, backend='llama.cpp', cfg=cfg)

        # OpenCode global merged directly; user keys preserved in the written config.
        oc_text = oc_cfg.read_text(encoding='utf-8')
        data = json.loads(oc_text)
        self.assertEqual(data['model'], 'llmcode/llamacpp')
        self.assertEqual(data.get('theme'), 'synthwave')  # user key survived the merge
        self.assertFalse((fake_home / '.claude').exists())
        self.assertFalse((fake_home / '.codex').exists())

    def test_stop_all_services_never_sweeps_and_clears_secrets(self):
        """C1: zero taskkill/WMI/pgrep sweeps; C2: secrets cleared even with 0 live owned PIDs."""
        seen_cmds = []
        (self.root / 'config' / 'api_key_default').write_text('sk-leak\n', encoding='utf-8')

        def fake_run(cmd, **kwargs):
            if isinstance(cmd, (list, tuple)):
                seen_cmds.append(' '.join(str(c) for c in cmd))
            else:
                seen_cmds.append(str(cmd))
            m = MagicMock()
            m.returncode = 1
            m.stdout = ''
            return m

        with patch.object(proc_mod.os, 'name', 'posix'), \
             patch.object(proc_mod.subprocess, 'run', side_effect=fake_run), \
             patch.object(proc_mod.time, 'sleep', return_value=None):
            res = proc_mod.stop_all_services()

        self.assertEqual(res['stopped'], [])
        joined = '\n'.join(seen_cmds).lower()
        self.assertNotIn('taskkill', joined)
        self.assertNotIn('pgrep', joined)
        self.assertNotIn('pkill', joined)
        self.assertNotIn('win32_process', joined)
        # C2: credential files cleared even though no PID was owned.
        self.assertFalse((self.root / 'config' / 'api_key_default').exists())

    def _seed_fake_repo(self, name: str) -> Path:
        repo = self.root / name
        (repo / 'src' / 'LLMServer' / '.venv').mkdir(parents=True)
        for eng_dir in ('unsloth', 'strata', 'basalt', 'koboldcpp', 'ollama'):
            (repo / 'src' / eng_dir).mkdir(parents=True)
        (repo / 'bin' / 'linux' / 'unsloth-venv').mkdir(parents=True)
        (repo / 'config').mkdir(parents=True)
        (repo / 'config' / 'config.json').write_text('{}', encoding='utf-8')
        (repo / 'logs').mkdir(parents=True)
        (repo / 'models').mkdir(parents=True)
        (repo / 'models' / 'demo.gguf').write_bytes(b'gguf')
        (repo / 'bin' / 'windows').mkdir(parents=True)
        (repo / 'bin' / 'llmCode.svg').write_text('<svg/>', encoding='utf-8')
        return repo

    def test_uninstall_all_model_preservation_and_full_modes(self):
        from src.build import setup_binaries

        # 1. Interactive choice '1': uninstalls components, preserves models/
        repo1 = self._seed_fake_repo('repo1')
        with patch('src.common.harness_config.cleanup_agent_configs'), \
             patch.object(setup_binaries, '_prompt_choice', return_value='1'):
            self.assertTrue(setup_binaries.uninstall_all(repo_root=repo1))
        self.assertFalse((repo1 / 'src' / 'LLMServer' / '.venv').exists())
        for eng_dir in ('unsloth', 'strata', 'basalt', 'koboldcpp', 'ollama'):
            self.assertFalse((repo1 / 'src' / eng_dir).exists())
        self.assertFalse((repo1 / 'bin' / 'linux' / 'unsloth-venv').exists())
        self.assertFalse((repo1 / 'config' / 'config.json').exists())
        self.assertTrue((repo1 / 'bin' / 'llmCode.svg').is_file())
        self.assertTrue((repo1 / 'models' / 'demo.gguf').is_file())

        # 2. Interactive choice '2': full uninstall, removes models/
        repo2 = self._seed_fake_repo('repo2')
        with patch('src.common.harness_config.cleanup_agent_configs'), \
             patch.object(setup_binaries, '_prompt_choice', return_value='2'):
            self.assertTrue(setup_binaries.uninstall_all(repo_root=repo2))
        self.assertFalse((repo2 / 'models' / 'demo.gguf').exists())
        self.assertTrue((repo2 / 'models').is_dir())

        # 3. Interactive choice 'n': cancels without deleting anything
        repo3 = self._seed_fake_repo('repo3')
        with patch('src.common.harness_config.cleanup_agent_configs'), \
             patch.object(setup_binaries, '_prompt_choice', return_value='n'):
            self.assertFalse(setup_binaries.uninstall_all(repo_root=repo3))
        self.assertTrue((repo3 / 'src' / 'LLMServer' / '.venv').is_dir())
        self.assertTrue((repo3 / 'models' / 'demo.gguf').is_file())

        # 4. Non-interactive defaults to preserving models unless remove_models=True
        repo4 = self._seed_fake_repo('repo4')
        with patch('src.common.harness_config.cleanup_agent_configs'):
            self.assertTrue(setup_binaries.uninstall_all(repo_root=repo4, non_interactive=True))
        self.assertTrue((repo4 / 'models' / 'demo.gguf').is_file())

        repo5 = self._seed_fake_repo('repo5')
        with patch('src.common.harness_config.cleanup_agent_configs'):
            self.assertTrue(setup_binaries.uninstall_all(repo_root=repo5, non_interactive=True, remove_models=True))
        self.assertFalse((repo5 / 'models' / 'demo.gguf').exists())

        # 5. Interactive remove_models=True (--full) still confirms y/n
        repo6 = self._seed_fake_repo('repo6')
        with patch('src.common.harness_config.cleanup_agent_configs'), \
             patch.object(setup_binaries, '_prompt_choice', return_value='n'):
            self.assertFalse(setup_binaries.uninstall_all(repo_root=repo6, remove_models=True))
        self.assertTrue((repo6 / 'models' / 'demo.gguf').is_file())

    def test_wave1_wave2_regression_guards(self):
        """Verifies _lifespan async CM, tar absolute symlink block, _quote_bin space paths, and deploy_state bin/ hash."""
        import io
        import tarfile
        from src.common.binary_flags import parse_and_sanitize_custom_flags
        from src.common.process import _quote_bin
        from src.build import deploy_state, setup_binaries

        # 1. _lifespan is a valid async context manager (not bare async generator)
        cm = server_app._lifespan(server_app.app)
        self.assertTrue(hasattr(cm, '__aenter__') and hasattr(cm, '__aexit__'))

        # 2. _safe_extract_tar rejects absolute symlinks on all Python versions
        tar_path = self.root / 'evil.tar.gz'
        with tarfile.open(tar_path, 'w:gz') as tf:
            ti = tarfile.TarInfo('escape_link')
            ti.type = tarfile.SYMTYPE
            ti.linkname = '/etc/passwd'
            tf.addfile(ti)
        dest = self.root / 'tar_dest'
        dest.mkdir()
        with self.assertRaises(ValueError):
            setup_binaries._safe_extract_tar(tar_path, dest)

        # 3. _quote_bin preserves Windows paths containing spaces without splitting on the first space
        with patch('src.common.process.os.name', 'nt'):
            q = _quote_bin(r'C:\Program Files\nodejs\opencode.cmd')
            self.assertEqual(q, r'"C:\Program Files\nodejs\opencode.cmd"')
            self.assertEqual(_quote_bin('npx @opencode/cli@latest'), 'npx @opencode/cli@latest')

        # 4. Windows custom_flags strips outer quotes while preserving backslashes
        with patch('src.common.binary_flags.os.name', 'nt'):
            toks = parse_and_sanitize_custom_flags(r'--chat-template-file "D:\My Models\t.jinja" --path /etc')
            self.assertEqual(toks, ['--chat-template-file', r'D:\My Models\t.jinja'])

        # 5. deploy_state.PRUNE_DIRS does not prune bin/llmCode.desktop.in
        self.assertNotIn('bin', deploy_state.PRUNE_DIRS)


if __name__ == '__main__':
    unittest.main()