# -*- coding: utf-8 -*-
"""
Deployment-readiness hardening regression tests covering Wave 1 (P0) and Wave 2 (P1) fixes:
  - setup_binaries._ensure_npm_available NameError regression
  - POSIX shell script LF-only enforcement
  - Dashboard security middleware (Host, Origin CSRF, non-loopback token auth, /api/health)
  - RAG secret denylist and directory root confinement
  - Non-destructive Claude/Codex config isolation & uninstall cleanup
  - HF repo traversal, custom_flags sanitization, session_id validation, Zip Slip blocking
  - POSIX stop_all_services mlx_lm.server sweep
"""
import json
import os
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient
from pydantic import ValidationError

from src.build import setup_binaries
from src.common.harness_config import (
    cleanup_agent_configs,
    write_claude_settings,
    write_codex_default_config,
    write_codex_shim,
)
from src.common.paths import REPO_ROOT
from src.common import process as proc_mod
from src.common.rag import index_workspace
from src.LLMServer import app as server_app


class TestDeploymentHardening(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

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

    def test_isolated_claude_codex_configs_and_uninstall_cleanup(self):
        fake_home = self.root / 'home'
        claude_dir = fake_home / '.claude'
        claude_dir.mkdir(parents=True)
        global_claude = claude_dir / 'settings.json'
        global_claude.write_text(json.dumps({'model': 'claude-sonnet-cloud'}), encoding='utf-8')

        key_file = self.root / 'api_key'
        key_file.write_text('sk-test\n', encoding='utf-8')

        written = write_claude_settings(fake_home, 'http://127.0.0.1:8180', 'llamacpp', key_file=key_file)
        self.assertEqual(written.name, 'llmcode.settings.json')
        # Global user settings untouched by default
        self.assertEqual(json.loads(global_claude.read_text(encoding='utf-8'))['model'], 'claude-sonnet-cloud')

        write_codex_default_config(fake_home, 'http://127.0.0.1:8180', 'llamacpp')
        self.assertFalse((fake_home / '.codex' / 'config.toml').exists())
        self.assertTrue((fake_home / '.codex' / 'llmcode.config.toml').is_file())
        write_codex_shim(fake_home, 'npx @openai/codex@latest', key_file=key_file)

        cleaned = cleanup_agent_configs(home=fake_home)
        self.assertTrue(len(cleaned) >= 2)
        self.assertFalse((claude_dir / 'llmcode.settings.json').exists())
        self.assertFalse((fake_home / '.codex' / 'llmcode.config.toml').exists())
        self.assertTrue(global_claude.is_file())

    def test_hf_repo_traversal_custom_flags_and_session_id(self):
        self.assertFalse(server_app.is_valid_hf_repo('../etc'))
        self.assertFalse(server_app.is_valid_hf_repo('org/..'))
        self.assertFalse(server_app.is_valid_hf_repo('org/a..b'))
        self.assertTrue(server_app.is_valid_hf_repo('mlx-community/Qwen2.5-Coder-7B-Instruct-4bit'))

        cleaned = server_app.parse_and_sanitize_custom_flags(
            '--host 0.0.0.0 --api-key "" --password leak --log-file /tmp/x --cache-reuse 256'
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

    def test_deploy_sync_updates_global_and_isolated_claude_codex_without_bypass(self):
        fake_home = self.root / 'deploy_home'
        claude_dir = fake_home / '.claude'
        claude_dir.mkdir(parents=True)
        global_claude = claude_dir / 'settings.json'
        global_claude.write_text(json.dumps({'theme': 'dark'}), encoding='utf-8')
        oc_cfg = fake_home / '.config' / 'opencode' / 'opencode.jsonc'

        cfg = {
            'selected_agents': ['opencode', 'claude', 'codex'],
            'agents': {
                'opencode_installed': True,
                'claude_installed': True,
                'codex_installed': True,
                'codex': 'codex',
            },
        }
        with patch.object(server_app, 'HOME', fake_home), \
             patch.object(server_app, 'GLOBAL_OPENCODE_CONFIG', oc_cfg):
            server_app._sync_harness_configs_sync('llamacpp', 32768, backend='llama.cpp', cfg=cfg)

        # Global Claude updated with endpoint/model/helper, preserves theme, no bypassPermissions
        g_claude = json.loads(global_claude.read_text(encoding='utf-8'))
        self.assertEqual(g_claude['theme'], 'dark')
        self.assertEqual(g_claude['model'], 'llamacpp')
        self.assertEqual(g_claude['env']['ANTHROPIC_BASE_URL'], f'http://127.0.0.1:{server_app.PORT + server_app.PROXY_PORT_OFFSET}')
        self.assertNotIn('defaultMode', g_claude)
        self.assertTrue((claude_dir / 'llmcode.settings.json').is_file())

        # Global Codex updated with managed block, no approval_policy = "never"
        g_codex = (fake_home / '.codex' / 'config.toml').read_text(encoding='utf-8')
        self.assertIn('model = "llamacpp"', g_codex)
        self.assertIn('model_context_window = 32768', g_codex)
        self.assertNotIn('approval_policy', g_codex)
        self.assertTrue((fake_home / '.codex' / 'llmcode.config.toml').is_file())

        # Uninstall cleanup removes llmCode local proxy keys from global Claude & Codex while keeping user theme
        cleanup_agent_configs(home=fake_home)
        g_claude_after = json.loads(global_claude.read_text(encoding='utf-8'))
        self.assertEqual(g_claude_after.get('theme'), 'dark')
        self.assertNotIn('apiKeyHelper', g_claude_after)
        self.assertNotIn('env', g_claude_after)

    def test_posix_stop_all_services_includes_mlx(self):
        called_patterns = []

        def fake_run(cmd, **kwargs):
            if cmd and cmd[0] == 'pgrep':
                called_patterns.append(cmd[2])
            m = MagicMock()
            m.returncode = 1
            m.stdout = ''
            return m

        with patch.object(proc_mod.os, 'name', 'posix'), \
             patch.object(proc_mod, 'PID_FILE', self.root / 'none.pid'), \
             patch.object(proc_mod.subprocess, 'run', side_effect=fake_run):
            proc_mod.stop_all_services()
            self.assertTrue(any('mlx_lm' in p for p in called_patterns))

    def _seed_fake_repo(self, name: str) -> Path:
        repo = self.root / name
        (repo / 'src' / 'LLMServer' / '.venv').mkdir(parents=True)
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


if __name__ == '__main__':
    unittest.main()
