# -*- coding: utf-8 -*-
"""
Tests for CLI Coding Agent Harness Integration (contract C3 direct merge):
  - Harness registry (OpenCode, Claude Code, Codex)
  - Merge-safe global config writers & first-touch revert state
  - Native vs. LiteLLM endpoint resolution
  - FastAPI harness status and launch routes
"""
import json
import shutil
import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import MagicMock, patch

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10/3.11 fallback (P1-3: never a hard dependency)
    try:
        import tomli as tomllib  # type: ignore[no-redef]
    except ModuleNotFoundError:
        tomllib = None

from fastapi.testclient import TestClient

from src.common.harness import (
    HARNESSES,
    CODEX_PROFILE,
    CODEX_KEY_ENV,
    get_harness,
    claude_env,
    build_launch_command,
    context_warning,
)
from src.common.harness_config import (
    backup,
    write_claude_settings,
    write_codex_default_config,
    BLOCK_BEGIN,
    BLOCK_END,
)
from src.common.endpoint import (
    probe_native,
    resolve_base_url,
    proxy_status,
)
from src.LLMServer.app import app


class TestHarnessIntegration(unittest.TestCase):
    def setUp(self):
        self.tmp_dir = Path(tempfile.mkdtemp(prefix="test_harness_"))
        self.home_dir = self.tmp_dir / "user_home"
        self.home_dir.mkdir(parents=True, exist_ok=True)
        # P0-10 isolation: harness state, credentials and PID registry all live in the temp dir.
        self._stack = ExitStack()
        self.addCleanup(self._stack.close)
        cfg = self.tmp_dir / 'config'
        cfg.mkdir(parents=True, exist_ok=True)
        logs_dir = self.tmp_dir / 'logs'
        logs_dir.mkdir(parents=True, exist_ok=True)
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
            ('src.LLMServer.app.HOME', self.home_dir),
        ):
            self._stack.enter_context(patch(target, path))
        self.client = TestClient(app)

    def tearDown(self):
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def test_harness_registry_structure(self):
        """Verifies HARNESSES registry contains opencode, claude, codex with correct metadata."""
        self.assertIn('opencode', HARNESSES)
        self.assertIn('claude', HARNESSES)
        self.assertIn('codex', HARNESSES)
        self.assertNotIn('aider', HARNESSES)

        claude = get_harness('claude')
        self.assertEqual(claude.id, 'claude')
        self.assertEqual(claude.label, 'Claude Code')
        self.assertEqual(claude.api_style, 'anthropic')

        codex = get_harness('codex')
        self.assertEqual(codex.id, 'codex')
        self.assertEqual(codex.label, 'Codex')
        self.assertEqual(codex.api_style, 'responses')

        with self.assertRaises(ValueError):
            get_harness('unknown_harness')

    def test_claude_env_and_context_warning(self):
        """Verifies Claude environment variable map and context size advisory."""
        env = claude_env("http://127.0.0.1:8080", "test-model")
        self.assertEqual(env['ANTHROPIC_BASE_URL'], "http://127.0.0.1:8080")
        self.assertEqual(env['ANTHROPIC_MODEL'], "test-model")
        self.assertEqual(env['CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC'], "1")
        self.assertEqual(env['ENABLE_TOOL_SEARCH'], "false")
        self.assertEqual(env['CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS'], "1")

        # C3: write_claude_settings merges DIRECTLY into the real global settings.json; no isolated file.
        settings_path = write_claude_settings(self.home_dir, "http://127.0.0.1:8080", "test-model", context=65536)
        self.assertEqual(settings_path.name, 'settings.json')
        parsed = json.loads(settings_path.read_text(encoding='utf-8'))
        self.assertEqual(parsed['env']['ENABLE_TOOL_SEARCH'], "false")
        self.assertEqual(parsed['env']['CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS'], "1")
        self.assertFalse((self.home_dir / '.claude' / 'llmcode.settings.json').exists())

        # Context warnings
        warn_small = context_warning('claude', 8192)
        self.assertIsNotNone(warn_small)
        self.assertIn(">= 32768 context", warn_small)

        warn_ok = context_warning('claude', 65536)
        self.assertIsNone(warn_ok)

    def test_build_launch_command(self):
        """Verifies terminal command synthesis for Claude and Codex with sessions (no --settings/--profile)."""
        key_file = self.tmp_dir / 'api_key'
        key_file.write_text('sk-test-token-1234', encoding='utf-8')

        # Claude Code command
        cmd_claude = build_launch_command(
            'claude',
            '/path/to/claude',
            'llamacpp',
            'http://127.0.0.1:8080',
            restore=True,
            key_file=key_file,
        )
        self.assertIn('ANTHROPIC_BASE_URL', cmd_claude)
        self.assertIn('/path/to/claude --continue', cmd_claude)
        self.assertNotIn('--settings', cmd_claude)

        # Codex command: C3 runs plain defaults (root config.toml merge), custom session resume.
        cmd_codex = build_launch_command(
            'codex',
            '/path/to/codex',
            'llamacpp',
            'http://127.0.0.1:8080',
            session_id='sess_abc123',
            key_file=key_file,
        )
        self.assertIn(CODEX_KEY_ENV, cmd_codex)
        self.assertNotIn('--profile', cmd_codex)
        self.assertIn('resume sess_abc123', cmd_codex)

    def test_codex_direct_merge_non_destructive(self):
        """Verifies write_codex_default_config merges root keys in-place, preserving user TOML + comments."""
        codex_dir = self.home_dir / '.codex'
        codex_dir.mkdir(parents=True)
        config_toml = codex_dir / 'config.toml'

        # Existing user config with custom settings, custom MCP, and a legacy llmcode managed block
        user_initial_toml = (
            '# User custom settings\n'
            'user_preference = "dark"\n\n'
            f'{BLOCK_BEGIN}\n'
            '[profiles.llmcode]\n'
            'model = "legacy-model"\n'
            f'{BLOCK_END}\n\n'
            '[model_providers.my_cloud]\n'
            'name = "My Cloud Provider"\n'
            'base_url = "https://api.openai.com/v1"\n\n'
            '[mcp_servers.my_custom_mcp]\n'
            'command = "my-mcp"\n'
            'args = ["--serve"]\n'
            'enabled = true\n'
        )
        config_toml.write_text(user_initial_toml, encoding='utf-8')

        written_path = write_codex_default_config(self.home_dir, "http://127.0.0.1:8080", "local-qwen", context=32768)
        self.assertEqual(written_path, config_toml)  # merged into the REAL global config (C3)
        self.assertFalse((codex_dir / 'llmcode.config.toml').exists())

        cfg_content = config_toml.read_text(encoding='utf-8')
        # Legacy block stripped; a backup of the pre-merge file exists.
        self.assertNotIn(BLOCK_BEGIN, cfg_content)
        self.assertNotIn('[profiles.llmcode]', cfg_content)
        baks = list(codex_dir.glob('config.toml.bak-*'))
        self.assertTrue(len(baks) >= 1)
        self.assertIn(user_initial_toml, [b.read_text(encoding='utf-8') for b in baks])

        # User sections preserved verbatim.
        self.assertIn('# User custom settings', cfg_content)
        self.assertIn('user_preference = "dark"', cfg_content)
        self.assertIn('[model_providers.my_cloud]', cfg_content)
        self.assertIn('[mcp_servers.my_custom_mcp]', cfg_content)

        if tomllib is not None:
            data = tomllib.loads(cfg_content)
            self.assertEqual(data.get('user_preference'), "dark")
            self.assertEqual(data['model_providers']['my_cloud']['name'], "My Cloud Provider")
            self.assertTrue(data['mcp_servers']['my_custom_mcp']['enabled'])
            # Root deploy keys merged in place.
            self.assertEqual(data.get('model'), "local-qwen")
            self.assertEqual(data.get('model_provider'), CODEX_PROFILE)
            self.assertEqual(data.get('model_context_window'), 32768)
            self.assertIn(CODEX_PROFILE, data['model_providers'])
            self.assertEqual(data['model_providers'][CODEX_PROFILE]['base_url'], "http://127.0.0.1:8080/v1")
            self.assertEqual(data['model_providers'][CODEX_PROFILE]['wire_api'], "responses")
        else:
            self.assertIn('model = "local-qwen"', cfg_content)
            self.assertIn('[model_providers.llmcode]', cfg_content)

    def test_codex_merge_backups_are_bounded(self):
        """Repeated deploys never grow unbounded .bak-* files (cap 3 newest)."""
        codex_dir = self.home_dir / '.codex'
        codex_dir.mkdir(parents=True)
        config_toml = codex_dir / 'config.toml'
        for i in range(6):
            write_codex_default_config(self.home_dir, "http://127.0.0.1:8080", f"model-{i}", context=32768)
            self.assertLessEqual(len(list(codex_dir.glob('config.toml.bak-*'))), 3)

    def test_endpoint_probe_and_resolution(self):
        """Verifies native multi-turn probe detection and fallback to LiteLLM proxy."""
        # 1. Mock native route 200 OK
        with patch('urllib.request.urlopen') as mock_urlopen:
            mock_resp = MagicMock()
            mock_resp.status = 200
            mock_urlopen.return_value.__enter__.return_value = mock_resp

            ok = probe_native('http://127.0.0.1:8080', 'anthropic', 'alias', 'key')
            self.assertTrue(ok)
            # Ensure multi-turn probe payload was sent
            sent_req = mock_urlopen.call_args[0][0]
            body = json.loads(sent_req.data.decode('utf-8'))
            self.assertEqual(body['system'], 'ping')
            self.assertEqual(len(body['messages']), 2)
            self.assertEqual(body['messages'][1]['role'], 'system')

            base_url, mode = resolve_base_url('anthropic', 8080, 'alias', 'key')
            self.assertEqual(base_url, 'http://127.0.0.1:8080')
            self.assertEqual(mode, 'native')

        # 2. Mock probe failure -> triggers proxy fallback
        with patch('src.common.endpoint.probe_native', return_value=False), \
             patch('src.common.endpoint.ensure_litellm_proxy', return_value='http://127.0.0.1:8180') as mock_proxy:
            base_url, mode = resolve_base_url('anthropic', 8080, 'alias', 'key')
            self.assertEqual(base_url, 'http://127.0.0.1:8180')
            self.assertEqual(mode, 'proxy')
            mock_proxy.assert_called_once_with('http://127.0.0.1:8080', 8080, 'alias', 'key')

    def test_fastapi_harness_status_endpoints(self):
        """Verifies GET /api/harness/status, GET /api/harness/{id}/status, and legacy opencode route."""
        import src.LLMServer.app as app_mod

        # P0-10: these routes call sync_config(), which would scan+save the REAL repo config.
        fake_cfg = {'agents': {'opencode': None, 'claude': '/usr/local/bin/claude', 'codex': None}}
        with patch.object(app_mod, 'sync_config', return_value=fake_cfg):
            # All harnesses status
            resp = self.client.get('/api/harness/status')
            self.assertEqual(resp.status_code, 200)
            data = resp.json()
            self.assertIn('harnesses', data)
            self.assertIn('opencode', data['harnesses'])
            self.assertIn('claude', data['harnesses'])
            self.assertIn('codex', data['harnesses'])
            self.assertIn('proxy', data)

            # Single harness status
            r_claude = self.client.get('/api/harness/claude/status')
            self.assertEqual(r_claude.status_code, 200)
            self.assertEqual(r_claude.json()['label'], 'Claude Code')

            # Legacy opencode endpoint compatibility
            r_oc = self.client.get('/api/opencode/status')
            self.assertEqual(r_oc.status_code, 200)
            self.assertEqual(r_oc.json()['label'], 'OpenCode')

            # Invalid harness returns 400
            r_invalid = self.client.get('/api/harness/nonexistent/status')
            self.assertEqual(r_invalid.status_code, 400)

            # Retired aider status returns 404 (route removed)
            r_aider = self.client.get('/api/aider/status')
            self.assertEqual(r_aider.status_code, 404)

    def test_write_opencode_config_v2_schema(self):
        """Verifies write_opencode_config emits clean v2 schema without legacy redundant keys."""
        cfg_path = self.home_dir / '.config' / 'opencode' / 'opencode.jsonc'
        with patch('src.common.harness_config.GLOBAL_OPENCODE_CONFIG', cfg_path):
            from src.common.harness_config import write_opencode_config
            write_opencode_config(self.tmp_dir, 'llamacpp', 8080, context_limit=65536, mcp_servers={})

        data = json.loads(cfg_path.read_text(encoding='utf-8'))
        self.assertEqual(data['model'], 'llmcode/llamacpp')
        self.assertNotIn('provider', data)
        self.assertNotIn('permission', data)
        provider = data['providers']['llmcode']
        self.assertNotIn('npm', provider)
        self.assertNotIn('options', provider)
        model = provider['models']['llamacpp']
        self.assertNotIn('reasoning', model)
        self.assertTrue(model['capabilities']['reasoning']['supported'])
        self.assertIsInstance(model['variants'], list)
        self.assertIn('repowise', data['mcp']['servers'])
        self.assertIn('rea', data['mcp']['servers'])
        for srv in data['mcp']['servers'].values():
            self.assertNotIn('enabled', srv)
            self.assertTrue(srv['disabled'])

    def test_parse_harness_selection_and_selected_agents(self):
        """Verifies individual, multi-select, all, and skip-all harness selection parsing."""
        from src.build.setup_binaries import parse_harness_selection
        from src.common.paths import get_selected_agents

        self.assertEqual(parse_harness_selection('a'), ['opencode', 'claude', 'codex'])
        self.assertEqual(parse_harness_selection('ALL'), ['opencode', 'claude', 'codex'])
        self.assertEqual(parse_harness_selection('s'), [])
        self.assertEqual(parse_harness_selection('skip all'), [])
        self.assertEqual(parse_harness_selection('1'), ['opencode'])
        self.assertEqual(parse_harness_selection('2'), ['claude'])
        self.assertEqual(parse_harness_selection('3'), ['codex'])
        self.assertEqual(parse_harness_selection('codex, opencode'), ['opencode', 'codex'])
        self.assertEqual(parse_harness_selection('2 3'), ['claude', 'codex'])
        self.assertIsNone(parse_harness_selection('invalid'))

        self.assertEqual(get_selected_agents({'selected_agents': []}), [])
        self.assertEqual(get_selected_agents({'selected_agents': ['claude']}), ['claude'])
        self.assertEqual(
            get_selected_agents({'agents': {'opencode_installed': True, 'claude_installed': False, 'codex_installed': False}}),
            ['opencode'],
        )

    def test_claude_apikey_helper_and_setup_sync_is_mcp_only(self):
        """Verifies Claude apiKeyHelper generation and that setup-time sync writes MCP config only (C3)."""
        from src.common.harness_config import setup_all_agent_configs

        key_file = self.tmp_dir / 'api_key'
        key_file.write_text('sk-local-test', encoding='utf-8')

        claude_dir = self.home_dir / '.claude'
        claude_dir.mkdir(parents=True, exist_ok=True)
        (claude_dir / 'settings.json').write_text(
            json.dumps({'env': {'ANTHROPIC_API_KEY': '{file:D:/llmCode/config/api_key}'}}),
            encoding='utf-8',
        )
        settings_path = write_claude_settings(self.home_dir, 'http://127.0.0.1:8180', 'llamacpp', context=65536, key_file=key_file)
        parsed = json.loads(settings_path.read_text(encoding='utf-8'))
        self.assertIn('apiKeyHelper', parsed)
        self.assertIn(str(key_file.resolve()), parsed['apiKeyHelper'])
        self.assertNotIn('ANTHROPIC_API_KEY', parsed['env'])
        self.assertEqual(parsed['env']['ANTHROPIC_BASE_URL'], 'http://127.0.0.1:8180')

        # Setup-time sync (opencode only) writes opencode_mcp ONLY and touches nothing for claude/codex...
        isolated_home = self.tmp_dir / 'opencode_only_home'
        isolated_home.mkdir(parents=True, exist_ok=True)
        res = setup_all_agent_configs(home=isolated_home, selected_agents=['opencode'])
        self.assertEqual(set(res.keys()), {'opencode_mcp'})
        self.assertFalse((isolated_home / '.claude').exists())
        self.assertFalse((isolated_home / '.codex').exists())

        # ...and for claude/codex writes MCP config ONLY — no endpoint/model overrides, no shims.
        mcp_home = self.tmp_dir / 'mcp_only_home'
        mcp_home.mkdir(parents=True, exist_ok=True)
        res2 = setup_all_agent_configs(home=mcp_home, selected_agents=['claude', 'codex'])
        self.assertEqual(set(res2.keys()), {'claude_mcp', 'codex_mcp'})
        claude_json = json.loads((mcp_home / '.claude.json').read_text(encoding='utf-8'))
        self.assertIn('mcpServers', claude_json)
        settings_file = mcp_home / '.claude' / 'settings.json'
        self.assertFalse(settings_file.exists())  # never written before deploy
        codex_toml = (mcp_home / '.codex' / 'config.toml').read_text(encoding='utf-8')
        self.assertNotIn('model_provider', codex_toml)
        self.assertFalse((mcp_home / '.codex' / 'llmcode.config.toml').exists())

    def test_sync_external_harnesses_writes_direct_global_settings(self):
        """_sync_external_harnesses merges the proxy base_url DIRECTLY into global Claude settings (C3)."""
        import src.LLMServer.app as app_mod

        fake_cfg = {
            'selected_agents': ['claude'],
            'agents': {'claude_installed': True, 'codex_installed': False},
        }
        with patch.object(app_mod, 'HOME', self.home_dir), \
             patch.object(app_mod, 'LOG_FILE', self.tmp_dir / 'sync.log'), \
             patch.object(app_mod, 'load_config', return_value=fake_cfg), \
             patch.object(app_mod, '_wait_engine_ready', return_value=True), \
             patch.object(app_mod, 'ensure_litellm_proxy', return_value='http://127.0.0.1:8180') as mock_proxy:
            app_mod._sync_external_harnesses('llamacpp', 65536, 'sk-test')

        parsed = json.loads((self.home_dir / '.claude' / 'settings.json').read_text(encoding='utf-8'))
        self.assertEqual(parsed['env']['ANTHROPIC_BASE_URL'], 'http://127.0.0.1:8180')
        self.assertIn('apiKeyHelper', parsed)
        # No isolated side file is ever created (C3).
        self.assertFalse((self.home_dir / '.claude' / 'llmcode.settings.json').exists())

    def test_litellm_proxy_sets_utf8_env(self):
        """Verifies ensure_litellm_proxy exports UTF-8 env vars so Windows cp1252 does not crash banner output."""
        import src.common.endpoint as ep

        mock_proc = MagicMock()
        mock_proc.pid = 42426  # int pid: register_role_pid JSON-serializes it (P0-10)
        mock_proc.poll.return_value = None
        fake_exe = self.tmp_dir / 'litellm.exe'
        fake_exe.write_text('', encoding='utf-8')
        fake_yaml = self.tmp_dir / 'litellm_proxy.yaml'
        fake_log = self.tmp_dir / 'litellm-proxy.log'

        with patch.object(ep, '_litellm_bin', return_value=fake_exe), \
             patch.object(ep, 'PROXY_CONFIG_FILE', fake_yaml), \
             patch.object(ep, 'PROXY_LOG_FILE', fake_log), \
             patch.object(ep, '_proxy', {'proc': None, 'signature': None, 'port': None}), \
             patch.object(ep, '_wait_ready'), \
             patch('subprocess.Popen', return_value=mock_proc) as mock_popen:
            url = ep.ensure_litellm_proxy('http://127.0.0.1:8080', 8080, 'llamacpp', 'sk-test')

        self.assertEqual(url, 'http://127.0.0.1:8180')
        popen_env = mock_popen.call_args.kwargs['env']
        self.assertEqual(popen_env['PYTHONUTF8'], '1')
        self.assertEqual(popen_env['PYTHONIOENCODING'], 'utf-8')
        self.assertIn(str(ep.REPO_ROOT), popen_env['PYTHONPATH'])
        yaml_text = fake_yaml.read_text(encoding='utf-8')
        self.assertIn('src.common.litellm_hooks.proxy_effort_hook', yaml_text)
        self.assertIn('supports_xhigh_reasoning_effort: true', yaml_text)
        self.assertIn('reasoning_effort_levels:', yaml_text)

    def test_reasoning_effort_normalizer_maps_high_to_xhigh(self):
        """Verifies LiteLLM pre-call normalizer maps high/max effort and large thinking budgets to xhigh."""
        from src.common.litellm_hooks import normalize_reasoning_effort_payload

        self.assertEqual(normalize_reasoning_effort_payload({'reasoning_effort': 'high'})['reasoning_effort'], 'xhigh')
        self.assertEqual(normalize_reasoning_effort_payload({'reasoning_effort': 'max'})['reasoning_effort'], 'xhigh')
        self.assertEqual(normalize_reasoning_effort_payload({'reasoning_effort': 'xhigh'})['reasoning_effort'], 'xhigh')
        self.assertEqual(normalize_reasoning_effort_payload({'reasoning_effort': 'medium'})['reasoning_effort'], 'medium')
        self.assertEqual(normalize_reasoning_effort_payload({'reasoning_effort': 'low'})['reasoning_effort'], 'low')

        oc_high = normalize_reasoning_effort_payload({'output_config': {'effort': 'high'}})
        self.assertEqual(oc_high['output_config']['effort'], 'xhigh')
        oc_med = normalize_reasoning_effort_payload({'output_config': {'effort': 'medium'}})
        self.assertEqual(oc_med['output_config']['effort'], 'medium')

        th_high = normalize_reasoning_effort_payload({'thinking': {'type': 'enabled', 'budget_tokens': 16000}})
        self.assertEqual(th_high['output_config']['effort'], 'xhigh')
        th_low = normalize_reasoning_effort_payload({'thinking': {'type': 'enabled', 'budget_tokens': 1024}})
        self.assertEqual(th_low['output_config']['effort'], 'low')

    def test_no_window_kwargs_on_windows(self):
        """Verifies no_window_kwargs returns CREATE_NO_WINDOW on Windows and empty dict on POSIX."""
        import src.common.paths as paths_mod

        with patch.object(paths_mod.os, 'name', 'nt'):
            kw = paths_mod.no_window_kwargs()
            self.assertIn('creationflags', kw)
            self.assertTrue(kw['creationflags'] & 0x08000000)

        with patch.object(paths_mod.os, 'name', 'posix'):
            self.assertEqual(paths_mod.no_window_kwargs(), {})

    def test_effort_survives_anthropic_adapter(self):
        """Ensure LiteLLM cannot reintroduce unsupported effort after the hook."""
        import yaml
        from src.common.endpoint import _proxy_yaml
        from src.common.litellm_hooks import normalize_reasoning_effort_payload
        from litellm.llms.anthropic.messages.adapters.handler import LiteLLMMessagesToCompletionTransformationHandler
        from litellm.llms.anthropic.messages.adapters.transformation import LiteLLMAnthropicMessagesAdapter

        proxy_cfg = yaml.safe_load(_proxy_yaml('http://127.0.0.1:8080', 'llamacpp'))
        model_info = proxy_cfg['model_list'][0]['model_info']

        cases = [
            ({'type': 'enabled', 'budget_tokens': 4096}, None, 'xhigh'),
            ({'type': 'enabled', 'budget_tokens': 2048}, None, 'medium'),
            ({'type': 'enabled', 'budget_tokens': 1024}, None, 'low'),
            ({'type': 'adaptive'}, 'high', 'xhigh'),
            ({'type': 'adaptive'}, 'xhigh', 'xhigh'),
            ({'type': 'adaptive'}, None, 'xhigh'),
            ({'type': 'adaptive'}, 'medium', 'medium'),
        ]
        adapter = LiteLLMAnthropicMessagesAdapter()
        for thinking, effort, expected in cases:
            with self.subTest(thinking=thinking, effort=effort):
                request = {'thinking': thinking}
                if effort:
                    request['output_config'] = {'effort': effort}
                normalize_reasoning_effort_payload(request)
                translated = {'model': 'openai/llamacpp'}
                adapter._translate_thinking_to_openai(request, translated, custom_llm_provider='openai')
                self.assertEqual(translated['reasoning_effort'], expected)

                completion_kwargs, _ = LiteLLMMessagesToCompletionTransformationHandler._prepare_completion_kwargs(
                    max_tokens=1024,
                    messages=[{'role': 'user', 'content': 'hi'}],
                    model='openai/llamacpp',
                    thinking=request.get('thinking'),
                    extra_kwargs={
                        'output_config': request.get('output_config'),
                        'model_info': model_info,
                    },
                )
                self.assertEqual(completion_kwargs['reasoning_effort'], expected)

    def test_stop_and_uninstall_preserve_mcp_servers(self):
        """Engine stop (revert_harness_configs) and uninstall (cleanup_agent_configs) keep CLI MCPs intact."""
        from src.common.harness_config import (
            cleanup_agent_configs,
            revert_harness_configs,
            write_claude_mcp_config,
            write_opencode_config,
        )

        mcp_servers = {
            'repowise': {'command': 'uvx', 'args': ['repowise', 'mcp', '--transport', 'stdio']},
            'tavily': {'command': 'npx', 'args': ['-y', 'tavily-mcp'], 'env': {'TAVILY_API_KEY': 'tvly-test'}},
        }
        oc_path = write_opencode_config(
            self.tmp_dir, 'llamacpp', 8080, context_limit=65536, mcp_servers=mcp_servers, home=self.home_dir
        )
        claude_mcp_path = write_claude_mcp_config(self.home_dir, mcp_servers=mcp_servers)
        cfg_dir = self.tmp_dir / 'config'
        mcp_sec = cfg_dir / 'mcp_secrets.json'
        mcp_sec.write_text('{"tavily": {"TAVILY_API_KEY": "tvly-test"}}\n', encoding='utf-8')

        # Engine stop reverts model/provider overrides but keeps opencode MCP servers.
        revert_harness_configs(home=self.home_dir, config_dir=cfg_dir)
        oc_after_stop = json.loads(oc_path.read_text(encoding='utf-8'))
        self.assertNotIn('model', oc_after_stop)
        self.assertIn('repowise', oc_after_stop['mcp']['servers'])
        self.assertIn('tavily', oc_after_stop['mcp']['servers'])

        # Uninstall deletes mcp_secrets.json but leaves CLI MCP entries untouched.
        cleanup_agent_configs(home=self.home_dir, config_dir=cfg_dir)
        self.assertFalse(mcp_sec.exists())
        oc_after_uninstall = json.loads(oc_path.read_text(encoding='utf-8'))
        self.assertIn('repowise', oc_after_uninstall['mcp']['servers'])
        self.assertIn('tavily', oc_after_uninstall['mcp']['servers'])
        claude_after_uninstall = json.loads(claude_mcp_path.read_text(encoding='utf-8'))
        self.assertIn('tavily', claude_after_uninstall['mcpServers'])


if __name__ == '__main__':
    unittest.main()