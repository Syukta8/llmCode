# -*- coding: utf-8 -*-
"""
Unit tests for Unsloth Studio headless serving pipeline:
  - Cross-platform support (Windows/Linux/macOS, GPU & CPU)
  - Isolated bin/<plat>/unsloth-venv + bin/<plat>/unsloth-studio installer
  - safe_model_path validation (local .gguf + HF GGUF org/repo[:QUANT], traversal & sidecar blocking)
  - Launch command (`unsloth run --disable-tools`), LAN binding parity with llama.cpp, custom_flags hardening
  - Minted `sk-unsloth-...` API key capture from log/auth dir into config/api_key + config/agent.env, and C2 stop wipe
"""
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from fastapi import HTTPException

from src.build import setup_binaries
from src.common.binary_flags import parse_and_sanitize_custom_flags
from src.common.paths import get_standard_alias, is_unsloth_supported
from src.LLMServer import app as server_app


class TestUnslothStudio(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.model_dir = self.root / 'models'
        self.model_dir.mkdir(parents=True, exist_ok=True)
        self.config_dir = self.root / 'config'
        self.config_dir.mkdir(parents=True, exist_ok=True)
        self.log_file = self.root / 'logs' / 'server.log'
        self.log_file.parent.mkdir(parents=True, exist_ok=True)
        self.studio_dir = self.root / 'bin' / 'linux' / 'unsloth-studio'
        self.studio_dir.mkdir(parents=True, exist_ok=True)
        self.api_key_file = self.config_dir / 'api_key'
        self.agent_env_file = self.config_dir / 'agent.env'
        self.fake_cli = self.studio_dir / 'unsloth_studio' / 'bin' / 'unsloth'
        self.fake_cli.parent.mkdir(parents=True, exist_ok=True)
        self.fake_cli.write_text('#!/bin/sh\n', encoding='utf-8')

    def tearDown(self):
        if server_app.log_handle is not None:
            server_app.log_handle.close()
            server_app.log_handle = None
        server_app.proc = None
        server_app.clear_api_key()
        self.tmp.cleanup()

    def test_cross_platform_support_and_alias(self):
        self.assertEqual(get_standard_alias('unsloth'), 'unsloth')
        self.assertTrue(is_unsloth_supported({'gpu': {'acceleration': 'cpu', 'name': ''}}))
        with patch('sys.platform', 'darwin'):
            self.assertTrue(is_unsloth_supported({'gpu': {'acceleration': 'metal', 'name': 'Apple M3'}}))

    def test_safe_model_path_gguf_and_hf_refs(self):
        gguf = self.model_dir / 'qwen.gguf'
        gguf.write_bytes(b'GGUF')
        mmproj = self.model_dir / 'mmproj-qwen.gguf'
        mmproj.write_bytes(b'GGUF')
        shard2 = self.model_dir / 'big-00002-of-00003.gguf'
        shard2.write_bytes(b'GGUF')
        outside = self.root / 'outside.gguf'
        outside.write_bytes(b'GGUF')

        with patch.object(server_app, 'MODEL_DIR', self.model_dir):
            self.assertEqual(server_app.safe_model_path(str(gguf), backend='unsloth'), gguf.resolve())
            self.assertEqual(
                server_app.safe_model_path('unsloth/Qwen4-35B-A3B-GGUF', backend='unsloth'),
                'unsloth/Qwen4-35B-A3B-GGUF',
            )
            self.assertEqual(
                server_app.safe_model_path('unsloth/Qwen4-35B-A3B-GGUF:UD-IQ4_XS', backend='unsloth'),
                'unsloth/Qwen4-35B-A3B-GGUF:UD-IQ4_XS',
            )
            for bad in (
                '../evil/repo',
                'org/repo:../bad',
                str(outside),
                str(mmproj),
                str(shard2),
            ):
                with self.assertRaises(HTTPException):
                    server_app.safe_model_path(bad, backend='unsloth')

    def test_custom_flags_strips_enable_tools_and_secure(self):
        cleaned = parse_and_sanitize_custom_flags('--enable-tools --secure -H 0.0.0.0 --ctx-size 8192')
        self.assertEqual(cleaned, ['--ctx-size', '8192'])

    def test_launch_unsloth_studio_and_capture_api_key(self):
        gguf = self.model_dir / 'qwen.gguf'
        gguf.write_bytes(b'GGUF')
        minted = 'sk-unsloth-AbCdEf1234567890'

        def fake_popen(args, **kwargs):
            # Simulate Unsloth Studio printing its minted key to the log file on boot
            stdout_fh = kwargs.get('stdout')
            if stdout_fh is not None:
                stdout_fh.write(f'Unsloth Studio ready. API key: {minted}\n')
                stdout_fh.flush()
            p = MagicMock()
            p.pid = 424242
            p.poll.return_value = None
            return p

        params = server_app.Deploy(
            path=str(gguf),
            backend='unsloth',
            alias='unsloth',
            lan_access=True,
            custom_flags='--enable-tools --secure --ctx-size 16384',
        )

        with patch.object(server_app, 'MODEL_DIR', self.model_dir), \
             patch.object(server_app, 'LOG_FILE', self.log_file), \
             patch.object(server_app, 'API_KEY_FILE', self.api_key_file), \
             patch.object(server_app, 'AGENT_ENV_FILE', self.agent_env_file), \
             patch.object(server_app, 'get_unsloth_cli', return_value=self.fake_cli), \
             patch.object(server_app, 'get_unsloth_studio_dir', return_value=self.studio_dir), \
             patch.object(server_app, 'sync_config'), \
             patch.object(server_app, 'register_role_pid'), \
             patch.object(server_app, 'subprocess') as mock_sub:
            mock_sub.DEVNULL = -1
            mock_sub.STDOUT = -2
            mock_sub.Popen.side_effect = fake_popen
            args = server_app.launch_backend_process('unsloth', gguf, params)

            self.assertEqual(args[0], str(self.fake_cli))
            self.assertEqual(args[1], 'run')
            self.assertIn('--disable-tools', args)
            self.assertIn('--host', args)
            self.assertEqual(args[args.index('--host') + 1], '0.0.0.0')
            self.assertNotIn('--enable-tools', args)
            self.assertNotIn('--secure', args)
            self.assertIn('--ctx-size', args)

            popen_env = mock_sub.Popen.call_args.kwargs['env']
            self.assertEqual(popen_env['UNSLOTH_STUDIO_HOME'], str(self.studio_dir))
            self.assertEqual(popen_env['UNSLOTH_DISABLE_TOOLS'], '1')

            self.assertEqual(server_app.get_current_api_key(), minted)
            self.assertEqual(self.api_key_file.read_text(encoding='utf-8').strip(), minted)
            agent_env = self.agent_env_file.read_text(encoding='utf-8')
            self.assertIn(f'OPENAI_API_KEY={minted}', agent_env)
            self.assertIn(f'UNSLOTH_STUDIO_AUTH_TOKEN={minted}', agent_env)

            # Stop contract clears captured key from memory and disk
            server_app.clear_api_key()
            self.assertIsNone(server_app.get_current_api_key())
            self.assertFalse(self.api_key_file.exists())
            self.assertFalse(self.agent_env_file.exists())

    def test_discover_key_from_studio_auth_dir(self):
        auth_dir = self.studio_dir / 'auth'
        auth_dir.mkdir(parents=True, exist_ok=True)
        (auth_dir / 'keys.json').write_text('{"api_key": "sk-unsloth-AuthDirKey999"}', encoding='utf-8')
        with patch.object(server_app, 'LOG_FILE', self.log_file):
            found = server_app.discover_unsloth_studio_key(0, self.studio_dir)
        self.assertEqual(found, 'sk-unsloth-AuthDirKey999')

    def test_install_unsloth_studio_isolated_venv(self):
        studio_dir = self.root / 'bin' / 'linux' / 'unsloth-studio'
        venv_dir = studio_dir / 'unsloth_studio'
        calls = []

        def fake_run(cmd, **kwargs):
            calls.append((cmd, kwargs.get('env')))
            if len(cmd) >= 3 and cmd[1:3] == ['-m', 'venv']:
                bin_dir = venv_dir / ('Scripts' if os.name == 'nt' else 'bin')
                bin_dir.mkdir(parents=True, exist_ok=True)
                (bin_dir / ('python.exe' if os.name == 'nt' else 'python3')).write_text('', encoding='utf-8')
            if any(str(a).startswith('unsloth') for a in cmd) and ('pip' in cmd or 'install' in cmd):
                bin_dir = venv_dir / ('Scripts' if os.name == 'nt' else 'bin')
                (bin_dir / ('unsloth.exe' if os.name == 'nt' else 'unsloth')).write_text('', encoding='utf-8')
            return MagicMock(returncode=0)

        with patch.object(setup_binaries, 'get_unsloth_venv_dir', return_value=venv_dir), \
             patch.object(setup_binaries, 'get_unsloth_studio_dir', return_value=studio_dir), \
             patch.object(setup_binaries, '_torch_index_url_for_hw', return_value='https://download.pytorch.org/whl/cu126'), \
             patch.object(setup_binaries.subprocess, 'run', side_effect=fake_run):
            ok = setup_binaries.install_unsloth_source({'gpu': {'acceleration': 'cuda'}}, upgrade=False)

        self.assertTrue(ok)
        setup_calls = [c for c in calls if len(c[0]) >= 3 and c[0][1:3] == ['studio', 'setup']]
        self.assertEqual(len(setup_calls), 1)
        self.assertEqual(setup_calls[0][1]['UNSLOTH_STUDIO_HOME'], str(studio_dir))

    def test_install_unsloth_uv_splits_torch_and_falls_back_on_r2_timeout(self):
        studio_dir = self.root / 'bin' / 'windows' / 'unsloth-studio'
        venv_dir = studio_dir / 'unsloth_studio'
        bin_dir = venv_dir / ('Scripts' if os.name == 'nt' else 'bin')
        bin_dir.mkdir(parents=True, exist_ok=True)
        (bin_dir / ('python.exe' if os.name == 'nt' else 'python3')).write_text('', encoding='utf-8')
        (bin_dir / ('uv.exe' if os.name == 'nt' else 'uv')).write_text('', encoding='utf-8')
        calls = []

        def fake_run(cmd, **kwargs):
            calls.append(list(cmd))
            # Simulate download-r2.pytorch.org connect timeout during hardware torch install
            if '--torch-backend=auto' in cmd:
                raise subprocess.CalledProcessError(1, cmd)
            if any(str(a).startswith('unsloth') for a in cmd) and 'install' in cmd:
                (bin_dir / ('unsloth.exe' if os.name == 'nt' else 'unsloth')).write_text('', encoding='utf-8')
            return MagicMock(returncode=0)

        with patch.object(setup_binaries, 'get_unsloth_venv_dir', return_value=venv_dir), \
             patch.object(setup_binaries, 'get_unsloth_studio_dir', return_value=studio_dir), \
             patch.object(setup_binaries, '_torch_index_url_for_hw', return_value='https://download.pytorch.org/whl/cu126'), \
             patch.object(setup_binaries.subprocess, 'run', side_effect=fake_run):
            ok = setup_binaries.install_unsloth_source({'gpu': {'acceleration': 'cuda'}}, upgrade=True)

        self.assertTrue(ok)
        torch_calls = [c for c in calls if '--torch-backend=auto' in c]
        unsloth_calls = [c for c in calls if any(str(a).startswith('unsloth>=') for a in c)]
        self.assertEqual(len(torch_calls), 1)
        self.assertIn('torch', torch_calls[0])
        self.assertNotIn('unsloth>=2026.4.1', torch_calls[0])
        self.assertEqual(len(unsloth_calls), 1)
        self.assertNotIn('--torch-backend=auto', unsloth_calls[0])
        self.assertIn('--upgrade-package', unsloth_calls[0])


if __name__ == '__main__':
    unittest.main()
