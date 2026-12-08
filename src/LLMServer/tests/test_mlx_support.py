# -*- coding: utf-8 -*-
"""
Cross-platform unit & integration tests for Apple Silicon MLX (mlx-lm) support:
  - Platform detection & isolated bin/macos/mlx-venv installer
  - Generic HF/MLX safetensors directory discovery & metadata parsing
  - safe_model_path validation (local MLX dir, HF repo ID passthrough, GGUF regression)
  - mlx_lm.server launch args, loopback enforcement, and authenticated LAN LiteLLM proxy
  - HF search/files endpoints with format=mlx
"""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from fastapi import HTTPException
from fastapi.testclient import TestClient

from src.common.endpoint import _proxy_yaml
from src.common.paths import get_standard_alias
from src.build import setup_binaries
from src.LLMServer import app as server_app


class TestMlxSupport(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.model_dir = self.root / 'models'
        self.model_dir.mkdir(parents=True, exist_ok=True)

    def tearDown(self):
        self.tmp.cleanup()

    def _make_mlx_dir(self, name: str = 'mlx-community__Qwen2.5-Coder-7B-4bit') -> Path:
        d = self.model_dir / name
        d.mkdir(parents=True, exist_ok=True)
        (d / 'config.json').write_text(json.dumps({
            'model_type': 'qwen2',
            'max_position_embeddings': 32768,
            'num_hidden_layers': 28,
            'num_key_value_heads': 4,
            'quantization': {'bits': 4, 'group_size': 64},
        }), encoding='utf-8')
        (d / 'model-00001-of-00001.safetensors').write_bytes(b'\x00' * 1024)
        return d

    def test_standard_alias(self):
        self.assertEqual(get_standard_alias('mlx'), 'mlx')

    def test_hf_dir_detection_and_metadata(self):
        mlx_dir = self._make_mlx_dir()
        self.assertTrue(server_app.is_hf_model_dir(mlx_dir))
        meta = server_app.get_hf_dir_metadata(mlx_dir)
        self.assertEqual(meta['architecture'], 'qwen2')
        self.assertEqual(meta['context_length'], 32768)
        self.assertEqual(meta['quantization_bits'], 4)
        self.assertEqual(meta['block_count'], 28)
        self.assertEqual(meta['head_count_kv'], 4)
        self.assertEqual(meta['size_bytes'], 1024)

        empty_dir = self.model_dir / 'incomplete'
        empty_dir.mkdir()
        (empty_dir / 'config.json').write_text('{}', encoding='utf-8')
        self.assertFalse(server_app.is_hf_model_dir(empty_dir))

    def test_safe_model_path_mlx_and_gguf(self):
        mlx_dir = self._make_mlx_dir()
        gguf_file = self.model_dir / 'test.gguf'
        gguf_file.write_bytes(b'GGUF')

        with patch.object(server_app, 'MODEL_DIR', self.model_dir):
            self.assertEqual(server_app.safe_model_path(str(mlx_dir), backend='mlx'), mlx_dir.resolve())
            self.assertEqual(
                server_app.safe_model_path('mlx-community/Qwen2.5-Coder-7B-Instruct-4bit', backend='mlx'),
                'mlx-community/Qwen2.5-Coder-7B-Instruct-4bit',
            )
            with self.assertRaises(HTTPException):
                server_app.safe_model_path(str(self.root / 'outside'), backend='mlx')
            with self.assertRaises(HTTPException):
                server_app.safe_model_path(str(mlx_dir), backend='llama.cpp')
            self.assertEqual(server_app.safe_model_path(str(gguf_file), backend='llama.cpp'), gguf_file.resolve())

    def test_api_models_lists_both_gguf_and_mlx(self):
        self._make_mlx_dir()
        (self.model_dir / 'sample.gguf').write_bytes(b'GGUF')
        client = TestClient(server_app.app)
        with patch.object(server_app, 'MODEL_DIR', self.model_dir), \
             patch.object(server_app, 'get_gguf_metadata', return_value={}):
            r = client.get('/api/models')
            self.assertEqual(r.status_code, 200)
            formats = {m['format'] for m in r.json()['models']}
            self.assertEqual(formats, {'gguf', 'mlx'})

    def test_launch_mlx_rejected_off_apple_silicon(self):
        params = server_app.Deploy(path='mlx-community/Qwen2.5-Coder-7B-Instruct-4bit', backend='mlx')
        with patch.object(server_app, 'is_apple_silicon', return_value=False), \
             patch.object(server_app, 'sync_config', return_value={}), \
             patch.object(server_app, 'rotate_api_key', return_value='test-key'):
            with self.assertRaises(HTTPException) as ctx:
                server_app.launch_backend_process('mlx', params.path, params)
            self.assertEqual(ctx.exception.status_code, 400)
            self.assertIn('Apple Silicon', ctx.exception.detail)

    def test_launch_mlx_forces_loopback_and_passes_flags(self):
        fake_py = self.root / 'bin' / 'macos' / 'mlx-venv' / 'bin' / 'python3'
        fake_py.parent.mkdir(parents=True, exist_ok=True)
        fake_py.write_text('#!/bin/sh\n', encoding='utf-8')
        mlx_dir = self._make_mlx_dir()
        fake_proc = MagicMock()
        fake_proc.poll.return_value = None
        fake_proc.pid = 4242

        params = server_app.Deploy(
            path=str(mlx_dir),
            backend='mlx',
            alias='mlx',
            lan_access=True,
            mlx_max_tokens=8192,
            mlx_draft_model='mlx-community/Qwen2.5-Coder-0.5B-Instruct-4bit',
            mlx_trust_remote_code=True,
            temp=0.3,
            top_p=0.9,
        )

        with patch.object(server_app, 'MODEL_DIR', self.model_dir), \
             patch.object(server_app, 'LOG_FILE', self.root / 'server.log'), \
             patch.object(server_app, 'is_apple_silicon', return_value=True), \
             patch.object(server_app, 'get_mlx_python', return_value=fake_py), \
             patch.object(server_app, 'sync_config', return_value={}), \
             patch.object(server_app, 'rotate_api_key', return_value='test-key'), \
             patch('src.common.process.PIDS_DIR', self.root / 'pids'), \
             patch('src.common.process.PID_FILE', self.root / 'llmserver.pid'), \
             patch.object(server_app.time, 'sleep', return_value=None), \
             patch.object(server_app.subprocess, 'Popen', return_value=fake_proc) as popen_mock:
            try:
                args = server_app.launch_backend_process('mlx', mlx_dir, params)
                # P0-1: engine ownership registered in the per-role PID registry.
                reg = self.root / 'pids' / 'engine.json'
                self.assertTrue(reg.is_file())
                self.assertEqual(json.loads(reg.read_text(encoding='utf-8'))['pid'], 4242)
                self.assertEqual(args[0], str(fake_py))
                self.assertEqual(args[1:3], ['-m', 'mlx_lm.server'])
                self.assertIn('--host', args)
                self.assertEqual(args[args.index('--host') + 1], '127.0.0.1')
                self.assertEqual(args[args.index('--max-tokens') + 1], '8192')
                self.assertEqual(args[args.index('--draft-model') + 1], 'mlx-community/Qwen2.5-Coder-0.5B-Instruct-4bit')
                self.assertIn('--trust-remote-code', args)
                mlx_calls = [c for c in popen_mock.call_args_list if c.args and c.args[0][0] == str(fake_py)]
                self.assertEqual(len(mlx_calls), 1)
                self.assertEqual(server_app.runtime_state['active']['upstream_model'], str(mlx_dir))
            finally:
                if server_app.log_handle:
                    server_app.log_handle.close()
                    server_app.log_handle = None
                server_app.proc = None

    def test_proxy_yaml_and_lan_bind_for_mlx(self):
        yaml_text = _proxy_yaml('http://127.0.0.1:8080', 'mlx', upstream_model='/models/qwen-mlx')
        self.assertIn('model_name: "mlx"', yaml_text)
        self.assertIn('model: "openai//models/qwen-mlx"', yaml_text)

        with patch.object(server_app, 'load_config', return_value={'selected_agents': [], 'agents': {}}), \
             patch.object(server_app, 'LOG_FILE', self.root / 'sync.log'), \
             patch.object(server_app, '_wait_engine_ready', return_value=True), \
             patch.object(server_app, 'ensure_litellm_proxy', return_value='http://127.0.0.1:8180') as ensure_mock:
            server_app._sync_external_harnesses(
                'mlx', 8192, 'secret-key', backend='mlx', upstream_model='/models/qwen-mlx', lan_access=True
            )
            ensure_mock.assert_called_once_with(
                f'http://127.0.0.1:{server_app.PORT}',
                server_app.PORT,
                'mlx',
                'secret-key',
                upstream_model='/models/qwen-mlx',
                bind_host='0.0.0.0',
            )

    def test_hf_search_and_files_mlx_format(self):
        client = TestClient(server_app.app)
        with patch.object(server_app, 'http_json', return_value=[
            {'id': 'mlx-community/Qwen2.5-Coder-7B-Instruct-4bit', 'downloads': 1000, 'likes': 50}
        ]) as http_mock:
            r = client.get('/api/hf/search?q=Qwen&format=mlx')
            self.assertEqual(r.status_code, 200)
            self.assertEqual(r.json()['format'], 'mlx')
            self.assertIn('filter=mlx', http_mock.call_args[0][0])

        with patch.object(server_app, 'http_json', return_value=[
            {'type': 'file', 'path': 'config.json', 'size': 2000},
            {'type': 'file', 'path': 'model.safetensors', 'size': 4_000_000_000},
            {'type': 'file', 'path': 'README.md', 'size': 500},
        ]):
            r = client.get('/api/hf/files?repo=mlx-community/Qwen2.5-Coder-7B-Instruct-4bit&format=mlx')
            self.assertEqual(r.status_code, 200)
            data = r.json()
            self.assertEqual(data['format'], 'mlx')
            self.assertEqual(len(data['files']), 2)
            self.assertAlmostEqual(data['total_gb'], 4.0, places=1)

    def test_install_mlx_lm_guards_platform(self):
        with patch.object(setup_binaries, 'is_apple_silicon', return_value=False):
            self.assertFalse(setup_binaries.install_mlx_lm())

        venv_dir = self.root / 'bin' / 'macos' / 'mlx-venv'
        with patch.object(setup_binaries, 'is_apple_silicon', return_value=True), \
             patch.object(setup_binaries, 'get_mlx_venv_dir', return_value=venv_dir), \
             patch.object(setup_binaries.subprocess, 'run') as run_mock:
            self.assertTrue(setup_binaries.install_mlx_lm(upgrade=True))
            self.assertEqual(run_mock.call_count, 4)


if __name__ == '__main__':
    unittest.main()
