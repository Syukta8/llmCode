# -*- coding: utf-8 -*-
"""
Unit & integration tests for Inkling 2 Mini / DSpark speculative decoding support:
  - Sibling dspark-*.gguf sidecar discovery & /api/models flagging
  - Unified speculative mode resolution (auto, draft-dspark, draft-mtp, legacy on, off)
  - llama-server CLI flag emission (omits MTP n-max/p-min defaults for DSpark, preserves explicit custom overrides)
  - llmcode.py serve CLI parity (--spec-mode & dspark-*.gguf exclusion from default model scan)
"""
import argparse
import struct
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from fastapi import HTTPException
from fastapi.testclient import TestClient

import llmcode
from src.LLMServer import app as server_app


def _minimal_gguf_bytes(kv_u32=None) -> bytes:
    """Returns a valid GGUF v3 header with optional uint32 KV entries so GGUF parsers read real metadata."""
    entries = list((kv_u32 or {}).items())
    buf = bytearray(b'GGUF' + struct.pack('<IQQ', 3, 0, len(entries)))
    for key, val in entries:
        kb = key.encode('utf-8')
        buf += struct.pack('<Q', len(kb)) + kb + struct.pack('<II', 4, int(val))
    if len(buf) < 32:
        buf += b'\x00' * (32 - len(buf))
    return bytes(buf)


class TestDSparkSupport(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.model_dir = self.root / 'models'
        self.inkling_dir = self.model_dir / 'unsloth__Inkling-2-Mini-GGUF'
        self.inkling_dir.mkdir(parents=True, exist_ok=True)
        self.main_gguf = self.inkling_dir / 'Inkling-2-Mini-UD-Q8_K_XL.gguf'
        self.dspark_gguf = self.inkling_dir / 'dspark-Inkling-2-Mini-Q8_0.gguf'
        self.mmproj_gguf = self.inkling_dir / 'mmproj-F16.gguf'
        self.main_gguf.write_bytes(_minimal_gguf_bytes())
        self.dspark_gguf.write_bytes(_minimal_gguf_bytes())
        self.mmproj_gguf.write_bytes(_minimal_gguf_bytes())

        self.fake_llama = self.root / 'llama-server.exe'
        self.fake_llama.write_bytes(b'MZ')
        self.log_file = self.root / 'server.log'

    def tearDown(self):
        self.tmp.cleanup()

    def test_find_sibling_dspark_and_models_api(self):
        sib = server_app.find_sibling_dspark(self.main_gguf)
        self.assertIsNotNone(sib)
        self.assertEqual(Path(sib['path']).resolve(), self.dspark_gguf.resolve())
        self.assertEqual(sib['name'], 'dspark-Inkling-2-Mini-Q8_0.gguf')
        self.assertIsNone(server_app.find_sibling_dspark(self.dspark_gguf))

        with patch.object(server_app, 'MODEL_DIR', self.model_dir):
            client = TestClient(server_app.app)
            resp = client.get('/api/models')
            self.assertEqual(resp.status_code, 200)
            by_name = {m['name']: m for m in resp.json()['models']}
            self.assertIn('Inkling-2-Mini-UD-Q8_K_XL.gguf', by_name)
            self.assertIn('dspark-Inkling-2-Mini-Q8_0.gguf', by_name)
            self.assertTrue(by_name['dspark-Inkling-2-Mini-Q8_0.gguf']['dspark'])
            self.assertFalse(by_name['Inkling-2-Mini-UD-Q8_K_XL.gguf']['dspark'])
            self.assertEqual(
                by_name['Inkling-2-Mini-UD-Q8_K_XL.gguf']['sibling_dspark']['name'],
                'dspark-Inkling-2-Mini-Q8_0.gguf',
            )

    def _run_start(self, params: server_app.Deploy, meta_override=None):
        fake_proc = MagicMock()
        fake_proc.pid = 42424
        fake_proc.poll.return_value = None
        meta = {
            'architecture': 'inkling2',
            'context_length': 1048576,
            'nextn_predict_layers': 0,
            'sibling_mmproj': {'path': str(self.mmproj_gguf), 'name': self.mmproj_gguf.name, 'size_gb': 0.64},
            'sibling_dspark': {'path': str(self.dspark_gguf), 'name': self.dspark_gguf.name, 'size_gb': 0.50},
        }
        if meta_override:
            meta.update(meta_override)

        with patch.object(server_app, 'MODEL_DIR', self.model_dir), \
             patch.object(server_app, 'LOG_FILE', self.log_file), \
             patch.object(server_app, 'get_llama_server_binary', return_value=self.fake_llama), \
             patch.object(server_app, 'get_binary_supported_flags', return_value=set()), \
             patch.object(server_app, 'get_gguf_metadata', return_value=meta), \
             patch.object(server_app, 'sync_config', return_value={}), \
             patch.object(server_app, 'rotate_api_key', return_value='test-key'), \
             patch.object(server_app.time, 'sleep', return_value=None), \
             patch('src.common.process.PIDS_DIR', self.root / 'pids'), \
             patch('src.common.process.PID_FILE', self.root / 'llmserver.pid'), \
             patch.object(server_app.subprocess, 'Popen', return_value=fake_proc) as mock_popen:
            try:
                args = server_app.launch_backend_process('llama.cpp', self.main_gguf, params)
                self.assertTrue(mock_popen.called)
                return args, dict(server_app.runtime_state['active'])
            finally:
                if server_app.log_handle is not None:
                    server_app.log_handle.close()
                    server_app.log_handle = None
                server_app.proc = None

    def test_auto_mode_emits_dspark_without_mtp_pmin_default(self):
        params = server_app.Deploy(
            path=str(self.main_gguf),
            backend='llama.cpp',
            layers=99,
            mtp_mode='auto',
            spec_draft_n_max=16,
            spec_draft_p_min=0.75,
            custom_flags='--spec-type draft-mtp --model-draft /stale.gguf --spec-draft-p-min 0.2',
        )
        args, active = self._run_start(params)
        self.assertIn('--spec-type', args)
        self.assertEqual(args[args.index('--spec-type') + 1], 'draft-dspark')
        self.assertIn('--spec-draft-model', args)
        self.assertEqual(args[args.index('--spec-draft-model') + 1], str(self.dspark_gguf))
        self.assertIn('--spec-draft-ngl', args)
        self.assertEqual(args[args.index('--spec-draft-ngl') + 1], '99')
        self.assertNotIn('--spec-draft-n-max', args)
        self.assertNotIn('--model-draft', args)
        # Explicit user override in custom_flags preserved for DSpark, while default 0.75 is not injected
        self.assertIn('--spec-draft-p-min', args)
        self.assertEqual(args[args.index('--spec-draft-p-min') + 1], '0.2')
        self.assertEqual(active['spec_type'], 'draft-dspark')
        self.assertTrue(active['dspark_active'])
        self.assertFalse(active['mtp_active'])
        # P0-6 fail-closed: probe returned no supported flags -> fork-only flags never emitted.
        self.assertNotIn('--ple', args)
        self.assertNotIn('--lazy-mode', args)

    def test_auto_mode_dspark_omits_pmin_when_not_in_custom_flags(self):
        params = server_app.Deploy(
            path=str(self.main_gguf),
            backend='llama.cpp',
            layers=99,
            mtp_mode='auto',
        )
        args, _ = self._run_start(params)
        self.assertEqual(args[args.index('--spec-type') + 1], 'draft-dspark')
        self.assertNotIn('--spec-draft-p-min', args)
        self.assertNotIn('--spec-draft-n-max', args)

    def test_off_mode_disables_dspark(self):
        params = server_app.Deploy(
            path=str(self.main_gguf),
            backend='llama.cpp',
            layers=99,
            mtp_mode='off',
        )
        args, active = self._run_start(params)
        self.assertNotIn('--spec-type', args)
        self.assertNotIn('--spec-draft-model', args)
        self.assertEqual(active['spec_type'], 'none')

    def test_legacy_on_and_draft_mtp_modes(self):
        for mode in ('on', 'draft-mtp'):
            params = server_app.Deploy(
                path=str(self.main_gguf),
                backend='llama.cpp',
                layers=99,
                mtp_mode=mode,
                spec_draft_n_max=8,
                spec_draft_p_min=0.6,
            )
            args, _ = self._run_start(params, meta_override={'sibling_dspark': None, 'nextn_predict_layers': 1})
            self.assertEqual(args[args.index('--spec-type') + 1], 'draft-mtp')
            self.assertEqual(args[args.index('--spec-draft-n-max') + 1], '8')
            self.assertEqual(args[args.index('--spec-draft-p-min') + 1], '0.6')
            self.assertNotIn('--spec-draft-model', args)

    def test_llmcode_serve_cli_parity(self):
        base_ns = dict(
            model='',
            backend='llama.cpp',
            layers=99,
            context=8192,
            parallel=1,
            threads=4,
            threads_batch=6,
            batch=2048,
            ubatch=256,
            temp=0.2,
            top_p=0.95,
            top_k=40,
            min_p=0.05,
            repeat_penalty=1.05,
            flash_attn='on',
            kv_cache='q8_0',
            port=8080,
            host='127.0.0.1',
            alias='inkling',
            mmproj_mode='auto',
            spec_mode='auto',
            reasoning='on',
            custom_flags='',
        )
        # P1-3/P0-1: cmd_serve now runs via Popen + role registry; mock Popen with an int pid.
        fake_proc = MagicMock()
        fake_proc.pid = 42425
        fake_proc.poll.return_value = None
        fake_proc.wait.return_value = 0
        with patch.object(llmcode, 'MODEL_DIR', self.model_dir), \
             patch.object(llmcode, 'sync_config'), \
             patch.object(llmcode, 'get_llama_server_binary', return_value=self.fake_llama), \
             patch.object(llmcode, 'get_binary_supported_flags', return_value=set()), \
             patch('src.common.process.PIDS_DIR', self.root / 'pids'), \
             patch('src.common.process.PID_FILE', self.root / 'llmserver.pid'), \
             patch('src.common.endpoint.stop_litellm_proxy') as mock_stop_proxy, \
             patch('src.common.harness_config.revert_harness_configs', return_value=[]) as mock_revert, \
             patch.object(llmcode.subprocess, 'Popen', return_value=fake_proc) as mock_popen:
            rc = llmcode.cmd_serve(argparse.Namespace(**base_ns))
            self.assertEqual(rc, 0)
            cmd = mock_popen.call_args[0][0]
            # Default selection skipped dspark-*.gguf and picked main model
            self.assertEqual(Path(cmd[cmd.index('--model') + 1]).resolve(), self.main_gguf.resolve())
            self.assertEqual(cmd[cmd.index('--spec-type') + 1], 'draft-dspark')
            self.assertEqual(Path(cmd[cmd.index('--spec-draft-model') + 1]).resolve(), self.dspark_gguf.resolve())
            self.assertEqual(cmd[cmd.index('--spec-draft-ngl') + 1], '99')
            # P0-6 fail-closed: empty probe result never yields fork-only flags.
            self.assertNotIn('--ple', cmd)
            self.assertNotIn('--lazy-mode', cmd)

            # --spec-mode off omits DSpark flags
            mock_popen.reset_mock()
            off_ns = dict(base_ns, spec_mode='off')
            rc2 = llmcode.cmd_serve(argparse.Namespace(**off_ns))
            self.assertEqual(rc2, 0)
            cmd2 = mock_popen.call_args[0][0]
            self.assertNotIn('--spec-type', cmd2)
            self.assertNotIn('--spec-draft-model', cmd2)

        # C2: engine exit tears down proxy and reverts harness configs when no dashboard is live.
        mock_stop_proxy.assert_called()
        mock_revert.assert_called()

    def test_dflash2_muse_glimmer_discovery_and_auto_alignment(self):
        muse_dir = self.model_dir / 'unsloth__Muse-Glimmer-1.5-30B-GGUF'
        muse_dir.mkdir(parents=True, exist_ok=True)
        muse_main = muse_dir / 'Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf'
        muse_dflash = muse_dir / 'dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf'
        muse_main.write_bytes(_minimal_gguf_bytes())
        muse_dflash.write_bytes(_minimal_gguf_bytes({'dflash.selector_rank': 256, 'dflash.selector_top_k': 16}))

        sib = server_app.find_sibling_dspark(muse_main)
        self.assertIsNotNone(sib)
        self.assertEqual(sib['name'], 'dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf')
        self.assertEqual(sib['spec_type'], 'draft-dflash2')
        self.assertIsNone(server_app.find_sibling_dspark(muse_dflash))

        with patch.object(server_app, 'MODEL_DIR', self.model_dir):
            with self.assertRaises(HTTPException):
                server_app.safe_model_path(str(muse_dflash), backend='llama.cpp')
            client = TestClient(server_app.app)
            resp = client.get('/api/models')
            self.assertEqual(resp.status_code, 200)
            by_name = {m['name']: m for m in resp.json()['models']}
            self.assertTrue(by_name['dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf']['dspark'])
            self.assertEqual(by_name['dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf']['dflash_spec_type'], 'draft-dflash2')
            self.assertEqual(
                by_name['Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf']['sibling_dspark']['spec_type'],
                'draft-dflash2',
            )

        # Both auto and explicit draft-dspark on a DFlash2 sidecar emit --spec-type draft-dflash2
        for req_mode, expected in (('auto', 'draft-dflash2'), ('draft-dspark', 'draft-dflash2'), ('draft-dflash', 'draft-dflash')):
            params = server_app.Deploy(
                path=str(muse_main),
                backend='llama.cpp',
                layers=99,
                mtp_mode=req_mode,
            )
            args, active = self._run_start(
                params,
                meta_override={
                    'architecture': 'muse-glimmer',
                    'sibling_mmproj': None,
                    'sibling_dspark': sib,
                },
            )
            self.assertEqual(args[args.index('--spec-type') + 1], expected)
            self.assertEqual(Path(args[args.index('--spec-draft-model') + 1]).resolve(), muse_dflash.resolve())
            self.assertEqual(active['spec_type'], expected)
            self.assertTrue(active['dspark_active'])


if __name__ == '__main__':
    unittest.main()
