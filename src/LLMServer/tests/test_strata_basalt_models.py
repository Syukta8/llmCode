# -*- coding: utf-8 -*-
"""
Unit tests for Strata & Basalt Hugging Face search/files/download and local discovery:
  - /api/hf/search omits broken HF filter= tag for strata/basalt and appends format keyword
  - /api/hf/files lists .basalt files for basalt and .strata/.gguf (sorted .strata first) for strata
  - /api/hf/download validates .basalt and .strata extensions and rejects traversal
  - /api/models discovers .strata and .basalt packs and flags Strata vision/MTP sidecars
  - safe_model_path(..., backend='strata') accepts primary .strata and .gguf while rejecting sidecars
"""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi import HTTPException
from fastapi.testclient import TestClient

from src.LLMServer import app as server_app


class TestStrataBasaltModels(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.model_dir = self.root / 'models'
        self.model_dir.mkdir(parents=True, exist_ok=True)
        self.client = TestClient(server_app.app)

    def tearDown(self):
        self.tmp.cleanup()

    def test_hf_search_strata_and_basalt_use_keyword_without_filter_tag(self):
        seen_urls = []

        def fake_http_json(url, timeout=14):
            seen_urls.append(url)
            return [{'id': 'strata-engine/Qwen4-35B-A3B-Strata', 'downloads': 1000, 'likes': 50}]

        with patch.object(server_app, 'http_json', side_effect=fake_http_json):
            r1 = self.client.get('/api/hf/search?q=Qwen4&format=strata')
            r2 = self.client.get('/api/hf/search?q=Qwen4&format=basalt')
            r3 = self.client.get('/api/hf/search?q=Qwen4&format=gguf')

        self.assertEqual(r1.status_code, 200)
        self.assertEqual(r1.json()['format'], 'strata')
        self.assertNotIn('filter=', seen_urls[0])
        self.assertIn('search=Qwen4+strata', seen_urls[0])

        self.assertEqual(r2.status_code, 200)
        self.assertEqual(r2.json()['format'], 'basalt')
        self.assertNotIn('filter=', seen_urls[1])
        self.assertIn('search=Qwen4+basalt', seen_urls[1])

        self.assertEqual(r3.status_code, 200)
        self.assertIn('filter=gguf', seen_urls[2])

    def test_hf_files_basalt_and_strata_filtering(self):
        fake_tree = [
            {'type': 'file', 'path': 'README.md', 'size': 1024},
            {'type': 'file', 'path': 'Qwen4-PLE.gguf', 'size': 2_000_000_000},
            {'type': 'file', 'path': 'Qwen4-Compact.strata', 'size': 11_000_000_000},
            {'type': 'file', 'path': 'Qwen4-NVFP4.basalt', 'size': 34_000_000_000},
        ]
        with patch.object(server_app, 'http_json', return_value=fake_tree):
            rb = self.client.get('/api/hf/files?repo=jesdga/Qwen4-35B-A3B-Basalt&format=basalt')
            rs = self.client.get('/api/hf/files?repo=strata-engine/Qwen4-35B-A3B-Strata&format=strata')

        self.assertEqual(rb.status_code, 200)
        self.assertEqual([f['filename'] for f in rb.json()['files']], ['Qwen4-NVFP4.basalt'])

        self.assertEqual(rs.status_code, 200)
        self.assertEqual([f['filename'] for f in rs.json()['files']], ['Qwen4-Compact.strata', 'Qwen4-PLE.gguf'])

    def test_hf_download_validates_basalt_and_strata_extensions(self):
        with patch.object(server_app, 'MODEL_DIR', self.model_dir):
            r_bad_ext = self.client.post('/api/hf/download', json={
                'repo': 'jesdga/Qwen4-35B-A3B-Basalt',
                'filename': 'model.gguf',
                'format': 'basalt',
            })
            self.assertEqual(r_bad_ext.status_code, 400)

            r_trav = self.client.post('/api/hf/download', json={
                'repo': 'strata-engine/Qwen4-35B-A3B-Strata',
                'filename': '../evil.strata',
                'format': 'strata',
            })
            self.assertEqual(r_trav.status_code, 400)

    def test_local_discovery_and_safe_model_path_for_strata_and_basalt(self):
        strata_pack = self.model_dir / 'Inkling-2-Mini-SQ-10.strata'
        strata_pack.write_bytes(b'STRATA')
        strata_vis = self.model_dir / 'Inkling-2-Mini-Vision.strata'
        strata_vis.write_bytes(b'STRATA')
        strata_mtp = self.model_dir / 'Qwen4-MTP.strata'
        strata_mtp.write_bytes(b'STRATA')
        gguf = self.model_dir / 'qwen.gguf'
        gguf.write_bytes(b'GGUF')
        basalt_pack = self.model_dir / 'Inkling-2-Mini-NVFP4.basalt'
        basalt_pack.write_bytes(b'BASALT')

        with patch.object(server_app, 'MODEL_DIR', self.model_dir), \
             patch.object(server_app, 'get_gguf_metadata', return_value={}):
            r = self.client.get('/api/models')
            self.assertEqual(r.status_code, 200)
            by_name = {m['name']: m for m in r.json()['models']}
            self.assertEqual(by_name['Inkling-2-Mini-SQ-10.strata']['format'], 'strata')
            self.assertFalse(by_name['Inkling-2-Mini-SQ-10.strata']['mmproj'])
            self.assertTrue(by_name['Inkling-2-Mini-Vision.strata']['mmproj'])
            self.assertTrue(by_name['Qwen4-MTP.strata']['mtp_sidecar'])
            self.assertEqual(by_name['Inkling-2-Mini-NVFP4.basalt']['format'], 'basalt')

            self.assertEqual(server_app.safe_model_path(str(strata_pack), backend='strata'), strata_pack.resolve())
            self.assertEqual(server_app.safe_model_path(str(gguf), backend='strata'), gguf.resolve())
            self.assertEqual(server_app.safe_model_path(str(basalt_pack), backend='basalt'), basalt_pack.resolve())
            with self.assertRaises(HTTPException):
                server_app.safe_model_path(str(strata_vis), backend='strata')
            with self.assertRaises(HTTPException):
                server_app.safe_model_path(str(strata_mtp), backend='strata')


if __name__ == '__main__':
    unittest.main()
