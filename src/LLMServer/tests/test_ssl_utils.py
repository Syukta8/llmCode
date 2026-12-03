"""Unit tests for shared SSL CA bundle resolution (`src/common/ssl_utils.py`)."""
import os
import ssl
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.common import ssl_utils
from src.LLMServer import app as server_app


class TestSslUtils(unittest.TestCase):
    def test_prefers_explicit_ssl_cert_file_env(self):
        with tempfile.NamedTemporaryFile(delete=False) as tf:
            ca_file = tf.name
        try:
            env = {k: v for k, v in os.environ.items() if k not in ('SSL_CERT_FILE', 'REQUESTS_CA_BUNDLE', 'CURL_CA_BUNDLE', 'SSL_CERT_DIR')}
            env['SSL_CERT_FILE'] = ca_file
            with patch.dict(os.environ, env, clear=True), \
                 patch('ssl.create_default_context') as mock_ctx:
                ssl_utils.get_ssl_context()
                mock_ctx.assert_called_once_with(cafile=ca_file)
        finally:
            os.unlink(ca_file)

    def test_uses_certifi_bundle_when_no_env_override(self):
        with tempfile.NamedTemporaryFile(delete=False) as tf:
            fake_certifi_pem = tf.name
        try:
            env = {k: v for k, v in os.environ.items() if k not in ('SSL_CERT_FILE', 'REQUESTS_CA_BUNDLE', 'CURL_CA_BUNDLE', 'SSL_CERT_DIR')}
            fake_certifi = MagicMock()
            fake_certifi.where.return_value = fake_certifi_pem
            with patch.dict(os.environ, env, clear=True), \
                 patch.dict(sys.modules, {'certifi': fake_certifi}), \
                 patch('ssl.create_default_context') as mock_ctx:
                ssl_utils.get_ssl_context()
                mock_ctx.assert_called_once_with(cafile=fake_certifi_pem)
        finally:
            os.unlink(fake_certifi_pem)

    def test_falls_back_to_default_context_without_certifi(self):
        env = {k: v for k, v in os.environ.items() if k not in ('SSL_CERT_FILE', 'REQUESTS_CA_BUNDLE', 'CURL_CA_BUNDLE', 'SSL_CERT_DIR')}
        with patch.dict(os.environ, env, clear=True), \
             patch.dict(sys.modules, {'certifi': None}), \
             patch('ssl.create_default_context') as mock_ctx:
            ssl_utils.get_ssl_context()
            mock_ctx.assert_called_once_with()

    def test_http_json_passes_ssl_context(self):
        sentinel_ctx = ssl.create_default_context()
        mock_resp = MagicMock()
        mock_resp.read.return_value = b'{"ok": true}'
        with patch.object(server_app, 'get_ssl_context', return_value=sentinel_ctx), \
             patch('urllib.request.urlopen') as mock_urlopen:
            mock_urlopen.return_value.__enter__.return_value = mock_resp
            data = server_app.http_json('https://huggingface.co/api/models', timeout=5)
            self.assertEqual(data, {'ok': True})
            self.assertIs(mock_urlopen.call_args.kwargs.get('context'), sentinel_ctx)


if __name__ == '__main__':
    unittest.main()
