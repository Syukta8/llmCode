"""Unit tests for Blackwell (sm_120) CUDA Graph, Windows TDR batch guards, and crash diagnostics."""
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.common import paths
from src.LLMServer import app as server_app


BLACKWELL_HW = {
    'gpu': {
        'available': True,
        'acceleration': 'cuda',
        'name': 'NVIDIA GeForce RTX 5090',
        'compute_capability': '12.0',
    }
}
ADA_HW = {
    'gpu': {
        'available': True,
        'acceleration': 'cuda',
        'name': 'NVIDIA GeForce RTX 4090',
        'compute_capability': '8.9',
    }
}


class TestBlackwellGuards(unittest.TestCase):
    def test_is_blackwell_gpu_detection(self):
        with patch('sys.platform', 'win32'):
            self.assertTrue(paths.is_blackwell_gpu(BLACKWELL_HW))
            self.assertTrue(paths.is_blackwell_gpu({'gpu': {'acceleration': 'cuda', 'name': 'NVIDIA GeForce RTX 5080'}}))
            self.assertFalse(paths.is_blackwell_gpu(ADA_HW))
            self.assertFalse(paths.is_blackwell_gpu({'gpu': {'acceleration': 'metal', 'name': 'Apple M4 Max'}}))
        with patch('sys.platform', 'darwin'):
            self.assertFalse(paths.is_blackwell_gpu(BLACKWELL_HW))

    def test_build_binary_env_disables_cuda_graphs_only_on_blackwell(self):
        fake_bin = Path('D:/llmCode/src/llama.cpp/build-cuda/bin/llama-server.exe')
        with patch('sys.platform', 'win32'):
            env_bw = paths.build_binary_env(fake_bin, base_env={'PATH': ''}, hw=BLACKWELL_HW)
            self.assertEqual(env_bw.get('GGML_CUDA_DISABLE_GRAPHS'), '1')

            env_override = paths.build_binary_env(
                fake_bin,
                base_env={'PATH': '', 'GGML_CUDA_DISABLE_GRAPHS': '0'},
                hw=BLACKWELL_HW,
            )
            self.assertEqual(env_override.get('GGML_CUDA_DISABLE_GRAPHS'), '0')

            env_ada = paths.build_binary_env(fake_bin, base_env={'PATH': ''}, hw=ADA_HW)
            self.assertNotIn('GGML_CUDA_DISABLE_GRAPHS', env_ada)

    def test_apply_blackwell_long_context_guards(self):
        with patch('sys.platform', 'win32'):
            # Non-Blackwell untouched
            b, w = paths.apply_blackwell_long_context_guards(262144, 4096, hw=ADA_HW, tdr_delay=None, platform_name='windows')
            self.assertEqual((b, w), (4096, []))

            # Linux Blackwell untouched by Windows TDR clamp
            b, w = paths.apply_blackwell_long_context_guards(262144, 4096, hw=BLACKWELL_HW, tdr_delay=None, platform_name='linux')
            self.assertEqual((b, w), (4096, []))

            # Short context untouched
            b, w = paths.apply_blackwell_long_context_guards(32768, 4096, hw=BLACKWELL_HW, tdr_delay=None, platform_name='windows')
            self.assertEqual((b, w), (4096, []))

            # Windows Blackwell >=131072 with unset TdrDelay (2s default) -> clamp <=1024 + warning
            b, w = paths.apply_blackwell_long_context_guards(262144, 4096, hw=BLACKWELL_HW, tdr_delay=None, platform_name='windows')
            self.assertEqual(b, 1024)
            self.assertEqual(len(w), 1)
            self.assertIn('TdrDelay', w[0])

            # Windows Blackwell >=131072 with TdrDelay=30 -> clamp <=2048 + warning
            b, w = paths.apply_blackwell_long_context_guards(262144, 4096, hw=BLACKWELL_HW, tdr_delay=30, platform_name='windows')
            self.assertEqual(b, 2048)
            self.assertEqual(len(w), 1)

            # Already safe batch with TdrDelay=30 -> no warning
            b, w = paths.apply_blackwell_long_context_guards(262144, 1024, hw=BLACKWELL_HW, tdr_delay=30, platform_name='windows')
            self.assertEqual((b, w), (1024, []))

    def test_diagnose_engine_crash_log_and_single_emit(self):
        with tempfile.NamedTemporaryFile('w', delete=False, encoding='utf-8') as tf:
            tf.write(
                "155.16.108.736 I slot print_timing: id 0 | task 6128\n"
                "155.56.822.794 E CUDA error: unknown error\n"
                "155.56.822.806 E   current device: 0, in function ggml_backend_cuda_buffer_set_tensor at ggml-cuda.cu:1096\n"
            )
            log_path = Path(tf.name)
        try:
            hint = server_app.diagnose_engine_crash_log(log_path)
            self.assertIsNotNone(hint)
            self.assertIn('TdrDelay', hint)
            self.assertIn('GGML_CUDA_DISABLE_GRAPHS=1', hint)

            fake_proc = MagicMock()
            fake_proc.pid = 999999
            fake_proc.poll.return_value = 1
            with patch.object(server_app, 'proc', fake_proc), \
                 patch.object(server_app, 'LOG_FILE', log_path), \
                 patch.object(server_app, '_diagnosed_crashed_pid', None), \
                 patch.object(server_app, 'append_log') as mock_log:
                server_app._check_unexpected_engine_crash()
                server_app._check_unexpected_engine_crash()
                self.assertEqual(mock_log.call_count, 1)
                self.assertIn('[DIAG] Engine PID 999999 exited (code=1)', mock_log.call_args[0][0])
        finally:
            log_path.unlink(missing_ok=True)


if __name__ == '__main__':
    unittest.main()
