import unittest
from unittest.mock import patch

import speaker_id


class DeviceSelectionTests(unittest.TestCase):
    def test_resolve_asr_device_uses_cpu_without_cuda(self):
        with patch.object(speaker_id.torch.cuda, "is_available", return_value=False):
            self.assertEqual(speaker_id.resolve_asr_device(), "cpu")

    def test_resolve_torch_device_auto_prefers_mps_without_cuda(self):
        with patch.object(speaker_id.torch.cuda, "is_available", return_value=False), \
             patch.object(speaker_id.torch.backends.mps, "is_available", return_value=True):
            self.assertEqual(speaker_id.resolve_torch_device("auto"), "mps")

    def test_resolve_torch_device_cpu_override_ignores_mps(self):
        with patch.object(speaker_id.torch.backends.mps, "is_available", return_value=True):
            self.assertEqual(speaker_id.resolve_torch_device("cpu"), "cpu")

    def test_resolve_torch_device_rejects_unavailable_mps(self):
        with patch.object(speaker_id.torch.backends.mps, "is_available", return_value=False):
            with self.assertRaisesRegex(SystemExit, "MPS was requested"):
                speaker_id.resolve_torch_device("mps")

    def test_empty_device_cache_releases_mps_cache(self):
        with patch.object(speaker_id.torch.mps, "empty_cache") as empty_cache:
            speaker_id.empty_device_cache("mps")

        empty_cache.assert_called_once_with()


if __name__ == "__main__":
    unittest.main()
