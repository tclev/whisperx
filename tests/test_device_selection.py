import unittest
from unittest.mock import patch

import device


class ResolveAsrDeviceTests(unittest.TestCase):
    def test_uses_cuda_when_available(self):
        with patch.object(device.torch.cuda, "is_available", return_value=True):
            self.assertEqual(device.resolve_asr_device(), "cuda")

    def test_uses_cpu_without_cuda(self):
        with patch.object(device.torch.cuda, "is_available", return_value=False):
            self.assertEqual(device.resolve_asr_device(), "cpu")

    def test_never_returns_mps(self):
        """CTranslate2 has no MPS backend — ASR must never be routed there."""
        with patch.object(device.torch.cuda, "is_available", return_value=False), \
             patch.object(device, "mps_available", return_value=True):
            self.assertEqual(device.resolve_asr_device(), "cpu")


class ResolveTorchDeviceTests(unittest.TestCase):
    def test_auto_prefers_cuda_over_mps(self):
        with patch.object(device.torch.cuda, "is_available", return_value=True), \
             patch.object(device, "mps_available", return_value=True):
            self.assertEqual(device.resolve_torch_device("auto"), "cuda")

    def test_auto_prefers_mps_without_cuda(self):
        with patch.object(device.torch.cuda, "is_available", return_value=False), \
             patch.object(device, "mps_available", return_value=True):
            self.assertEqual(device.resolve_torch_device("auto"), "mps")

    def test_auto_falls_back_to_cpu(self):
        with patch.object(device.torch.cuda, "is_available", return_value=False), \
             patch.object(device, "mps_available", return_value=False):
            self.assertEqual(device.resolve_torch_device("auto"), "cpu")

    def test_cpu_override_ignores_available_accelerators(self):
        with patch.object(device.torch.cuda, "is_available", return_value=True), \
             patch.object(device, "mps_available", return_value=True):
            self.assertEqual(device.resolve_torch_device("cpu"), "cpu")

    def test_rejects_unavailable_mps(self):
        with patch.object(device, "mps_available", return_value=False):
            with self.assertRaisesRegex(ValueError, "MPS was requested"):
                device.resolve_torch_device("mps")

    def test_rejects_unavailable_cuda(self):
        with patch.object(device.torch.cuda, "is_available", return_value=False):
            with self.assertRaisesRegex(ValueError, "CUDA was requested"):
                device.resolve_torch_device("cuda")

    def test_rejects_unknown_preference(self):
        with self.assertRaisesRegex(ValueError, "Unknown torch device preference"):
            device.resolve_torch_device("rocm")


class MpsAvailableTests(unittest.TestCase):
    def test_false_when_backend_missing(self):
        """Older/stripped torch builds may not expose torch.backends.mps at all."""
        with patch.object(device.torch, "backends", object()):
            self.assertFalse(device.mps_available())


class EmptyDeviceCacheTests(unittest.TestCase):
    def test_releases_mps_cache(self):
        with patch.object(device.torch.mps, "empty_cache") as empty_cache:
            device.empty_device_cache("mps")
        empty_cache.assert_called_once_with()

    def test_releases_cuda_cache(self):
        with patch.object(device.torch.cuda, "empty_cache") as empty_cache:
            device.empty_device_cache("cuda")
        empty_cache.assert_called_once_with()

    def test_cpu_is_a_noop(self):
        with patch.object(device.torch.cuda, "empty_cache") as cuda_cache, \
             patch.object(device.torch.mps, "empty_cache") as mps_cache:
            device.empty_device_cache("cpu")
        cuda_cache.assert_not_called()
        mps_cache.assert_not_called()


class MpsFallbackTests(unittest.TestCase):
    def test_returns_result_without_error(self):
        result, used = device.with_mps_fallback("mps", "alignment", lambda d: f"ran-on-{d}")
        self.assertEqual((result, used), ("ran-on-mps", "mps"))

    def test_retries_on_cpu_when_mps_kernel_missing(self):
        calls = []

        def run(dev):
            calls.append(dev)
            if dev == "mps":
                raise NotImplementedError("aten::_fft_r2c not implemented for MPS")
            return "ok"

        with patch.object(device.torch.mps, "empty_cache"):
            result, used = device.with_mps_fallback("mps", "diarization", run)

        self.assertEqual((result, used), ("ok", "cpu"))
        self.assertEqual(calls, ["mps", "cpu"])

    def test_does_not_retry_on_cpu_device(self):
        def run(dev):
            raise RuntimeError("unrelated failure")

        with self.assertRaisesRegex(RuntimeError, "unrelated failure"):
            device.with_mps_fallback("cpu", "alignment", run)

    def test_propagates_when_cpu_retry_also_fails(self):
        def run(dev):
            raise RuntimeError(f"failed on {dev}")

        with patch.object(device.torch.mps, "empty_cache"):
            with self.assertRaisesRegex(RuntimeError, "failed on cpu"):
                device.with_mps_fallback("mps", "alignment", run)


if __name__ == "__main__":
    unittest.main()
