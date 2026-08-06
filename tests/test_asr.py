import unittest
from unittest.mock import Mock, patch

import numpy as np

import asr
import transcribe


class ASRAdapterTests(unittest.TestCase):
    def test_backend_default_is_ctranslate2(self):
        self.assertEqual(asr.resolve_backend("ctranslate2"), "ctranslate2")

    def test_mlx_model_mapping(self):
        self.assertEqual(
            asr.resolve_mlx_model("large-v3"),
            "mlx-community/whisper-large-v3-mlx",
        )
        self.assertEqual(
            asr.resolve_mlx_model("large-v3-turbo"),
            "mlx-community/whisper-large-v3-turbo",
        )

    def test_unsupported_mlx_model_fails_with_supported_models(self):
        with self.assertRaisesRegex(asr.ASRError, "large-v3-turbo"):
            asr.resolve_mlx_model("tiny")

    def test_normalize_result_keeps_language_and_required_segment_fields(self):
        result = asr.normalize_result({
            "language": "en",
            "segments": [{"start": "1.25", "end": 2, "text": " hello ", "tokens": [1]}],
        })

        self.assertEqual(result, {
            "language": "en",
            "segments": [{
                "id": 0,
                "start": 1.25,
                "end": 2.0,
                "text": " hello ",
            }],
        })

    def test_mlx_requires_apple_silicon(self):
        with patch.object(asr.sys, "platform", "linux"), \
             patch.object(asr.platform, "machine", return_value="x86_64"):
            with self.assertRaisesRegex(asr.ASRError, "Apple Silicon"):
                asr.transcribe_audio(
                    backend="mlx",
                    model_name="large-v3-turbo",
                    audio=np.zeros(16000, dtype=np.float32),
                    language="en",
                    asr_device="cpu",
                    compute_type="int8",
                )

    def test_mlx_missing_dependency_is_actionable(self):
        with patch.object(asr.sys, "platform", "darwin"), \
             patch.object(asr.platform, "machine", return_value="arm64"), \
             patch.object(asr.importlib, "import_module", side_effect=ImportError):
            with self.assertRaisesRegex(asr.ASRError, "mlx-whisper"):
                asr.transcribe_audio(
                    backend="mlx",
                    model_name="large-v3-turbo",
                    audio=np.zeros(16000, dtype=np.float32),
                    language="en",
                    asr_device="cpu",
                    compute_type="int8",
                )

    def test_mlx_normalizes_transcription_result(self):
        mlx_module = Mock()
        mlx_module.transcribe.return_value = {
            "language": "en",
            "segments": [{"start": 0, "end": 1.5, "text": "hello"}],
        }

        audio = np.zeros(16000, dtype=np.float32)
        with patch.object(asr.sys, "platform", "darwin"), \
             patch.object(asr.platform, "machine", return_value="arm64"), \
             patch.object(asr.importlib, "import_module", return_value=mlx_module):
            result = asr.transcribe_audio(
                backend="mlx",
                model_name="large-v3-turbo",
                audio=audio,
                language="en",
                asr_device="cpu",
                compute_type="int8",
            )

        self.assertEqual(result["language"], "en")
        self.assertEqual(result["segments"][0]["text"], "hello")
        call_args, call_kwargs = mlx_module.transcribe.call_args
        self.assertIs(call_args[0], audio)
        self.assertEqual(call_kwargs, {
            "path_or_hf_repo": "mlx-community/whisper-large-v3-turbo",
            "language": "en",
            "word_timestamps": False,
            "verbose": False,
        })

    def test_mlx_transcription_error_raises_asr_error_without_fallback(self):
        mlx_module = Mock()
        mlx_module.transcribe.side_effect = RuntimeError("MLX transcription failed")

        audio = np.zeros(16000, dtype=np.float32)
        with patch.object(asr.sys, "platform", "darwin"), \
             patch.object(asr.platform, "machine", return_value="arm64"), \
             patch.object(asr.importlib, "import_module", return_value=mlx_module):
            with self.assertRaisesRegex(asr.ASRError, "MLX transcription failed"):
                asr.transcribe_audio(
                    backend="mlx",
                    model_name="large-v3-turbo",
                    audio=audio,
                    language="en",
                    asr_device="cpu",
                    compute_type="int8",
                )


class TranscribeParserContractTests(unittest.TestCase):
    def test_asr_backend_defaults_to_ctranslate2(self):
        args = transcribe.build_parser().parse_args(["meeting.wav"])

        self.assertEqual(args.asr_backend, "ctranslate2")

    def test_asr_backend_accepts_mlx(self):
        args = transcribe.build_parser().parse_args([
            "meeting.wav",
            "--asr-backend",
            "mlx",
        ])

        self.assertEqual(args.asr_backend, "mlx")


if __name__ == "__main__":
    unittest.main()
