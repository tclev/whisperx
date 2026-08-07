import contextlib
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import transcribe
from timings import DiarizationTimingCallback, TimingRecorder


class FakeClock:
    def __init__(self):
        self.value = 10.0

    def __call__(self):
        return self.value

    def advance(self, seconds):
        self.value += seconds


class TranscribeTimingParserTests(unittest.TestCase):
    def test_timings_is_disabled_by_default(self):
        args = transcribe.build_parser().parse_args(["meeting.opus"])

        self.assertFalse(args.timings)

    def test_timings_flag_enables_timing_output(self):
        args = transcribe.build_parser().parse_args(["meeting.opus", "--timings"])

        self.assertTrue(args.timings)

    def test_diarization_embedding_batch_size_defaults_to_none(self):
        args = transcribe.build_parser().parse_args(["meeting.opus"])

        self.assertIsNone(args.diarization_embedding_batch_size)

    def test_diarization_embedding_batch_size_accepts_positive_integer(self):
        args = transcribe.build_parser().parse_args([
            "meeting.opus", "--diarization-embedding-batch-size", "48"
        ])

        self.assertEqual(args.diarization_embedding_batch_size, 48)

    def test_diarization_embedding_batch_size_rejects_non_positive_integer(self):
        for value in ("0", "-1"):
            with self.subTest(value=value):
                with self.assertRaises(SystemExit):
                    transcribe.build_parser().parse_args([
                        "meeting.opus",
                        "--diarization-embedding-batch-size",
                        value,
                    ])


class TranscribeTimingPipelineTests(unittest.TestCase):
    def test_batch_size_override_updates_underlying_pipeline(self):
        diarize_model = Mock()
        diarize_model.model.embedding_batch_size = 32

        effective = transcribe.configure_diarization_embedding_batch_size(
            diarize_model, 64
        )

        self.assertEqual(effective, 64)
        self.assertEqual(diarize_model.model.embedding_batch_size, 64)

    def test_batch_size_none_preserves_underlying_pipeline(self):
        diarize_model = Mock()
        diarize_model.model.embedding_batch_size = 32

        effective = transcribe.configure_diarization_embedding_batch_size(
            diarize_model, None
        )

        self.assertEqual(effective, 32)
        self.assertEqual(diarize_model.model.embedding_batch_size, 32)

    def test_batch_size_override_fails_when_pipeline_attribute_is_missing(self):
        diarize_model = Mock(spec=[])

        with self.assertRaisesRegex(RuntimeError, "embedding_batch_size"):
            transcribe.configure_diarization_embedding_batch_size(
                diarize_model, 64
            )

    def _run_successful_main(
        self,
        directory: Path,
        *,
        asr_backend: str = "ctranslate2",
        torch_device: str = "cpu",
        timings: bool = True,
        diarize_progress=None,
        diarization_embedding_batch_size=None,
    ) -> tuple[Path, str, Mock]:
        input_path = directory / "meeting.opus"
        input_path.touch()
        audio = [0.0] * 32000
        result = {
            "language": "en",
            "segments": [{
                "start": 0.0,
                "end": 1.0,
                "text": " hello ",
                "speaker": "SPEAKER_00",
            }],
        }
        def diarize(*args, **kwargs):
            callback = kwargs.get("progress_callback")
            if callback is not None:
                if diarize_progress is None:
                    callback(25.0)
                    callback(50.5)
                    callback(100.0)
                else:
                    diarize_progress(callback)
            return Mock()

        diarize_model = Mock(side_effect=diarize)
        diarize_model.model.embedding_batch_size = 32
        output = io.StringIO()

        command = [
            "transcribe.py",
            str(input_path),
            "--output-dir",
            str(directory),
            "--asr-backend",
            asr_backend,
            "--torch-device",
            torch_device,
        ]
        if timings:
            command.append("--timings")
        if diarization_embedding_batch_size is not None:
            command.extend([
                "--diarization-embedding-batch-size",
                str(diarization_embedding_batch_size),
            ])

        with patch.dict(os.environ, {"HF_TOKEN": "test-token"}), \
             patch.object(sys, "argv", command), \
             patch.object(transcribe, "resolve_asr_device", return_value="cpu"), \
             patch.object(transcribe, "resolve_torch_device", return_value=torch_device), \
             patch.object(transcribe, "_load_audio", return_value=audio), \
             patch.object(transcribe.asr, "transcribe_audio", return_value=result), \
             patch.object(transcribe.whisperx, "load_align_model", return_value=(Mock(), Mock())), \
             patch.object(transcribe.whisperx, "align", return_value=result), \
             patch.object(transcribe.whisperx.diarize, "DiarizationPipeline", return_value=diarize_model), \
             patch.object(transcribe.whisperx, "assign_word_speakers", return_value=result), \
             patch.object(transcribe, "empty_device_cache"), \
             contextlib.redirect_stdout(output):
            transcribe.main()

        return input_path, output.getvalue(), diarize_model

    def test_default_run_preserves_diarization_embedding_batch_size(self):
        with tempfile.TemporaryDirectory() as directory:
            _, _, diarize_model = self._run_successful_main(Path(directory))

        self.assertEqual(diarize_model.model.embedding_batch_size, 32)

    def test_run_applies_diarization_embedding_batch_size_override(self):
        with tempfile.TemporaryDirectory() as directory:
            _, _, diarize_model = self._run_successful_main(
                Path(directory), diarization_embedding_batch_size=64
            )

        self.assertEqual(diarize_model.model.embedding_batch_size, 64)

    def test_timing_run_with_batch_size_override_writes_effective_batch_size(self):
        with tempfile.TemporaryDirectory() as directory:
            timing_path = Path(directory) / "meeting.timings.json"
            self._run_successful_main(
                Path(directory), diarization_embedding_batch_size=64
            )

            timing_report = json.loads(timing_path.read_text(encoding="utf-8"))

        self.assertEqual(timing_report["diarization_embedding_batch_size"], 64)

    def test_main_exits_with_actionable_error_when_batch_size_is_unsupported(self):
        error = RuntimeError(
            "Diarization pipeline does not expose embedding_batch_size; "
            "cannot apply --diarization-embedding-batch-size."
        )

        with tempfile.TemporaryDirectory() as directory:
            with patch.object(
                transcribe,
                "configure_diarization_embedding_batch_size",
                side_effect=error,
            ):
                with self.assertRaisesRegex(SystemExit, "embedding_batch_size"):
                    self._run_successful_main(
                        Path(directory), diarization_embedding_batch_size=64
                    )

    def test_timing_run_writes_report_and_synchronizes_mps_without_importing_mlx(self):
        with tempfile.TemporaryDirectory() as directory:
            timing_path = Path(directory) / "meeting.timings.json"
            with patch.object(transcribe.torch.mps, "synchronize") as synchronize, \
                 patch.object(transcribe.importlib, "import_module") as import_module:
                input_path, output, diarize_model = self._run_successful_main(
                    Path(directory), torch_device="mps"
                )

            timing_report = json.loads(timing_path.read_text(encoding="utf-8"))
            self.assertEqual(timing_report, {
                "schema_version": 1,
                "input": input_path.name,
                "model": "large-v3",
                "asr_backend": "ctranslate2",
                "asr_device": "cpu",
                "torch_device": "mps",
                "alignment_device": "mps",
                "diarization_device": "mps",
                "audio_duration_seconds": 2.0,
                "diarization_embedding_batch_size": 32,
                "stages": {
                    "audio_decode_seconds": unittest.mock.ANY,
                    "asr_seconds": unittest.mock.ANY,
                    "alignment_seconds": unittest.mock.ANY,
                    "diarization_model_loading_seconds": unittest.mock.ANY,
                    "diarization_segmentation_seconds": unittest.mock.ANY,
                    "diarization_embedding_seconds": unittest.mock.ANY,
                    "diarization_postprocessing_seconds": unittest.mock.ANY,
                    "diarization_seconds": unittest.mock.ANY,
                    "speaker_profile_matching_seconds": 0.0,
                    "output_writing_seconds": unittest.mock.ANY,
                    "total_seconds": unittest.mock.ANY,
                },
                "real_time_factor": unittest.mock.ANY,
            })
            diarize_model.assert_called_once()
            progress_callback = diarize_model.call_args.kwargs["progress_callback"]
            self.assertIsNotNone(progress_callback)
            self.assertGreaterEqual(synchronize.call_count, 2)
            import_module.assert_not_called()
            self.assertIn("Timing summary:", output)
            self.assertIn(f"Timings:    {timing_path}", output)
            self.assertTrue((Path(directory) / "meeting.transcript.txt").exists())
            self.assertTrue((Path(directory) / "meeting.segments.json").exists())

    def test_timing_report_records_effective_devices_after_mps_fallback(self):
        def run_after_fallback(requested_device, stage, run):
            self.assertEqual(requested_device, "mps")
            self.assertIn(stage, ("alignment", "diarization"))
            return run("cpu"), "cpu"

        with tempfile.TemporaryDirectory() as directory:
            timing_path = Path(directory) / "meeting.timings.json"
            with patch.object(
                transcribe, "with_mps_fallback", side_effect=run_after_fallback
            ):
                self._run_successful_main(Path(directory), torch_device="mps")

            timing_report = json.loads(timing_path.read_text(encoding="utf-8"))

        self.assertEqual(timing_report["torch_device"], "mps")
        self.assertEqual(timing_report["alignment_device"], "cpu")
        self.assertEqual(timing_report["diarization_device"], "cpu")

    def test_mlx_timing_run_synchronizes_mlx_after_transcription(self):
        mlx_core = Mock()

        with tempfile.TemporaryDirectory() as directory:
            with patch.object(transcribe.importlib, "import_module", return_value=mlx_core) as import_module:
                self._run_successful_main(Path(directory), asr_backend="mlx")

        import_module.assert_called_once_with("mlx.core")
        mlx_core.synchronize.assert_called_once_with()

    def test_non_timing_run_omits_diarization_progress_callback(self):
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(transcribe.torch.mps, "synchronize") as synchronize:
                _, _, diarize_model = self._run_successful_main(
                    Path(directory), torch_device="mps", timings=False
                )

        diarize_model.assert_called_once()
        self.assertNotIn("progress_callback", diarize_model.call_args.kwargs)
        self.assertEqual(synchronize.call_count, 0)

    def test_timing_run_primes_segmentation_before_first_fifty_percent_progress(self):
        clock = FakeClock()
        recorder = TimingRecorder(enabled=True, clock=clock)

        def emit_progress(callback):
            clock.advance(2.0)
            callback(50.0)
            clock.advance(3.0)
            callback(100.0)

        with tempfile.TemporaryDirectory() as directory:
            with patch.object(transcribe, "TimingRecorder", return_value=recorder):
                self._run_successful_main(
                    Path(directory), diarize_progress=emit_progress
                )

        report = recorder.build_report(
            input_name="meeting.opus",
            model="large-v3",
            asr_backend="ctranslate2",
            asr_device="cpu",
            torch_device="cpu",
            audio_duration_seconds=2.0,
        )
        self.assertEqual(report["stages"]["diarization_segmentation_seconds"], 2.0)
        self.assertEqual(report["stages"]["diarization_embedding_seconds"], 3.0)

    def test_asr_error_does_not_write_a_partial_timing_report(self):
        with tempfile.TemporaryDirectory() as directory:
            input_path = Path(directory) / "meeting.opus"
            input_path.touch()
            timing_path = Path(directory) / "meeting.timings.json"

            with patch.dict(os.environ, {"HF_TOKEN": "test-token"}), \
                 patch.object(sys, "argv", [
                     "transcribe.py",
                     str(input_path),
                     "--output-dir",
                     str(directory),
                     "--timings",
                 ]), \
                 patch.object(transcribe, "resolve_asr_device", return_value="cpu"), \
                 patch.object(transcribe, "resolve_torch_device", return_value="cpu"), \
                 patch.object(transcribe, "_load_audio", return_value=[0.0]), \
                 patch.object(
                     transcribe.asr,
                     "transcribe_audio",
                     side_effect=transcribe.asr.ASRError("ASR failed"),
                 ):
                with self.assertRaisesRegex(SystemExit, "ASR failed"):
                    transcribe.main()

            self.assertFalse(timing_path.exists())


class TimingRecorderTests(unittest.TestCase):
    def test_elapsed_stage_is_recorded(self):
        clock = FakeClock()
        recorder = TimingRecorder(enabled=True, clock=clock)
        recorder.start("audio_decode")
        clock.advance(1.5)
        recorder.stop("audio_decode")

        report = recorder.build_report(
            input_name="/tmp/meeting.opus",
            model="large-v3-turbo",
            asr_backend="mlx",
            asr_device="cpu",
            torch_device="mps",
            audio_duration_seconds=300.0,
        )

        self.assertEqual(report["stages"]["audio_decode_seconds"], 1.5)
        self.assertEqual(report["input"], "meeting.opus")

    def test_build_report_contains_stage_seconds_and_real_time_factor(self):
        clock = FakeClock()
        recorder = TimingRecorder(enabled=True, clock=clock)
        recorder.start("audio_decode")
        clock.advance(1.5)
        recorder.stop("audio_decode")
        recorder.start("total")
        clock.advance(6.0)
        recorder.stop("total")

        report = recorder.build_report(
            input_name="meeting.opus",
            model="large-v3-turbo",
            asr_backend="mlx",
            asr_device="cpu",
            torch_device="mps",
            audio_duration_seconds=300.0,
            diarization_embedding_batch_size=32,
        )

        self.assertEqual(report["schema_version"], 1)
        self.assertEqual(report["input"], "meeting.opus")
        self.assertEqual(report["model"], "large-v3-turbo")
        self.assertEqual(report["asr_backend"], "mlx")
        self.assertEqual(report["asr_device"], "cpu")
        self.assertEqual(report["torch_device"], "mps")
        self.assertEqual(report["alignment_device"], "mps")
        self.assertEqual(report["diarization_device"], "mps")
        self.assertEqual(report["audio_duration_seconds"], 300.0)
        self.assertEqual(report["diarization_embedding_batch_size"], 32)
        self.assertEqual(report["stages"]["audio_decode_seconds"], 1.5)
        self.assertEqual(report["stages"]["total_seconds"], 6.0)
        self.assertEqual(report["real_time_factor"], 0.02)

    def test_build_report_serializes_none_diarization_embedding_batch_size(self):
        recorder = TimingRecorder(enabled=True, clock=FakeClock())

        report = recorder.build_report(
            input_name="meeting.opus",
            model="large-v3-turbo",
            asr_backend="mlx",
            asr_device="cpu",
            torch_device="mps",
            audio_duration_seconds=300.0,
            diarization_embedding_batch_size=None,
        )

        self.assertIsNone(report["diarization_embedding_batch_size"])

    def test_build_report_contains_diarization_breakdown_stage_keys(self):
        recorder = TimingRecorder(enabled=True, clock=FakeClock())
        report = recorder.build_report(
            input_name="meeting.opus",
            model="large-v3-turbo",
            asr_backend="mlx",
            asr_device="cpu",
            torch_device="mps",
            audio_duration_seconds=300.0,
        )

        self.assertEqual(report["schema_version"], 1)
        self.assertEqual(report["stages"]["diarization_model_loading_seconds"], 0.0)
        self.assertEqual(report["stages"]["diarization_segmentation_seconds"], 0.0)
        self.assertEqual(report["stages"]["diarization_embedding_seconds"], 0.0)
        self.assertEqual(report["stages"]["diarization_postprocessing_seconds"], 0.0)
        self.assertEqual(report["stages"]["diarization_seconds"], 0.0)

    def test_diarization_breakdown_elapsed_values_are_serialized(self):
        clock = FakeClock()
        recorder = TimingRecorder(enabled=True, clock=clock)
        for stage, seconds in (
            ("diarization_model_loading", 1.0),
            ("diarization_segmentation", 2.0),
            ("diarization_embedding", 3.0),
            ("diarization_postprocessing", 4.0),
        ):
            recorder.start(stage)
            clock.advance(seconds)
            recorder.stop(stage)

        report = recorder.build_report(
            input_name="meeting.opus",
            model="large-v3-turbo",
            asr_backend="mlx",
            asr_device="cpu",
            torch_device="mps",
            audio_duration_seconds=300.0,
        )

        self.assertEqual(report["stages"]["diarization_model_loading_seconds"], 1.0)
        self.assertEqual(report["stages"]["diarization_segmentation_seconds"], 2.0)
        self.assertEqual(report["stages"]["diarization_embedding_seconds"], 3.0)
        self.assertEqual(report["stages"]["diarization_postprocessing_seconds"], 4.0)

    def test_repeated_stage_elapsed_values_are_accumulated(self):
        clock = FakeClock()
        recorder = TimingRecorder(enabled=True, clock=clock)

        recorder.start("diarization_embedding")
        clock.advance(2.0)
        recorder.stop("diarization_embedding")
        recorder.start("diarization_embedding")
        clock.advance(3.0)
        recorder.stop("diarization_embedding")

        report = recorder.build_report(
            input_name="meeting.opus",
            model="large-v3-turbo",
            asr_backend="mlx",
            asr_device="cpu",
            torch_device="mps",
            audio_duration_seconds=300.0,
        )

        self.assertEqual(report["stages"]["diarization_embedding_seconds"], 5.0)

    def test_build_report_uses_none_for_real_time_factor_with_zero_audio_duration(self):
        recorder = TimingRecorder(enabled=True, clock=FakeClock())

        report = recorder.build_report(
            input_name="meeting.opus",
            model="large-v3-turbo",
            asr_backend="mlx",
            asr_device="cpu",
            torch_device="mps",
            audio_duration_seconds=0.0,
        )

        self.assertIsNone(report["real_time_factor"])

    def test_build_report_contains_all_stage_keys(self):
        recorder = TimingRecorder(enabled=True, clock=FakeClock())

        report = recorder.build_report(
            input_name="meeting.opus",
            model="large-v3-turbo",
            asr_backend="mlx",
            asr_device="cpu",
            torch_device="mps",
            audio_duration_seconds=300.0,
        )

        self.assertEqual(report["stages"], {
            "audio_decode_seconds": 0.0,
            "asr_seconds": 0.0,
            "alignment_seconds": 0.0,
            "diarization_model_loading_seconds": 0.0,
            "diarization_segmentation_seconds": 0.0,
            "diarization_embedding_seconds": 0.0,
            "diarization_postprocessing_seconds": 0.0,
            "diarization_seconds": 0.0,
            "speaker_profile_matching_seconds": 0.0,
            "output_writing_seconds": 0.0,
            "total_seconds": 0.0,
        })

    def test_write_creates_indented_utf8_json(self):
        recorder = TimingRecorder(enabled=True, clock=FakeClock())
        report = recorder.build_report(
            input_name="réunion.opus",
            model="large-v3-turbo",
            asr_backend="mlx",
            asr_device="cpu",
            torch_device="mps",
            audio_duration_seconds=300.0,
        )

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "meeting.timings.json"
            recorder.write(path, report)

            raw = path.read_bytes()
            text = raw.decode("utf-8")
            self.assertIn('  "schema_version": 1,', text)
            self.assertIn('  "input": "réunion.opus",', text)
            self.assertTrue(text.endswith("\n"))
            self.assertEqual(json.loads(text), report)


class DiarizationTimingCallbackTests(unittest.TestCase):
    def test_progress_callback_times_segmentation_embedding_and_postprocessing(self):
        clock = FakeClock()
        recorder = TimingRecorder(enabled=True, clock=clock)
        synchronize = Mock()
        callback = DiarizationTimingCallback(recorder, synchronize=synchronize)

        callback(25.0)
        clock.advance(2.0)
        callback(50.5)
        clock.advance(3.0)
        callback(100.0)
        clock.advance(1.0)
        callback.finish()

        report = recorder.build_report(
            input_name="meeting.opus",
            model="large-v3-turbo",
            asr_backend="mlx",
            asr_device="cpu",
            torch_device="mps",
            audio_duration_seconds=10.0,
        )
        self.assertEqual(report["stages"]["diarization_segmentation_seconds"], 2.0)
        self.assertEqual(report["stages"]["diarization_embedding_seconds"], 3.0)
        self.assertEqual(report["stages"]["diarization_postprocessing_seconds"], 1.0)
        self.assertGreaterEqual(synchronize.call_count, 2)

    def test_repeated_progress_in_same_phase_does_not_restart_timer(self):
        clock = FakeClock()
        recorder = TimingRecorder(enabled=True, clock=clock)
        callback = DiarizationTimingCallback(recorder)

        callback(25.0)
        clock.advance(2.0)
        callback(40.0)
        clock.advance(3.0)
        callback.finish()

        report = recorder.build_report(
            input_name="meeting.opus",
            model="large-v3-turbo",
            asr_backend="mlx",
            asr_device="cpu",
            torch_device="mps",
            audio_duration_seconds=10.0,
        )
        self.assertEqual(report["stages"]["diarization_segmentation_seconds"], 5.0)

    def test_disabled_recorder_makes_callback_and_finish_no_ops(self):
        recorder = TimingRecorder(enabled=False, clock=FakeClock())
        synchronize = Mock()
        callback = DiarizationTimingCallback(recorder, synchronize=synchronize)

        callback(25.0)
        callback(50.0)
        callback(100.0)
        callback.finish()

        self.assertEqual(synchronize.call_count, 0)


if __name__ == "__main__":
    unittest.main()
