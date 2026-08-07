"""Standalone performance timing recording and report serialization."""

import json
import time
from pathlib import Path
from typing import Callable


_STAGE_NAMES = (
    "audio_decode_seconds",
    "asr_seconds",
    "alignment_seconds",
    "diarization_model_loading_seconds",
    "diarization_segmentation_seconds",
    "diarization_embedding_seconds",
    "diarization_postprocessing_seconds",
    "diarization_seconds",
    "speaker_profile_matching_seconds",
    "output_writing_seconds",
    "total_seconds",
)


class TimingRecorder:
    def __init__(
        self,
        enabled: bool,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        self.enabled = enabled
        self._clock = clock
        self._starts: dict[str, float] = {}
        self._elapsed: dict[str, float] = {}

    def start(self, name: str) -> None:
        if self.enabled:
            self._starts[name] = self._clock()

    def stop(self, name: str) -> None:
        if self.enabled and name in self._starts:
            elapsed = self._clock() - self._starts.pop(name)
            self._elapsed[name] = self._elapsed.get(name, 0.0) + elapsed

    def build_report(
        self,
        *,
        input_name,
        model,
        asr_backend,
        asr_device,
        torch_device,
        audio_duration_seconds,
        diarization_embedding_batch_size: int | None = None,
        alignment_device: str | None = None,
        diarization_device: str | None = None,
    ) -> dict:
        stages = {
            stage_name: self._elapsed.get(stage_name.removesuffix("_seconds"), 0.0)
            for stage_name in _STAGE_NAMES
        }
        total_seconds = stages["total_seconds"]
        real_time_factor = (
            None
            if audio_duration_seconds == 0
            else total_seconds / audio_duration_seconds
        )
        return {
            "schema_version": 1,
            "input": Path(input_name).name,
            "model": model,
            "asr_backend": asr_backend,
            "asr_device": asr_device,
            "torch_device": torch_device,
            "alignment_device": alignment_device or torch_device,
            "diarization_device": diarization_device or torch_device,
            "audio_duration_seconds": audio_duration_seconds,
            "diarization_embedding_batch_size": diarization_embedding_batch_size,
            "stages": stages,
            "real_time_factor": real_time_factor,
        }

    def write(self, path: Path, report: dict) -> None:
        path.write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )


class DiarizationTimingCallback:
    def __init__(self, recorder, synchronize=None):
        self._recorder = recorder
        self._synchronize = synchronize or (lambda: None)
        self._current = None

    def __call__(self, progress):
        if not self._recorder.enabled:
            return
        if progress >= 100.0:
            next_stage = "diarization_postprocessing"
        elif progress < 50.0:
            next_stage = "diarization_segmentation"
        else:
            next_stage = "diarization_embedding"
        self._switch_to(next_stage)

    def finish(self):
        if self._recorder.enabled and self._current is not None:
            self._synchronize()
            self._recorder.stop(self._current)
            self._current = None

    def _switch_to(self, next_stage):
        if next_stage == self._current:
            return
        if self._current is not None:
            self._synchronize()
            self._recorder.stop(self._current)
        self._recorder.start(next_stage)
        self._current = next_stage
