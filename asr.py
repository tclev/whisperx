import importlib
import platform
import sys

import numpy as np
import whisperx


MLX_MODEL_REPOS = {
    "large-v3": "mlx-community/whisper-large-v3-mlx",
    "large-v3-turbo": "mlx-community/whisper-large-v3-turbo",
}


class ASRError(RuntimeError):
    pass


def resolve_backend(name: str) -> str:
    if name not in ("ctranslate2", "mlx"):
        raise ASRError("Unsupported ASR backend: " + name)
    return name


def resolve_mlx_model(model_name: str) -> str:
    try:
        return MLX_MODEL_REPOS[model_name]
    except KeyError as exc:
        supported = ", ".join(sorted(MLX_MODEL_REPOS))
        raise ASRError(
            f"Model '{model_name}' is not supported by the MLX backend. "
            f"Supported MLX models: {supported}."
        ) from exc


def normalize_result(result: dict) -> dict:
    segments = []
    for index, segment in enumerate(result.get("segments", [])):
        segments.append({
            "id": int(segment.get("id", index)),
            "start": float(segment["start"]),
            "end": float(segment["end"]),
            "text": segment.get("text", ""),
        })
    return {
        "language": result.get("language"),
        "segments": segments,
    }


def _transcribe_mlx(
    *, model_name: str, audio: np.ndarray, language: str | None
) -> dict:
    if sys.platform != "darwin" or platform.machine() != "arm64":
        raise ASRError("The MLX backend requires Apple Silicon (darwin arm64).")

    try:
        mlx_whisper = importlib.import_module("mlx_whisper")
    except ImportError as exc:
        raise ASRError(
            "MLX backend requires mlx-whisper; install mlx-whisper on Apple Silicon."
        ) from exc

    try:
        result = mlx_whisper.transcribe(
            audio,
            path_or_hf_repo=resolve_mlx_model(model_name),
            language=language,
            word_timestamps=False,
            verbose=False,
        )
    except Exception as exc:
        raise ASRError(str(exc)) from exc
    return normalize_result(result)


def transcribe_audio(
    *,
    backend: str,
    model_name: str,
    audio: np.ndarray,
    language: str | None,
    asr_device: str,
    compute_type: str,
    batch_size: int = 16,
) -> dict:
    selected_backend = resolve_backend(backend)
    if selected_backend == "mlx":
        return _transcribe_mlx(
            model_name=model_name,
            audio=audio,
            language=language,
        )

    model = whisperx.load_model(
        model_name,
        device=asr_device,
        compute_type=compute_type,
        language=language,
    )
    result = model.transcribe(audio, batch_size=batch_size)
    del model
    return normalize_result(result)
