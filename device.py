"""Device selection for the ASR and PyTorch stages.

faster-whisper/CTranslate2 has no MPS backend, so transcription is limited to
CUDA or CPU. The PyTorch stages (alignment, diarization, speaker embeddings)
can additionally use MPS on Apple Silicon, so the two are resolved separately.
"""

import torch

TORCH_DEVICE_CHOICES = ("auto", "cpu", "cuda", "mps")


def mps_available() -> bool:
    """Return True if this PyTorch build exposes a usable MPS backend."""
    backend = getattr(torch.backends, "mps", None)
    return backend is not None and backend.is_available()


def resolve_asr_device() -> str:
    """Return a device supported by faster-whisper/CTranslate2 (never MPS)."""
    return "cuda" if torch.cuda.is_available() else "cpu"


def resolve_torch_device(preference: str = "auto") -> str:
    """Return the PyTorch device for alignment and diarization.

    Raises ValueError if an explicitly requested device is unavailable.
    """
    if preference == "cpu":
        return "cpu"

    if preference == "cuda":
        if not torch.cuda.is_available():
            raise ValueError("CUDA was requested but is not available in this environment.")
        return "cuda"

    if preference == "mps":
        if not mps_available():
            raise ValueError("MPS was requested but is not available in this environment.")
        return "mps"

    if preference != "auto":
        raise ValueError(f"Unknown torch device preference: {preference!r}")

    if torch.cuda.is_available():
        return "cuda"
    if mps_available():
        return "mps"
    return "cpu"


def empty_device_cache(device: str) -> None:
    """Release cached allocations for a PyTorch device. No-op on CPU."""
    if device == "cuda":
        torch.cuda.empty_cache()
    elif device == "mps":
        torch.mps.empty_cache()


def with_mps_fallback(device: str, stage: str, run):
    """Run ``run(device)``, falling back to CPU once if MPS lacks a kernel.

    pyannote and wav2vec2 still hit ops with no MPS implementation depending on
    the torch build. Without this, a missing kernel aborts the run after
    transcription has already completed. Returns (result, device_used).
    """
    try:
        return run(device), device
    except (NotImplementedError, RuntimeError) as exc:
        if device != "mps":
            raise
        print(f"      MPS failed during {stage}: {exc}")
        print(f"      Retrying {stage} on CPU. Set PYTORCH_ENABLE_MPS_FALLBACK=1 to")
        print("      let unsupported ops fall back individually instead.")
        empty_device_cache("mps")
        return run("cpu"), "cpu"
