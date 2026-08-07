import argparse
import importlib
import os
import sys
import warnings
from pathlib import Path

import torch

import asr
import whisperx
from speaker_id import _load_audio
from device import (
    TORCH_DEVICE_CHOICES,
    empty_device_cache,
    resolve_asr_device,
    resolve_torch_device,
    with_mps_fallback,
)
from timings import DiarizationTimingCallback, TimingRecorder

def format_timestamp(seconds: float) -> str:
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    return f"{h:02d}:{m:02d}:{s:02d}"

def _synchronize_for_timing(
    enabled: bool,
    *,
    asr_backend: str | None = None,
    torch_device: str | None = None,
) -> None:
    if not enabled:
        return
    if asr_backend == "mlx":
        importlib.import_module("mlx.core").synchronize()
    if torch_device == "mps":
        torch.mps.synchronize()


def positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return parsed


def configure_diarization_embedding_batch_size(
    diarize_model, requested: int | None
) -> int | None:
    pipeline = getattr(diarize_model, "model", None)
    if pipeline is None or not hasattr(pipeline, "embedding_batch_size"):
        if requested is None:
            return None
        raise RuntimeError(
            "Diarization pipeline does not expose embedding_batch_size; "
            "cannot apply --diarization-embedding-batch-size."
        )
    if requested is not None:
        pipeline.embedding_batch_size = requested
    return pipeline.embedding_batch_size

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Transcribe a meeting with diarization.")
    parser.add_argument("input", help="Path to audio/video file (mkv, mp4, wav, etc.)")
    parser.add_argument("--model", default="large-v3", help="Whisper model size")
    parser.add_argument("--language", default="en", help="Language code, or 'auto'")
    parser.add_argument(
        "--asr-backend",
        choices=("ctranslate2", "mlx"),
        default="ctranslate2",
        help="ASR backend (default: ctranslate2)",
    )
    parser.add_argument("--min-speakers", type=int, default=None)
    parser.add_argument("--max-speakers", type=int, default=None)
    parser.add_argument("--output-dir", default=None, help="Defaults to input file's folder")
    parser.add_argument("--profiles", default=None,
                        help="Speaker profiles JSON for auto-identification (from speaker_id.py)")
    parser.add_argument(
        "--torch-device",
        choices=TORCH_DEVICE_CHOICES,
        default="auto",
        help="PyTorch device for alignment/diarization (default: auto)",
    )
    parser.add_argument("--id-threshold", type=float, default=0.65,
                        help="Cosine similarity threshold for speaker ID (default: 0.65)")
    parser.add_argument(
        "--diarization-embedding-batch-size",
        type=positive_int,
        default=None,
        help="Override pyannote speaker-embedding batch size",
    )
    parser.add_argument(
        "--timings",
        action="store_true",
        help="Write per-stage performance timings as JSON",
    )
    return parser

def main():
    warnings.filterwarnings("ignore", category=UserWarning, module="pyannote")
    args = build_parser().parse_args()
    timings = TimingRecorder(enabled=args.timings)
    timings.start("total")

    input_path = Path(args.input).resolve()
    if not input_path.exists():
        sys.exit(f"File not found: {input_path}")

    output_dir = Path(args.output_dir) if args.output_dir else input_path.parent
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = input_path.stem

    hf_token = (os.environ.get("HF_TOKEN") or "").strip()
    if not hf_token:
        sys.exit("HF_TOKEN environment variable not set.")

    asr_device = resolve_asr_device()
    try:
        torch_device = resolve_torch_device(args.torch_device)
    except ValueError as exc:
        sys.exit(str(exc))
    compute_type = "float16" if asr_device == "cuda" else "int8"
    if args.asr_backend == "mlx":
        print(
            f"[1/4] Loading Whisper {args.model} with MLX backend; "
            f"PyTorch stages on {torch_device}..."
        )
    else:
        print(
            f"[1/4] Loading Whisper {args.model} with CTranslate2 backend on "
            f"{asr_device} ({compute_type}); PyTorch stages on {torch_device}..."
        )

    print(f"[2/4] Transcribing {input_path.name}...")
    timings.start("audio_decode")
    audio = _load_audio(str(input_path))
    timings.stop("audio_decode")
    timings.start("asr")
    try:
        result = asr.transcribe_audio(
            backend=args.asr_backend,
            model_name=args.model,
            audio=audio,
            language=None if args.language == "auto" else args.language,
            asr_device=asr_device,
            compute_type=compute_type,
            batch_size=16,
        )
    except asr.ASRError as exc:
        sys.exit(str(exc))
    _synchronize_for_timing(args.timings, asr_backend=args.asr_backend)
    timings.stop("asr")
    detected_language = result["language"]
    print(f"      Detected language: {detected_language}")

    # Free VRAM before loading next model
    empty_device_cache(asr_device)

    print("[3/4] Aligning word-level timestamps...")
    timings.start("alignment")
    segments = result["segments"]

    def run_align(dev):
        # align_model is freed when this returns and the local goes out of scope.
        align_model, metadata = whisperx.load_align_model(
            language_code=detected_language, device=dev
        )
        return whisperx.align(
            segments, align_model, metadata, audio, dev,
            return_char_alignments=False,
        )

    result, align_device = with_mps_fallback(torch_device, "alignment", run_align)
    _synchronize_for_timing(args.timings, torch_device=align_device)
    timings.stop("alignment")
    empty_device_cache(align_device)

    print("[4/4] Running speaker diarization...")
    timings.start("diarization")
    return_emb = args.profiles is not None
    effective_diarization_embedding_batch_size = None

    def run_diarize(dev):
        nonlocal effective_diarization_embedding_batch_size
        timings.start("diarization_model_loading")
        try:
            diarize_model = whisperx.diarize.DiarizationPipeline(
                token=hf_token, device=dev
            )
            effective_diarization_embedding_batch_size = (
                configure_diarization_embedding_batch_size(
                    diarize_model, args.diarization_embedding_batch_size
                )
            )
        except RuntimeError as exc:
            raise ValueError(str(exc)) from exc
        finally:
            timings.stop("diarization_model_loading")

        diarization_callback = None
        if args.timings:
            diarization_callback = DiarizationTimingCallback(
                timings,
                synchronize=lambda: _synchronize_for_timing(
                    True, torch_device=dev
                ),
            )
        diarize_kwargs = {
            "min_speakers": args.min_speakers,
            "max_speakers": args.max_speakers,
            "return_embeddings": return_emb,
        }
        if diarization_callback is not None:
            diarize_kwargs["progress_callback"] = diarization_callback
            diarization_callback(0.0)
        try:
            return diarize_model(audio, **diarize_kwargs)
        finally:
            if diarization_callback is not None:
                diarization_callback.finish()

    try:
        diarize_output, diarize_device = with_mps_fallback(
            torch_device, "diarization", run_diarize
        )
    except ValueError as exc:
        sys.exit(str(exc))
    diarize_result = diarize_output
    _synchronize_for_timing(args.timings, torch_device=diarize_device)
    timings.stop("diarization")
    if return_emb:
        diarize_segments, speaker_embeddings = diarize_result
    else:
        diarize_segments = diarize_result
        speaker_embeddings = None

    result = whisperx.assign_word_speakers(diarize_segments, result)

    # Auto-identify speakers if profiles provided
    name_map = None
    if args.profiles and speaker_embeddings:
        timings.start("speaker_profile_matching")
        from speaker_id import load_profiles, identify_speakers
        profiles = load_profiles(args.profiles)
        if profiles.get("speakers"):
            matches = identify_speakers(speaker_embeddings, profiles, threshold=args.id_threshold)
            name_map = {}
            for label in speaker_embeddings:
                if label in matches:
                    name, score = matches[label]
                    name_map[label] = name
                    print(f"      {label} -> {name} ({score:.3f})")
                else:
                    name_map[label] = label
                    print(f"      {label} -> (unknown)")
            for seg in result["segments"]:
                old = seg.get("speaker", "")
                seg["speaker"] = name_map.get(old, old)
                for word in seg.get("words", []):
                    old_w = word.get("speaker", "")
                    word["speaker"] = name_map.get(old_w, old_w)
        timings.stop("speaker_profile_matching")

    # Write a readable transcript
    txt_path = output_dir / f"{stem}.transcript.txt"
    timings.start("output_writing")
    with txt_path.open("w", encoding="utf-8") as f:
        current_speaker = None
        current_start = None
        buffer = []

        def flush():
            if buffer and current_speaker is not None:
                f.write(f"[{format_timestamp(current_start)}] {current_speaker}: "
                        f"{' '.join(buffer).strip()}\n\n")

        for seg in result["segments"]:
            speaker = seg.get("speaker", "UNKNOWN")
            text = seg.get("text", "").strip()
            if not text:
                continue
            if speaker != current_speaker:
                flush()
                buffer = [text]
                current_speaker = speaker
                current_start = seg["start"]
            else:
                buffer.append(text)
        flush()

    # Also write raw segments as JSON for later processing
    import json
    json_path = output_dir / f"{stem}.segments.json"
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(result["segments"], f, indent=2, ensure_ascii=False)
    timings.stop("output_writing")
    timings.stop("total")

    if args.timings:
        timing_path = output_dir / f"{stem}.timings.json"
        timing_report = timings.build_report(
            input_name=input_path.name,
            model=args.model,
            asr_backend=args.asr_backend,
            asr_device=asr_device,
            torch_device=torch_device,
            alignment_device=align_device,
            diarization_device=diarize_device,
            audio_duration_seconds=len(audio) / 16000.0,
            diarization_embedding_batch_size=(
                effective_diarization_embedding_batch_size
            ),
        )
        timings.write(timing_path, timing_report)

    print(f"\nDone.\n  Transcript: {txt_path}\n  Segments:   {json_path}")
    if args.timings:
        print("\nTiming summary:")
        for stage, seconds in timing_report["stages"].items():
            print(f"  {stage.removesuffix('_seconds')}: {seconds:.3f}s")
        print(f"  Timings:    {timing_path}")

if __name__ == "__main__":
    main()
