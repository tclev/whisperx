import argparse
import os
import sys
import warnings
from pathlib import Path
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

def format_timestamp(seconds: float) -> str:
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    return f"{h:02d}:{m:02d}:{s:02d}"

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
    return parser

def main():
    warnings.filterwarnings("ignore", category=UserWarning, module="pyannote")
    args = build_parser().parse_args()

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
    audio = _load_audio(str(input_path))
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
    detected_language = result["language"]
    print(f"      Detected language: {detected_language}")

    # Free VRAM before loading next model
    empty_device_cache(asr_device)

    print("[3/4] Aligning word-level timestamps...")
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
    empty_device_cache(align_device)

    print("[4/4] Running speaker diarization...")
    return_emb = args.profiles is not None

    def run_diarize(dev):
        diarize_model = whisperx.diarize.DiarizationPipeline(
            token=hf_token, device=dev
        )
        return diarize_model(
            audio,
            min_speakers=args.min_speakers,
            max_speakers=args.max_speakers,
            return_embeddings=return_emb,
        )

    diarize_result, _ = with_mps_fallback(torch_device, "diarization", run_diarize)
    if return_emb:
        diarize_segments, speaker_embeddings = diarize_result
    else:
        diarize_segments = diarize_result
        speaker_embeddings = None

    result = whisperx.assign_word_speakers(diarize_segments, result)

    # Auto-identify speakers if profiles provided
    name_map = None
    if args.profiles and speaker_embeddings:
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

    # Write a readable transcript
    txt_path = output_dir / f"{stem}.transcript.txt"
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

    print(f"\nDone.\n  Transcript: {txt_path}\n  Segments:   {json_path}")

if __name__ == "__main__":
    main()
