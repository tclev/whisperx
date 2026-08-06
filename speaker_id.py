"""
Speaker identification utility for WhisperX.

Builds a profile database of known speakers from diarized audio, then
auto-identifies them in future transcriptions using cosine similarity
on pyannote speaker embeddings.

Usage:
  # Uses speaker_profiles.json by default.

  # Enroll speakers from a diarized recording (interactive labeling)
  python speaker_id.py enroll meeting.mkv

  # Enroll with pre-assigned labels (skip interactive prompt)
  python speaker_id.py enroll meeting.mkv --labels "SPEAKER_00=Alice" "SPEAKER_01=Bob"

  # Identify speakers in a new recording and relabel the transcript
  python speaker_id.py identify meeting2.mkv

  # List enrolled speakers
  python speaker_id.py list

  # Remove a speaker
  python speaker_id.py remove Alice

  # To use a different profile file, put --profiles before the subcommand:
  python speaker_id.py --profiles profiles/game-a.json enroll meeting.mkv
"""

import argparse
import json
import os
import subprocess
import sys
import warnings
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import torch

import whisperx
import whisperx.diarize

warnings.filterwarnings("ignore", category=UserWarning, module="pyannote")

DEFAULT_PROFILES = "speaker_profiles.json"


def resolve_asr_device() -> str:
    """Return a device supported by faster-whisper/CTranslate2."""
    return "cuda" if torch.cuda.is_available() else "cpu"


def resolve_torch_device(preference: str = "auto") -> str:
    """Return the PyTorch device for alignment and diarization."""
    mps_backend = getattr(torch.backends, "mps", None)
    mps_available = mps_backend is not None and mps_backend.is_available()

    if preference == "cpu":
        return "cpu"

    if preference == "mps":
        if not mps_available:
            sys.exit("MPS was requested but is not available in this Python environment.")
        return "mps"

    if torch.cuda.is_available():
        return "cuda"

    if mps_available:
        return "mps"

    return "cpu"


def empty_device_cache(device: str) -> None:
    """Release cached allocations for a PyTorch device."""
    if device == "cuda":
        torch.cuda.empty_cache()
    elif device == "mps":
        torch.mps.empty_cache()


def cosine_similarity(a: list[float], b: list[float]) -> float:
    a_arr = np.array(a, dtype=np.float64)
    b_arr = np.array(b, dtype=np.float64)
    norm_a = np.linalg.norm(a_arr)
    norm_b = np.linalg.norm(b_arr)
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return float(np.dot(a_arr, b_arr) / (norm_a * norm_b))


def load_profiles(path: str) -> dict:
    """Load speaker profiles from JSON. Returns dict with 'speakers' key."""
    p = Path(path)
    if p.exists():
        with p.open("r", encoding="utf-8") as f:
            return json.load(f)
    return {"speakers": {}}


def save_profiles(profiles: dict, path: str):
    with Path(path).open("w", encoding="utf-8") as f:
        json.dump(profiles, f, indent=2, ensure_ascii=False)


def _find_tool(name: str) -> Optional[str]:
    """Find an ffmpeg tool (ffmpeg, ffplay) in PATH or common Windows install locations."""
    import shutil
    found = shutil.which(name)
    if found:
        return found
    exe = name + ".exe"
    candidates = [
        rf"C:\ffmpeg\bin\{exe}",
        rf"C:\Program Files\ffmpeg\bin\{exe}",
        rf"C:\Program Files (x86)\ffmpeg\bin\{exe}",
        os.path.expanduser(rf"~\scoop\shims\{exe}"),
        os.path.expanduser(rf"~\AppData\Local\Microsoft\WinGet\Links\{exe}"),
        os.path.expanduser(rf"~\AppData\Local\Programs\ffmpeg\bin\{exe}"),
        os.path.expanduser(rf"~\AppData\Local\Microsoft\WinGet\Packages\Gyan.FFmpeg_Microsoft.Winget.Source_8wekyb3d8bbwe\ffmpeg-8.1.2-full_build\bin\{exe}"),
        # WinGet version-agnostic search
        *sorted(Path(os.path.expanduser(r"~\AppData\Local\Microsoft\WinGet\Packages")).glob(
            rf"Gyan.FFmpeg*\ffmpeg-*\bin\{exe}"
        ), reverse=True)[:1],
    ]
    try:
        import imageio_ffmpeg
        candidates.insert(0, imageio_ffmpeg.get_ffmpeg_exe().replace("ffmpeg.exe", exe))
    except (ImportError, RuntimeError):
        pass
    for c in candidates:
        if os.path.isfile(c):
            return c
    return None


def _load_audio(audio_path: str) -> np.ndarray:
    """Load audio as 16kHz mono float32 using ffmpeg (searched beyond just PATH)."""
    from whisperx.audio import SAMPLE_RATE
    ffmpeg = _find_tool("ffmpeg")
    if ffmpeg is None:
        sys.exit(
            "ffmpeg not found. Install it and restart your terminal:\n"
            "  winget install ffmpeg\n"
            "Or if already installed, add its bin\\ folder to your PATH."
        )
    cmd = [
        ffmpeg, "-nostdin", "-threads", "0", "-i", audio_path,
        "-f", "s16le", "-ac", "1", "-acodec", "pcm_s16le",
        "-ar", str(SAMPLE_RATE), "-",
    ]
    out = subprocess.run(cmd, capture_output=True, check=True).stdout
    return np.frombuffer(out, np.int16).flatten().astype(np.float32) / 32768.0


def extract_embeddings(audio_path: str, hf_token: str, device: str,
                       min_speakers: Optional[int] = None,
                       max_speakers: Optional[int] = None,
                       ) -> tuple[dict[str, list[float]], pd.DataFrame]:
    """Run diarization and return (embeddings, diarize_df)."""
    print(f"Loading diarization model on {device}...")
    diarize_model = whisperx.diarize.DiarizationPipeline(token=hf_token, device=device)

    print(f"Diarizing {Path(audio_path).name}...")
    audio = _load_audio(audio_path)
    diarize_df, embeddings = diarize_model(
        audio,
        min_speakers=min_speakers,
        max_speakers=max_speakers,
        return_embeddings=True,
    )

    if embeddings is None:
        sys.exit("Diarization did not return embeddings. Check your pyannote model version.")

    # Show summary of who spoke when
    print(f"\nFound {len(embeddings)} speakers:")
    for speaker in sorted(embeddings.keys()):
        rows = diarize_df[diarize_df["speaker"] == speaker]
        total_sec = (rows["end"] - rows["start"]).sum()
        print(f"  {speaker}: {total_sec:.1f}s of speech")

    return embeddings, diarize_df


def play_speaker_sample(audio_path: str, diarize_df: pd.DataFrame,
                        speaker: str, duration: float = 10.0):
    """Play a sample of a speaker's voice using ffplay.

    Picks the longest segment (up to `duration` seconds) for the speaker
    so you hear a representative clip.
    """
    rows = diarize_df[diarize_df["speaker"] == speaker].copy()
    if rows.empty:
        print(f"  No segments found for {speaker}")
        return

    # Pick the longest segment
    rows["duration"] = rows["end"] - rows["start"]
    best = rows.loc[rows["duration"].idxmax()]
    start = best["start"]
    clip_dur = min(best["duration"], duration)

    print(f"  Playing {clip_dur:.1f}s sample from {start:.1f}s... (close ffplay window to stop)")
    ffplay = _find_tool("ffplay")
    if ffplay is None:
        print("  ffplay not found. Install ffmpeg to enable playback.")
        return
    subprocess.run(
        [ffplay, "-nodisp", "-autoexit", "-ss", str(start), "-t", str(clip_dur), audio_path],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


def identify_speakers(new_embeddings: dict[str, list[float]],
                      profiles: dict,
                      threshold: float = 0.65) -> dict[str, tuple[str, float]]:
    """
    Match new speaker embeddings against known profiles.

    Returns: {diarization_label: (known_name, similarity_score)}
    Only includes matches above the threshold.
    """
    known = profiles.get("speakers", {})
    if not known:
        return {}

    matches = {}
    for new_label, new_emb in new_embeddings.items():
        best_name = None
        best_score = -1.0
        for name, profile in known.items():
            for stored_emb in profile["embeddings"]:
                score = cosine_similarity(new_emb, stored_emb)
                if score > best_score:
                    best_score = score
                    best_name = name
        if best_score >= threshold:
            matches[new_label] = (best_name, best_score)

    return matches


def cmd_enroll(args):
    hf_token = (os.environ.get("HF_TOKEN") or "").strip()
    if not hf_token:
        sys.exit("HF_TOKEN environment variable not set.")

    device = resolve_torch_device(args.torch_device)
    embeddings, diarize_df = extract_embeddings(
        args.input, hf_token, device,
        min_speakers=args.min_speakers,
        max_speakers=args.max_speakers,
    )

    profiles = load_profiles(args.profiles)

    # Parse --labels flags like "SPEAKER_00=Alice"
    preset_labels = {}
    if args.labels:
        for item in args.labels:
            if "=" not in item:
                print(f"Warning: ignoring malformed label '{item}' (expected SPEAKER_XX=Name)")
                continue
            k, v = item.split("=", 1)
            preset_labels[k.strip()] = v.strip()

    audio_path = str(Path(args.input).resolve())

    for speaker_label in sorted(embeddings.keys()):
        if speaker_label in preset_labels:
            name = preset_labels[speaker_label]
            print(f"  {speaker_label} -> {name} (from --labels)")
        else:
            while True:
                name = input(f"\n  Name for {speaker_label} (enter to skip, 'play' to hear): ").strip()
                if name.lower() == "play":
                    play_speaker_sample(audio_path, diarize_df, speaker_label)
                    continue
                break
            if not name:
                print(f"  Skipping {speaker_label}")
                continue

        if name not in profiles["speakers"]:
            profiles["speakers"][name] = {"embeddings": []}

        profiles["speakers"][name]["embeddings"].append(embeddings[speaker_label])
        print(f"  Enrolled {name} ({len(profiles['speakers'][name]['embeddings'])} sample(s))")

    save_profiles(profiles, args.profiles)
    print(f"\nProfiles saved to {args.profiles}")


def cmd_identify(args):
    hf_token = (os.environ.get("HF_TOKEN") or "").strip()
    if not hf_token:
        sys.exit("HF_TOKEN environment variable not set.")

    profiles = load_profiles(args.profiles)
    if not profiles.get("speakers"):
        sys.exit(f"No enrolled speakers in {args.profiles}. Run 'enroll' first.")

    device = resolve_torch_device(args.torch_device)
    embeddings, _ = extract_embeddings(
        args.input, hf_token, device,
        min_speakers=args.min_speakers,
        max_speakers=args.max_speakers,
    )

    matches = identify_speakers(embeddings, profiles, threshold=args.threshold)

    print("\nSpeaker identification results:")
    name_map = {}
    for label in sorted(embeddings.keys()):
        if label in matches:
            name, score = matches[label]
            name_map[label] = name
            print(f"  {label} -> {name} (confidence: {score:.3f})")
        else:
            name_map[label] = label
            print(f"  {label} -> (unknown)")

    # If a segments JSON exists, relabel it
    input_path = Path(args.input).resolve()
    seg_path = input_path.parent / f"{input_path.stem}.segments.json"
    if seg_path.exists():
        with seg_path.open("r", encoding="utf-8") as f:
            segments = json.load(f)

        for seg in segments:
            old = seg.get("speaker", "")
            seg["speaker"] = name_map.get(old, old)
            for word in seg.get("words", []):
                old_w = word.get("speaker", "")
                word["speaker"] = name_map.get(old_w, old_w)

        out_path = input_path.parent / f"{input_path.stem}.identified.json"
        with out_path.open("w", encoding="utf-8") as f:
            json.dump(segments, f, indent=2, ensure_ascii=False)
        print(f"\nRelabeled segments saved to {out_path}")

        # Also write a readable transcript
        txt_path = input_path.parent / f"{input_path.stem}.identified.txt"
        with txt_path.open("w", encoding="utf-8") as f:
            current_speaker = None
            current_start = None
            buffer = []

            def flush():
                if buffer and current_speaker is not None:
                    h = int(current_start // 3600)
                    m = int((current_start % 3600) // 60)
                    s = int(current_start % 60)
                    ts = f"{h:02d}:{m:02d}:{s:02d}"
                    f.write(f"[{ts}] {current_speaker}: {' '.join(buffer).strip()}\n\n")

            for seg in segments:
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

        print(f"Relabeled transcript saved to {txt_path}")
    else:
        print(f"\nNo segments file found at {seg_path}.")
        print("Run transcribe.py first, or pass the mapping to relabel manually.")

    # Print mapping as JSON for programmatic use
    map_path = input_path.parent / f"{input_path.stem}.speaker_map.json"
    with map_path.open("w", encoding="utf-8") as f:
        json.dump(name_map, f, indent=2)
    print(f"Speaker map saved to {map_path}")


def cmd_list(args):
    profiles = load_profiles(args.profiles)
    speakers = profiles.get("speakers", {})
    if not speakers:
        print("No enrolled speakers.")
        return
    print(f"Enrolled speakers ({len(speakers)}):")
    for name, data in sorted(speakers.items()):
        n = len(data.get("embeddings", []))
        print(f"  {name}: {n} embedding sample(s)")


def cmd_remove(args):
    profiles = load_profiles(args.profiles)
    name = args.name
    if name not in profiles.get("speakers", {}):
        sys.exit(f"Speaker '{name}' not found in profiles.")
    del profiles["speakers"][name]
    save_profiles(profiles, args.profiles)
    print(f"Removed '{name}' from {args.profiles}")


def main():
    parser = argparse.ArgumentParser(
        description="Speaker identification utility for WhisperX"
    )
    parser.add_argument("--profiles", default=DEFAULT_PROFILES,
                        help=f"Path to speaker profiles JSON (default: {DEFAULT_PROFILES})")
    parser.add_argument(
        "--torch-device",
        choices=("auto", "cpu", "mps"),
        default="auto",
        help="PyTorch device for diarization (default: auto)",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # enroll
    p_enroll = sub.add_parser("enroll", help="Enroll speakers from a diarized recording")
    p_enroll.add_argument("input", help="Path to audio/video file")
    p_enroll.add_argument("--labels", nargs="*",
                          help='Pre-assign labels: "SPEAKER_00=Alice" "SPEAKER_01=Bob"')
    p_enroll.add_argument("--min-speakers", type=int, default=None)
    p_enroll.add_argument("--max-speakers", type=int, default=None)

    # identify
    p_id = sub.add_parser("identify", help="Identify speakers in a new recording")
    p_id.add_argument("input", help="Path to audio/video file")
    p_id.add_argument("--threshold", type=float, default=0.65,
                      help="Cosine similarity threshold for matching (default: 0.65)")
    p_id.add_argument("--min-speakers", type=int, default=None)
    p_id.add_argument("--max-speakers", type=int, default=None)

    # list
    sub.add_parser("list", help="List enrolled speakers")

    # remove
    p_rm = sub.add_parser("remove", help="Remove a speaker from profiles")
    p_rm.add_argument("name", help="Speaker name to remove")

    args = parser.parse_args()

    if args.command == "enroll":
        cmd_enroll(args)
    elif args.command == "identify":
        cmd_identify(args)
    elif args.command == "list":
        cmd_list(args)
    elif args.command == "remove":
        cmd_remove(args)


if __name__ == "__main__":
    main()
