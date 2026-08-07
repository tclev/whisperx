# WhisperX Meeting Transcription

Transcribes audio/video files with word-level timestamps, speaker diarization, and optional speaker identification.

## Prerequisites

- Python 3.10–3.12
- An NVIDIA GPU, Apple Silicon Mac, or CPU
- [ffmpeg](https://ffmpeg.org/) — install via `winget install ffmpeg` on Windows
- A [Hugging Face](https://huggingface.co/) account and access token
  - Accept the model terms at: https://huggingface.co/pyannote/speaker-diarization-community-1

## Setup

```bash
# 1. Create and activate a virtual environment
python -m venv .venv

# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Set your Hugging Face token
# Windows (PowerShell)
$env:HF_TOKEN = "hf_your_token_here"
# macOS / Linux
export HF_TOKEN="hf_your_token_here"
```

## Usage

### Transcribe a meeting

```bash
python transcribe.py "meeting.mp3"
```

The default ASR backend is CTranslate2. On Apple Silicon, opt into the MLX
backend with the stable `large-v3-turbo` model:

```bash
python transcribe.py "meeting.mp3" \
  --model large-v3-turbo \
  --asr-backend mlx
```

MLX is available only on Apple Silicon. The model is downloaded the first
time it is used and then cached by Hugging Face. MLX handles ASR only;
alignment and diarization continue to use PyTorch and the existing
`--torch-device` selection.

Outputs `meeting.transcript.txt` and `meeting.segments.json` in the same folder as the audio file.

Options:
```
--model       Whisper model size: tiny, base, small, medium, large-v3, large-v3-turbo (default: large-v3)
--language    Language code e.g. en, fr, de — or 'auto' to detect (default: en)
--min-speakers / --max-speakers   Constrain speaker count
--output-dir  Write output to a specific folder
--profiles    Path to a speaker profiles JSON for auto-identification
--torch-device PyTorch device for alignment/diarization: auto, cpu, or mps
```

On Apple Silicon, `--torch-device auto` keeps Whisper transcription on the
CPU using INT8 CTranslate2 inference and uses MPS for PyTorch-based alignment
and diarization when available. Use `--torch-device cpu` to disable MPS, or
`--torch-device mps` to require MPS.

---

### Speaker identification

Build a profile database of known speakers so future transcripts use real names instead of `SPEAKER_00`.

`speaker_id.py` uses `speaker_profiles.json` by default. To use a different
profile file, place `--profiles <file>.json` before the subcommand, for example:

```bash
python speaker_id.py --profiles profiles/game-a.json enroll "meeting.mp3"
```

**1. Enroll speakers from a known recording:**

```bash
python speaker_id.py enroll "meeting.mp3"
```

For each detected speaker, you'll be prompted for their name. Type `play` to hear a sample clip before deciding.

Or skip the prompts by pre-assigning labels:

```bash
python speaker_id.py enroll "meeting.mp3" --labels "SPEAKER_00=Alice" "SPEAKER_01=Bob"
```

**2. Transcribe with auto-identification:**

```bash
python transcribe.py "new_meeting.mp3" --profiles speaker_profiles.json
```

**3. Identify speakers in a recording that's already been transcribed:**

```bash
python speaker_id.py identify "meeting.mp3"
```

Produces `meeting.identified.txt` and `meeting.identified.json` with real names.

**Manage profiles:**

```bash
python speaker_id.py list                        # show enrolled speakers
python speaker_id.py remove Alice                # remove a speaker
python speaker_id.py enroll "meeting2.mp3"       # add more samples (improves accuracy)
```

The `--threshold` flag on `identify` controls match sensitivity (default: 0.65, range 0–1).

---

### CPU-only setup

If you don't have an NVIDIA GPU, uncomment the CPU-only PyTorch index line in
`requirements.txt` before installing:

```
--extra-index-url https://download.pytorch.org/whl/cpu
```

Transcription will be slower but otherwise fully functional.
