# WhisperX Meeting Transcription

Transcribes audio/video files with word-level timestamps, speaker diarization, and optional speaker identification.

## Prerequisites

- **Python 3.10–3.13** (whisperx does not yet support 3.14 — check with `python --version`)
- An NVIDIA GPU (recommended) or CPU. Apple Silicon works CPU-only.
- [ffmpeg](https://ffmpeg.org/) — `winget install ffmpeg` on Windows, `brew install ffmpeg` on macOS
- A [Hugging Face](https://huggingface.co/) account and access token
  - Accept the model terms at: https://huggingface.co/pyannote/speaker-diarization-community-1

## Setup

```bash
# 1. Create and activate a virtual environment (use python3.12 or python3.13 explicitly if
#    your default `python` resolves to 3.14 or newer)
python -m venv .venv

# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

# 2. Install PyTorch — pick ONE:

# Windows / Linux with an NVIDIA GPU (CUDA 12.8):
pip install torch torchaudio --extra-index-url https://download.pytorch.org/whl/cu128

# macOS or CPU-only:
pip install torch torchaudio

# 3. Install the rest of the dependencies
pip install -r requirements.txt

# 4. Set your Hugging Face token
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

Outputs `meeting.transcript.txt` and `meeting.segments.json` in the same folder as the audio file.

Options:
```
--model       Whisper model size: tiny, base, small, medium, large-v3 (default: large-v3)
--language    Language code e.g. en, fr, de — or 'auto' to detect (default: en)
--min-speakers / --max-speakers   Constrain speaker count
--output-dir  Write output to a specific folder
--profiles    Path to a speaker profiles JSON for auto-identification
```

---

### Speaker identification

Build a profile database of known speakers so future transcripts use real names instead of `SPEAKER_00`.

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

### Troubleshooting

**`ERROR: Could not find a version that satisfies the requirement whisperx`**
Your Python version is too new (3.14+) or too old (<3.10). Recreate the venv with Python 3.12 or 3.13:
```bash
# macOS, via pyenv
brew install pyenv
pyenv install 3.12
pyenv local 3.12
python -m venv .venv
```

**CPU-only / no NVIDIA GPU**
Just run `pip install torch torchaudio` (no `--extra-index-url`) in step 2 above. Transcription will be slower but otherwise fully functional.
