# WhisperX Meeting Transcription

Transcribes audio/video files with word-level timestamps, speaker diarization, and optional speaker identification.

## Prerequisites

- **Python 3.10–3.13** (whisperx does not yet support 3.14 — check with `python --version`)
- An NVIDIA GPU (recommended), Apple Silicon, or CPU. On Apple Silicon, alignment
  and diarization can use MPS, and ASR can optionally use MLX — see below.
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

To record pipeline performance, add `--timings`:

```bash
python transcribe.py "meeting.mp3" --model large-v3-turbo --timings
```

To override pyannote's speaker-embedding batch size, add
`--diarization-embedding-batch-size 64`:

```bash
python transcribe.py "meeting.mp3" --model large-v3-turbo --timings \
  --diarization-embedding-batch-size 64
```

When omitted, the flag preserves pyannote's configured default (32). Any
positive integer may be supplied; larger values may increase memory use and
can be benchmarked with `--timings`. Timing JSON records the effective value
as `diarization_embedding_batch_size`.

This also writes the sibling file `meeting.timings.json` beside the transcript
and segments files. Its stage values are wall-clock durations for audio
decoding, ASR, alignment, diarization, speaker-profile matching, output
writing, and the total run. Use timing files from cached CTranslate2 and MLX
runs with the same input and model to compare backends; the backend and device
metadata in each file identifies the run being compared. `torch_device` is the
resolved device preference; `alignment_device` and `diarization_device` record
the device actually used by each PyTorch stage after any MPS fallback.

The diarization timing fields are:

```
diarization_model_loading_seconds
diarization_segmentation_seconds
diarization_embedding_seconds
diarization_postprocessing_seconds
diarization_seconds
```

`diarization_seconds` is the end-to-end aggregate. The other four fields show
where that time is spent: model loading, pyannote segmentation, speaker
embedding inference, and result postprocessing. Segmentation and embedding
use WhisperX's existing pyannote progress phases. These fields are diagnostic
only and do not change diarization behavior.

Options:
```
--model       Whisper model size: tiny, base, small, medium, large-v3, large-v3-turbo (default: large-v3)
--language    Language code e.g. en, fr, de — or 'auto' to detect (default: en)
--min-speakers / --max-speakers   Constrain speaker count
--output-dir  Write output to a specific folder
--profiles    Path to a speaker profiles JSON for auto-identification
--torch-device PyTorch device for alignment/diarization: auto, cpu, cuda, or mps
--diarization-embedding-batch-size
              Override pyannote speaker-embedding batch size; must be positive
--timings     Write a sibling .timings.json performance report
```

#### Apple Silicon

Two independent choices, because they cover different stages:

| Stage | Flag | Options on Apple Silicon |
| --- | --- | --- |
| ASR (transcription) | `--asr-backend` | `ctranslate2` (CPU/INT8) or `mlx` (GPU) |
| Alignment + diarization | `--torch-device` | `cpu` or `mps` |

CTranslate2 has no MPS backend, so with the default `--asr-backend ctranslate2`
transcription runs on the CPU. `--asr-backend mlx` moves it onto the GPU
instead. Either way the PyTorch stages are governed separately by
`--torch-device`, which `auto` resolves to MPS when available.

Use `--torch-device cpu` to disable MPS, or `--torch-device mps` to require it
(the run fails immediately if MPS is unavailable, rather than silently using
the CPU).

Some pyannote and wav2vec2 ops still have no MPS kernel depending on your torch
build. If one is hit, that stage automatically retries on the CPU and prints a
warning rather than losing the run. To let individual ops fall back instead of
moving the whole stage, set `PYTORCH_ENABLE_MPS_FALLBACK=1` before running:

```bash
PYTORCH_ENABLE_MPS_FALLBACK=1 python transcribe.py "meeting.mp3"
```

---

### Speaker identification

Build a profile database of known speakers so future transcripts use real names instead of `SPEAKER_00`.

`speaker_id.py` uses `speaker_profiles.json` by default. To use a different
profile file, place `--profiles <file>.json` before the subcommand, for example:

```bash
python speaker_id.py --profiles profiles/game-a.json enroll "meeting.mp3"
```

`--torch-device` works the same way here as it does for `transcribe.py`, and
likewise must come before the subcommand:

```bash
python speaker_id.py --torch-device cpu enroll "meeting.mp3"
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

**`MPS was requested but is not available in this environment.`**
You passed `--torch-device mps` on a machine without a usable MPS backend. Drop
the flag to fall back automatically, or check that you're on Apple Silicon with
a PyPI (not CPU-index) torch wheel.

---

## Running tests

Device-selection and ASR-backend logic are covered by unit tests that mock the
torch backends and MLX, so they run anywhere — no GPU, no model downloads:

```bash
python -m unittest discover -s tests -t .
```
