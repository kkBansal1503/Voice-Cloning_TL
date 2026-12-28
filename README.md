# Voice Cloning & Speech Synthesis Studio

**Mentor:** Krishan Kant Bansal  
**Project:** Voice Cloning & Speech Synthesis Studio   
**Primary Technologies:** Python, PyTorch, Coqui XTTS-v2, Librosa, SoundFile, Streamlit, Matplotlib

---

## Project Introduction

**Voice Cloning & Speech Synthesis Studio** is a modular, GitHub-ready Python application combining **Digital Signal Processing (DSP)**, spectral visualization (**FFT** and **Mel-spectrograms**), optional stationary **noise reduction**, zero-shot **voice cloning** via **Coqui XTTS-v2**, and an interactive **Streamlit** web interface designed around **Responsible AI** practices.

The repository is structured so that developers and reviewers can inspect, fork, clone, test, and run each stage independently—starting from lightweight offline DSP analysis without downloading large neural speech models.

---

## Project Objectives & Four-Week Roadmap

| Week | Milestone | Implementation Status & Focus |
|---|---|---|
| **Week 1** | **DSP Fundamentals** | Standalone CLI analyzer (`scripts/analyze_audio.py`) covering waveform plotting, sampling rate inspection, peak/RMS metrics, Fast Fourier Transform (FFT) magnitude spectrum, and Mel-spectrograms using Librosa, SoundFile, and Matplotlib. |
| **Week 2** | **Voice Cloning MVP** | Modular `VoiceCloneEngine` (`src/tts_engine.py`) with lazy-loaded Coqui XTTS-v2 (`xtts_local`) for zero-shot multilingual voice cloning, CUDA/CPU detection, plus explicit `remote_api`, `gtts_fallback`, and `demo_passthrough` backends. |
| **Week 3** | **Interactive Studio** | Responsive Streamlit application (`app.py`) with a strict two-option reference selector (`Recorded mic` / `Uploaded file`), strict source isolation, optional noise reduction and silence trimming, session-state persistence, WAV downloads, and side-by-side Mel-spectrogram comparisons. |
| **Week 4** | **Responsible AI & Demo** | Explicit speaker-consent acknowledgment gating, AI-generated audio disclosures, clear cloning vs. TTS vs. demo badges, optional non-tamper-proof RIFF/INFO provenance metadata and subtle acoustic tag, offline unit tests, and GitHub hygiene. |

---

## Features

- **Audio DSP Pipeline (`src/audio_utils.py`)**
  - WAV, MP3, and OGG decoding with SoundFile primary decoder and Librosa fallback.
  - Stereo/multichannel-to-mono conversion, `float32` normalization, and resampling.
  - Optional stationary noise reduction (`noisereduce`) with graceful fallback when unavailable.
  - Silence trimming (`librosa.effects.trim`) with a non-empty waveform safety guard.
  - Peak-referenced Mel-spectrogram computation (`compute_mel_db`).
  - Playable `PCM_16` WAV encoding (`wav_bytes_from_array`).
  - Optional RIFF `LIST/INFO` provenance metadata embedding and optional subtle high-frequency tag (informational only; **not tamper-proof**).
- **Standalone DSP Analyzer (`scripts/analyze_audio.py`)**
  - Works independently of Streamlit and Coqui XTTS-v2.
  - Prints duration, sample rate, channels, sample count, peak amplitude, and RMS amplitude.
  - Saves waveform, Mel-spectrogram, and optional FFT magnitude spectrum plots to `outputs/`.
- **Modular Speech Engine (`src/tts_engine.py`)**
  - **Never silently swaps backends** when the selected backend fails.
  - Lazy model loading (never downloads XTTS weights on startup).
  - Windows-safe `FFMPEG_BIN_DIR` DLL registration using `os.add_dll_directory()` with live handle retention.
  - Clear backend distinctions:

| Backend | Type | Working Sample Rate | Notes |
|---|---|---|---|
| `xtts_local` *(default)* | **Genuine Voice Cloning** | `24000 Hz` | Local Coqui XTTS-v2 zero-shot cloning using PyTorch (CUDA or CPU). |
| `remote_api` | **Genuine Voice Cloning** | `22050 Hz` | Sends speaker audio, text, and language via HTTP POST to your configured endpoint. |
| `gtts_fallback` | **Standard TTS (NOT Cloning)** | `22050 Hz` | Uses Google Translate TTS (`en`, `hi`, `es`, `fr`, `de`). Does not clone speaker voice. |
| `demo_passthrough` | **Smoke Test (NOT Speech)** | `22050 Hz` | Echoes a safe copy of the cleaned reference audio for offline UI/pipeline verification. |

- **Interactive Streamlit Studio (`app.py`)**
  - Strict two-option `Reference Audio Source` selector (`Recorded mic` / `Uploaded file`) with full isolation between sources—no sample audio buttons or hidden fallbacks.
  - Mandatory consent acknowledgment checkbox gating the **Generate Speech** button.
  - `@st.cache_resource` engine caching keyed strictly by `(backend, model_name, remote_url)` (user recordings are never cached globally).
  - Persistent `st.session_state["studio_result"]` keeping side-by-side results visible across reruns.
  - Side-by-side audio players, WAV download buttons, metrics, and `magma` Mel-spectrograms with proper Matplotlib figure cleanup.

---

## Technology Stack

| Technology | Purpose |
|---|---|
| **Python** | Core language for DSP, synthesis orchestration, CLI tooling, and tests |
| **PyTorch / TorchAudio** | Deep-learning runtime and CUDA/CPU device execution for Coqui XTTS-v2 |
| **Coqui XTTS-v2** | Multilingual zero-shot voice cloning model (`tts_models/multilingual/multi-dataset/xtts_v2`) |
| **Librosa** | Resampling, silence trimming, STFT/FFT analysis, and Mel-spectrogram extraction |
| **SoundFile** | Fast WAV/OGG/FLAC reading and `PCM_16` WAV encoding |
| **noisereduce** | Optional stationary spectral noise reduction |
| **Matplotlib** | Waveform, Mel-spectrogram, and FFT magnitude spectrum plots |
| **Streamlit** | Interactive web studio, microphone/file inputs, caching, and session state |
| **python-dotenv** | Local `.env` configuration loading |
| **requests** | HTTP client for the optional `remote_api` backend |
| **gTTS** | Optional standard text-to-speech fallback (`en`, `hi`, `es`, `fr`, `de`) |
| **pytest** | Offline deterministic unit testing |

---

## Repository Structure

```text
Voice-Cloning/
│
├── .gitignore
├── .env.example
├── CONTRIBUTING.md
├── LICENSE
├── README.md
├── requirements.txt
├── pyproject.toml
├── app.py
│
├── config/
│   └── settings.py
│
├── src/
│   ├── __init__.py
│   ├── audio_utils.py
│   └── tts_engine.py
│
├── scripts/
│   └── analyze_audio.py
│
├── data/
│   └── .gitkeep
│
├── outputs/
│   └── .gitkeep
│
└── tests/
    └── test_audio_utils.py
```

---

## VS Code Installation (Windows PowerShell)

1. **Clone the repository:**
   ```powershell
   git clone https://github.com/<your-username>/Voice-Cloning.git
   cd Voice-Cloning
   ```
2. **Open the folder in VS Code:**
   ```powershell
   code .
   ```
3. **Create a virtual environment:**
   ```powershell
   python -m venv .venv
   ```
4. **Activate the virtual environment:**
   ```powershell
   .\.venv\Scripts\Activate.ps1
   ```
5. **Upgrade pip:**
   ```powershell
   python -m pip install --upgrade pip
   ```
6. **Install core dependencies:**
   ```powershell
   python -m pip install -r requirements.txt
   ```
   *(Optional: install `torch`, `torchaudio`, and `coqui-tts` separately once you confirm Python/CUDA compatibility—see below.)*
7. **Configure local environment variables:**
   ```powershell
   Copy-Item .env.example .env
   ```
   Open `.env` and adjust `TTS_BACKEND`, `REMOTE_API_URL`, or `FFMPEG_BIN_DIR` as needed. Never commit `.env`.
8. **Select the interpreter in VS Code:**  
   Press `Ctrl+Shift+P` -> **Python: Select Interpreter** -> choose `.\.venv\Scripts\python.exe`.
9. **Run the application:**
   ```powershell
   python -m streamlit run app.py
   ```

---

## CUDA and RTX Verification

Having an NVIDIA RTX GPU does **not** automatically mean PyTorch is using CUDA—a CPU-only PyTorch wheel or mismatched CUDA driver/toolkit will silently run on CPU.

Check your GPU driver, PyTorch build, and CUDA availability with:

```powershell
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
python -c "import torch; print('PyTorch:', torch.__version__); print('CUDA build:', torch.version.cuda); print('CUDA available:', torch.cuda.is_available())"
```

- If `CUDA available: False` while `nvidia-smi` lists your GPU, you currently have a CPU-only PyTorch installation (e.g., `+cpu`) or an incompatible driver/wheel pair.
- Reinstall PyTorch from the official index matching your CUDA version and Python release, then re-run the check above.
- The studio inspects `torch.cuda.is_available()` honestly and falls back to CPU if CUDA is unavailable.

---

## FFmpeg Windows Setup

### Why FFmpeg May Be Required
MP3 decoding (such as `gtts_fallback` output or uploaded MP3 files) and TorchCodec-based audio loading in newer PyTorch/TorchAudio releases may require shared FFmpeg DLLs (`avcodec-*.dll`, `avformat-*.dll`, `avutil-*.dll`).

### Configuration
1. Install a **shared** FFmpeg build for Windows (containing `.dll` files in its `bin` folder).
2. Locate the directory containing `avcodec-*.dll` (do **not** hardcode personal paths in source code).
3. Add it to your local `.env` file:
   ```env
   FFMPEG_BIN_DIR=<path-to-your-ffmpeg-shared-bin-folder>
   ```
4. `src/tts_engine.py` reads `FFMPEG_BIN_DIR`, verifies it exists on Windows, calls `os.add_dll_directory()` safely, and keeps the returned handle alive for the lifetime of the Python process.
5. Restart your VS Code terminal after changing `.env` or system `PATH`.

### Troubleshooting TorchCodec / FFmpeg Errors
1. Confirm you installed a **shared** FFmpeg build (not static-only).
2. Double-check `FFMPEG_BIN_DIR` points directly to the folder containing `avcodec-*.dll`.
3. Confirm the required DLLs exist and match Python's architecture (64-bit).
4. Restart the VS Code terminal and re-activate `.venv`.
5. Verify PyTorch, TorchAudio, and TorchCodec version compatibility.

---

## Running the DSP Analyzer (Week 1)

Run from the repository root (does **not** require Streamlit or XTTS-v2):

```powershell
python scripts/analyze_audio.py path/to/audio.wav
```

Optional flags:
- `--output-dir <dir>` — override the default `outputs/` folder.
- `--n-fft <int>` — FFT window size (default `2048`).
- `--hop-length <int>` — STFT hop length (default `512`).
- `--n-mels <int>` — Mel frequency bins (default `80`).
- `--no-fft` — skip generating the FFT magnitude spectrum plot.

Generated files (gitignored automatically inside `outputs/`):
- `<name>_waveform.png` — time-domain amplitude waveform.
- `<name>_mel_spectrogram.png` — peak-referenced Mel-spectrogram (`magma`).
- `<name>_fft_spectrum.png` — single-sided Hann-windowed FFT magnitude spectrum (unless `--no-fft`).

---

## Running the Streamlit Studio

```powershell
python -m streamlit run app.py
```

Workflow inside the studio:
1. Choose a **Synthesis Backend** in the sidebar (`xtts_local`, `remote_api`, `gtts_fallback`, or `demo_passthrough`).
2. Adjust preprocessing (`noisereduce` denoising, silence trimming) and optional provenance toggles.
3. Choose **Reference Audio Source** (`Recorded mic` or `Uploaded file`) and provide audio for that selected source only.
4. Enter your text prompt and choose a supported language.
5. Review and acknowledge the **Speaker Consent & Responsible AI** notice.
6. Click **Generate Speech**.
7. Compare **Original (Cleaned) Reference** and **Generated Voice** side-by-side, inspect Mel-spectrograms, and download either WAV file.

---

## Testing

Run the offline unit test suite from the repository root:

```powershell
python -m pytest -q
```

All tests use deterministic synthetic signals in memory or temporary directories and require no internet connection, personal recordings, or model downloads. They verify:
- WAV bytes to mono conversion
- Stereo-to-mono conversion
- Sample-rate resampling
- `float32` bounds and finite-value validation
- Noise reduction and silence trimming
- Non-empty trimming safety guard on pure silence
- Very short waveform handling
- Mel-spectrogram shape and peak-referenced dB validity
- `PCM_16` WAV encoding and decoding round-trip
- Corrupted, empty, and non-finite input error handling
- RIFF `LIST/INFO` provenance embedding compatibility
- Non-mutating optional acoustic watermark behavior
- `demo_passthrough` engine smoke test and empty-prompt validation

---

## Limitations

- **Model downloads & disk space:** Coqui XTTS-v2 downloads multi-gigabyte model weights on its first run and requires an active internet connection for that initial download.
- **Hardware & CPU speed:** Local XTTS-v2 inference is significantly slower on CPU than on a compatible CUDA GPU.
- **Python compatibility:** Legacy `TTS` releases may not ship wheels for very new Python versions (e.g., Python 3.13/3.14); check `coqui-tts` / PyTorch wheel compatibility before installing optional XTTS dependencies (Python 3.10–3.12 is typically the safest target for XTTS).
- **TTS vs. Voice Cloning:** `gtts_fallback` produces standard text-to-speech only and does not clone the reference voice; `demo_passthrough` echoes cleaned reference audio for testing only.
- **Provenance limitations:** RIFF `LIST/INFO` metadata and optional high-frequency sine tags are **not tamper-proof** and can be removed by editors, format converters, or messaging apps.
- **Third-party licenses:** Pre-trained XTTS-v2 weights are distributed under Coqui's Public Model License (CPML), separate from this repository's MIT License.

---

## Ethical Usage

This studio is built strictly for educational, research, and explicitly authorized voice synthesis workflows:

- Obtain **explicit, informed permission** from the speaker before using any voice recording.
- **Never** use this software for impersonation, fraud, harassment, phishing, misinformation, or deceptive purposes.
- **Clearly disclose** synthesized audio as AI-generated when sharing or presenting results.
- Checking the in-app consent checkbox records a session acknowledgment only—it is **not** legal proof of consent.

---

## Demo Video Checklist (2-Minute Plan)

*(Note: No demo video is included in this repository—use this outline when recording your submission walkthrough.)*

- **0:00–0:15:** Introduce yourself, the project goal, mentor Krishan Kant Bansal, and the 4-week roadmap.
- **0:15–0:35:** Walk through the modular architecture (`config/`, `src/`, `scripts/`, `app.py`, `tests/`) and run `python scripts/analyze_audio.py <sample.wav>` to show waveform, FFT, and Mel-spectrogram outputs.
- **0:35–1:05:** Open the Streamlit studio, demonstrate the strict two-option reference selector (`Recorded mic` / `Uploaded file`), and show consent gating keeping the Generate button disabled until acknowledged.
- **1:05–1:35:** Enter a text prompt, select a backend, explain whether it performs genuine voice cloning, standard TTS, or demo passthrough, and generate audio.
- **1:35–1:50:** Play the Original (Cleaned) Reference and Generated Voice side-by-side, highlight the Mel-spectrograms, sample rates, durations, provenance panel, and WAV downloads.
- **1:50–2:00:** Show `python -m pytest -q` passing, note `.gitignore` hygiene, and close.

---

## Forking & Contributing

Contributions are welcome! Please read [CONTRIBUTING.md](CONTRIBUTING.md) for the full fork, branch, testing, linting, and pull-request workflow.
# Voice-Cloning_TL

This project aims to develop a voice cloning system that can learn the characteristics of a person's voice from audio samples and generate new speech that sounds similar to the original speaker.

The goal is to explore speech processing, audio analysis, and machine learning techniques to create natural-sounding, AI-generated speech while ensuring responsible and consent-based use of voice data.

Note: This is an initial project description and will be updated as development progresses.
