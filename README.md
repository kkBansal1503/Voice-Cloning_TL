# Voice-Cloning_TL — Voice Cloning & Speech Synthesis Studio

A collaborative 4-week **AI / Audio DSP** project building a zero-shot voice cloning studio using pretrained open-source models—with visual waveform, FFT, and Mel-spectrogram comparisons to teach the signal processing along the way.

> **Current status:** **Week 1, Push 1** — Repo hygiene, local DSP package skeleton (`src/voice_studio/`), synthetic tone generator, and waveform + FFT analyzer CLI are in place. Voice cloning, denoising, watermarking, and the Gradio web studio are planned for Weeks 2–4.

---

## Current Repository Contents

- [`.gitignore`](.gitignore) — Excludes model weights, secrets/tokens, real audio files, `data/*`, `outputs/*`, and local virtual environments
- [`pyproject.toml`](pyproject.toml) — Package configuration (`src/` layout), optional extras, `pytest`, and `ruff` settings
- [`requirements-dsp.txt`](requirements-dsp.txt) — Lightweight local DSP and testing dependencies
- [`src/voice_studio/audio_io.py`](src/voice_studio/audio_io.py) — Audio loading (`soundfile` + `librosa` fallback), mono mixdown, resampling, silence trimming, peak normalization, and 16-bit WAV export
- [`src/voice_studio/dsp.py`](src/voice_studio/dsp.py) — Time-domain summary stats, Hann-windowed single-sided FFT spectrum, dominant peak finder, and 2-panel waveform + FFT plotter
- [`scripts/generate_synthetic_wav.py`](scripts/generate_synthetic_wav.py) — Generates a deterministic dual-tone test WAV (440 Hz + 880 Hz) with fade edges (no human voice)
- [`scripts/analyze_audio.py`](scripts/analyze_audio.py) — CLI tool printing audio stats + top FFT peaks and saving a waveform/FFT plot
- [`docs/learning_notes.md`](docs/learning_notes.md) — Running log of tools, DSP notes, exact environment versions, and troubleshooting
- [`Contribute.md`](Contribute.md) — Step-by-step fork, branch, and pull request instructions

---

## Quickstart (Windows PowerShell — Local DSP Mode)

Uses **Python 3.11** locally (recommended if your default `python` is 3.13):

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements-dsp.txt
pip install -e . --no-deps

# Generate a synthetic 440 Hz + 880 Hz test WAV (gitignored in outputs/)
python scripts/generate_synthetic_wav.py

# Print stats/FFT peaks and save outputs/synth_test_analysis.png
python scripts/analyze_audio.py outputs/synth_test.wav

# Lint check
ruff check src scripts
```

---

## 4-Week Roadmap

- **Week 1 — Sound Waves, FFT, Spectrograms & Smoke Test**
  - [x] Push 1: `.gitignore`, DSP package skeleton, synthetic WAV generator, waveform + FFT analyzer CLI
  - [ ] Push 2: Log-Mel spectrogram + `--compare` mode, `tests/test_dsp.py`, HF ZeroGPU eligibility check, and Colab `coqui-tts[codec]` smoke test
- **Week 2 — Voice Cloning MVP:** Reusable `XTTSv2Cloner` wrapper + Colab T4 notebook cloning a 5–10 s clip with custom text and matched 24 kHz spectrogram comparisons
- **Week 3 — Interactive Studio & Live Deploy:** Gradio web studio (record/upload, text input, server-side consent guard, `noisereduce` on/off toggle with `y_noise` test) deployed to **Hugging Face ZeroGPU** (Python 3.12, module-level XTTS loading; Colab/Kaggle `share=True` fallback)
- **Week 4 — Watermarking, Polish & Demo:** WAV `RIFF/INFO` metadata + optional audible chime watermark, finalized README & learning notes, and 2-minute demo video

---

## Planned Model Stack & Licensing

| Component | Choice | Licence |
| --- | --- | --- |
| Primary TTS / cloning | **XTTS-v2** via maintained **`coqui-tts[codec]`** (Idiap fork) | Code: MPL-2.0 · Weights: **CPML (non-commercial only)** |
| Fallback TTS / cloning | **OpenVoice V2 + MeloTTS** (requires Python 3.9/3.10 recipe) | **MIT** (permissive) |
| DSP / UI / Denoise | `librosa`, `soundfile`, `scipy`, `matplotlib`, `noisereduce`, `gradio` | Open-source |

---

## Privacy & Ethics Policy

- **No unconsented voices** (or large audio files, model weights, or API tokens) may be committed to this repository.
- Local audio tests and generated clips belong under `data/` or `outputs/` (both gitignored except `.gitkeep`).
- The web studio will enforce explicit user consent both in the UI and inside the server-side generation handler, and tag synthetic outputs with WAV metadata and an optional audible chime.

---

## Contributing

This repository uses a two-stage fork-and-branch workflow. See [`Contribute.md`](Contribute.md) for full commands and details:

1. **First PR (`main`)**: Fork the repository, create a branch named after your GitHub username (`<your-username>`), push your initial changes to `origin`, and open a PR against `main` in `kkBansal1503/Voice-Cloning_TL`.
2. **Subsequent PRs (`<your-username>`)**: Once a mentor creates your personal `<your-username>` branch in `upstream`, fetch `upstream`, branch off `upstream/<your-username>`, and open all future PRs against `<your-username>` (never `main`).
