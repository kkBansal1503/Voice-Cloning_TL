# Voice Cloning & Speech Synthesis Studio

Learning and building a voice cloning & speech synthesis pipeline step by step, starting with core digital audio DSP fundamentals before moving to zero-shot voice cloning (Week 2), a Gradio studio UI (Week 3), and responsible-AI safeguards & final polish (Week 4).

## Project Structure

```text
src/
  waveform_demo.py      # Load mono audio, compute stats, save waveform plot
  spectrogram_demo.py   # Compute & plot linear STFT spectrograms (dB)
  mel_demo.py           # Resample clips, compute Mel-spectrograms & compare voices
  compare_clone.py      # Prepare mono reference clips & compare reference vs. clone WAVs
  denoise.py            # Spectral-gating noise reduction & before/after Mel comparison
  app.py                # Local Gradio studio UI wrapping Weeks 1–3 DSP tools
tests/
  test_waveform_demo.py
  test_spectrogram_demo.py
  test_mel_demo.py
  test_compare_clone.py
  test_denoise.py
  test_app.py
samples/
  arctic_a0001.wav      # CMU ARCTIC reference clip (16 kHz mono, 3.88 s)
  my_voice.wav          # Matching personal voice sample (48 kHz stereo -> resampled to 16 kHz, 4.75 s)
notebooks/
  week2_xtts_mvp.ipynb  # Zero-shot XTTS-v2 Colab T4 GPU MVP notebook
outputs/                # Generated WAVs & PNG plots (gitignored)
```

Both sample clips speak the same sentence: *"Author of the danger trail, Philip Steels, etc."*

## Week 1 — Audio Fundamentals & Visualization (Done)

- **Step 1 — Waveform & Basic Audio Stats (`src/waveform_demo.py`):** preserves native sample rate (`sr=None`, `mono=True`), computes Nyquist limit, duration, peak, and RMS amplitude, and saves `outputs/waveform.png`.
- **Step 2 — Linear STFT Spectrogram (`src/spectrogram_demo.py`):** casts inputs to `float32`, validates parameters upfront, computes magnitude STFT in dB (`ref=np.max`), and saves `outputs/stft_linear.png` (plus optional `n_fft=512` vs. `4096` comparisons).
- **Step 3 — Mel-Spectrogram & Two-Voice Comparison (`src/mel_demo.py`):** resamples mismatched sample rates to a common `16,000 Hz`, computes 80-band power Mel-spectrograms in dB (`ref=np.max`), and saves `outputs/mel_arctic.png` and a shared-scale side-by-side comparison `outputs/mel_comparison.png` (`0–8000 Hz`, `-80` to `0 dB`).

## Week 2 & Week 3 (In Progress)

- **Week 2 — Zero-Shot Voice Cloning MVP (`notebooks/week2_xtts_mvp.ipynb`, `src/compare_clone.py`):** prepares mono `22,050 Hz` PCM-16 reference clips, runs XTTS-v2 (`coqui-tts`) on a Colab T4 GPU with 2 test prompts and RTF logging, and compares reference vs. cloned WAVs on a shared `16 kHz` Mel scale.
- **Week 3, Step 1 — Noise Reduction (`src/denoise.py`):** uses `noisereduce` spectral gating with automatic quiet-frame noise profiling (and non-stationary adaptive fallback when no quiet gaps exist), writes mono PCM-16 WAVs, reports RMS change in dB, and plots before/after Mel-spectrograms.
- **Week 3, Step 2 — Local Gradio Studio UI (`src/app.py`):** 3-tab browser studio (Denoise & Prepare Reference, Compare Two Voices, Inspect Single Clip) reusing all existing `src/` functions at `http://127.0.0.1:7860`, with a responsible-AI notice banner and per-run folders under `outputs/studio/`.

## Quickstart

Run locally from the repository root using the project virtual environment (`.venv`):

```bash
# Step 1: Waveform & stats
.venv/bin/python -m src.waveform_demo

# Step 2: Linear STFT spectrogram
.venv/bin/python -m src.spectrogram_demo

# Step 3: Mel-spectrogram & side-by-side voice comparison
.venv/bin/python -m src.mel_demo

# Compare reference vs. cloned WAV (after downloading from Colab)
.venv/bin/python -m src.compare_clone --ref samples/my_voice.wav --clone outputs/clone_my_voice_same.wav --out outputs/mel_clone_comparison.png

# Denoise a recording & generate before/after Mel comparison
.venv/bin/python -m src.denoise --in samples/my_voice.wav --out outputs/my_voice_denoised.wav --plot outputs/mel_denoise_comparison.png

# Launch the local Gradio studio UI at http://127.0.0.1:7860
.venv/bin/python -m src.app

# Run all unit tests (41 tests)
.venv/bin/python -m unittest discover -s tests -v
```

Generated plots are saved under `outputs/` (ignored by git).

## Roadmap

- **Week 1:** Sound waves, sampling rate, FFT/STFT, Mel-spectrograms, and voice comparison ✅
- **Week 2:** Zero-shot voice cloning MVP on Google Colab (T4 GPU) — code merged; Colab run logs pending
- **Week 3:** `noisereduce` module ✅ + Gradio studio UI ✅ (ready for PR)
- **Week 4:** Responsible AI notice/watermark, polish, documentation, and demo video

## Notes & Progress

See [PROGRESS.md](PROGRESS.md) for milestone tracking and [NOTES.md](NOTES.md) for environment details, issues hit, and key learnings. See [Contribute.md](Contribute.md) for the fork-and-branch PR workflow.
