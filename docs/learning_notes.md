# Learning Notes — Voice Cloning & Speech Synthesis Studio

Running log of tools used, exact environment versions, what broke, and what I learned.

---

## Week 1 — Sound Waves, FFT, Spectrograms & Early Smoke Test

### Tools Used (Push 1)
- Python 3.11 local virtual environment (`.venv`) — avoids Python 3.13 wheel friction on Windows.
- `numpy`, `scipy`, `librosa`, `soundfile`, `matplotlib` (lightweight local DSP stack).
- `src/voice_studio/` package layout (`audio_io.py`, `dsp.py`) + CLI scripts.

### Audio DSP Concepts Learned (Push 1)
- **Sampling rate & Nyquist theorem:** Audio sampled at `sr` Hz (24,000 Hz here, matching XTTS-v2 output) captures frequencies up to `sr / 2` (12,000 Hz). Anything above Nyquist aliases back as distortion.
- **Waveform (time domain):** Shows amplitude over time — great for silence, clipping, and loudness (`peak dBFS`, `RMS`, `crest factor`), blind to exact pitch/harmonics.
- **FFT (frequency domain):** `rfft` decomposes a real signal into non-negative frequency bins `[0, Nyquist]`, revealing dominant frequencies (440 Hz and 880 Hz in `synth_test.wav`) while losing *when* they occurred.
- **Hann windowing:** Tapering clip edges to zero before computing the FFT reduces artificial side-lobes (spectral leakage).

### Pre-Push 2 Checks (to fill in before / during Week 1, Push 2)
- **HF ZeroGPU eligibility:** *(personal account, verified email, age > 30 days?)* — `TBD`
- **Colab Python version (`!python --version`):** `TBD`
- **Colab GPU model:** `TBD`
- **Exact passing package versions (`coqui-tts[codec]` smoke test):**
  - `python`: `TBD`
  - `coqui-tts`: `TBD`
  - `torch`: `TBD`
  - `torchaudio`: `TBD`
  - `torchcodec`: `TBD`
  - `transformers`: `TBD`
  - `numpy`: `TBD`
  - `librosa`: `TBD`
- **XTTS-v2 load time & peak VRAM:** `TBD`

### What Broke & Fixes
- *(Log any install/runtime issues as they happen.)*
