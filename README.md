# Voice-Cloning_TL

## About the Project
The goal of this project is to build a Python-based voice cloning system using transfer learning that can take a short reference audio clip of a speaker and synthesize speech from text in that voice.

## Basic Plan
Right now this is a rough plan and might change a bit as I start building:

- **Week 1:** Set up the Python environment and audio libraries, learn audio fundamentals, and build basic analysis tools for waveforms, FFT, STFT, and Mel-spectrograms.
- **Week 2:** Explore pretrained transfer-learning voice cloning models (such as XTTS-v2) and get a working end-to-end pipeline that clones a voice from a short sample clip.
- **Week 3:** Improve audio preprocessing and output quality, experiment with tuning parameters or multi-speaker samples, and build a simple interface (e.g., Streamlit/Gradio) to upload or record clips and generate speech.
- **Week 4:** Test across different voices and inputs, fix bugs, clean up the code and documentation, and prepare the final demo.

## Tools I Plan to Use
- Python
- PyTorch
- Librosa / SciPy / NumPy
- Coqui TTS (XTTS-v2) or similar pretrained voice cloning models
- Matplotlib / Streamlit or Gradio (for visualizations and UI)

---

## Week 1 Implementation

### Visual Results

**1. Speech-Like Multi-Vowel Reference (`data/sample_speech.wav` — Formants, Silence Trimming, STFT & 80-Band Log-Mel)**
![Week 1 Speech Analysis](outputs/week1_speech_analysis.png)

**2. Harmonic Calibration & Chirp Benchmark (`data/sample_tones.wav` — 440/880/1320 Hz Peaks + Linear vs. Mel Chirp)**
![Week 1 Tones Analysis](outputs/week1_tones_analysis.png)

### What Was Added (Week 1)
- `src/audio_io.py`: WAV read/write (`load_wav`, `save_wav`), mono conversion, linear resampling (`resample_linear`), peak normalization (`peak_normalize`), and RMS-based leading/trailing silence trimming (`trim_silence`).
- `src/spectral.py`: Hann-windowed FFT (`compute_fft`), Short-Time Fourier Transform (`compute_stft`), area-normalized HTK Mel filterbank (`build_mel_filterbank`), 80-band Log-Mel spectrogram (`compute_log_mel_spectrogram`), autocorrelation pitch estimation (`estimate_pitch_autocorr`), and audio diagnostics (`summarize_audio`).
- `src/synthetic_audio.py`: reproducible speech-like 3-syllable formant synthesizer (`/a/ → /i/ → /u/`) and harmonic+chirp calibration clip generator (`data/sample_speech.wav`, `data/sample_tones.wav`).
- `src/visualize.py`: renders crisp 2x2 audio spectral analysis dashboards (`outputs/week1_speech_analysis.png`, `outputs/week1_tones_analysis.png`).
- `src/week1_audio_demo.py`: CLI tool to analyze any `.wav` file or regenerate reference samples and visual dashboards.
- `tests/test_week1.py`: 5 unit tests verifying WAV roundtrip, resampling, silence trimming, exact FFT/pitch accuracy, STFT/Log-Mel shapes & ranges, and CLI export.

### Setup & How to Run (Week 1)
```bash
pip install -r requirements.txt

# Generate standard reference clips and visual dashboards
python3 src/week1_audio_demo.py --generate-samples --save-output outputs

# Analyze your own WAV recording and save a dashboard PNG
python3 src/week1_audio_demo.py --input path/to/voice.wav --trim-silence --save-output outputs/my_voice.png

# Run unit tests
python3 -m unittest discover -s tests -v
```

---

## Week 2 Implementation (Core MVP)

### Visual & Quantitative Verification

**Two-Speaker Cloning Benchmark — Low Voice (`121 Hz`) vs. High Voice (`242 Hz`)**
![Week 2 Voice Cloning Comparison](outputs/week2/week2_cloning_comparison.png)

| Speaker | Reference F0 | Cloned F0 | Pitch Error | Same-Speaker Cosine Sim | Cross-Speaker Cosine Sim |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Speaker A (`data/speaker_low.wav`)** | `121.5 Hz` | `121.2 Hz` | `0.3 Hz` | **`0.988`** | `0.826` |
| **Speaker B (`data/speaker_high.wav`)** | `242.3 Hz` | `242.3 Hz` | `0.0 Hz` | **`0.975`** | `0.899` |

### What Was Added (Week 2)
- `src/speaker_encoder.py` (`extract_speaker_profile`, `compute_speaker_similarity`): trims & normalizes any short reference clip, estimates frame-wise voiced median F0 and pitch range, computes the Long-Term Average Spectrum (LTAS), and produces a **160-dim L2-normalized Log-Mel speaker embedding** with cosine similarity scoring.
- `src/cloner.py` (`VoiceCloner`, `XTTSv2Backend`, `LocalVoiceTransferBackend`): end-to-end voice cloning pipeline with two pluggable backends:
  - **`xtts` (Pretrained Transfer Learning):** wraps Coqui **XTTS-v2** (`tts_models/multilingual/multi-dataset/xtts_v2`) with automatic `cuda`/`mps`/`cpu` device selection and reference-clip preprocessing (`pip install torch TTS`).
  - **`local` (Zero-GPU MVP / automatic fallback):** synthesizes target text using the reference speaker's extracted F0 contour, prosodic declination, and LTAS vocal-tract spectral envelope so the complete pipeline runs end-to-end on any CPU without heavy weights.
- `src/week2_clone_demo.py`: CLI tool for single-clip cloning (`--speaker`, `--text`, `--output`, `--backend auto|xtts|local`) and a reproducible 2-speaker benchmark (`--benchmark`) exporting WAV clips, `outputs/week2/week2_cloning_comparison.png`, and `outputs/week2/week2_metrics.json`.
- `tests/test_week2.py`: 4 new unit tests (**9 total** across Weeks 1 & 2) verifying speaker embedding separation, pitch/timbre transfer, same-speaker > cross-speaker cosine similarity, graceful XTTS-v2 dependency messaging, and CLI artifact export.

### How to Run (Week 2)
```bash
# Run the two-speaker cloning benchmark (works out-of-the-box on CPU)
python3 src/week2_clone_demo.py --benchmark --save-output outputs/week2

# Clone any reference WAV file (auto-uses XTTS-v2 if installed, else local MVP)
python3 src/week2_clone_demo.py --speaker data/speaker_low.wav --text "Hello from Tinkering Lab" --output outputs/week2/my_clone.wav

# Optional: enable pretrained Coqui XTTS-v2 neural voice cloning
pip install torch TTS
python3 src/week2_clone_demo.py --backend xtts --speaker path/to/reference.wav --text "Hello world" --output outputs/week2/xtts_clone.wav

# Run all Week 1 + Week 2 unit tests
python3 -m unittest discover -s tests -v
```
