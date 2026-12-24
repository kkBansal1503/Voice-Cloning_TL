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
