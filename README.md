# Voice-Cloning_TL

## Goal

Build an end-to-end **Voice Cloning & Speech Synthesis Studio** combining Digital Signal Processing (DSP) and open-source generative AI: given a 5–10 second consented voice sample and custom text, synthesize natural speech that preserves the speaker's vocal characteristics, compare waveforms and Mel-spectrograms side by side, and include responsible-AI safeguards. Everything below describes the project scope and weekly progress on my personal branch.

## Planned Roadmap

1. **Week 1 — Sound Waves, FFT & Mel-Spectrograms (Learn):** Understand how digital audio works (sampling rate, amplitude, frequency, pitch, timbre, FFT, and Mel-spectrograms) using Python, `librosa`, and `matplotlib`, and build a `.wav` audio analyzer.
2. **Week 2 — Zero-Shot Voice Cloning MVP (Google Colab):** Set up an open-source zero-shot voice-cloning model (Coqui XTTS-v2 or MyShell OpenVoice) on a Google Colab GPU to synthesize speech from a 5–10 second consented reference clip and custom text.
3. **Week 3 — Interactive Studio UI & Audio Comparison:** Wrap the pipeline in a Gradio or Streamlit web studio where users can record or upload a reference sample, toggle `noisereduce` cleanup, generate speech, and view original vs. generated waveforms and Mel-spectrograms side by side.
4. **Week 4 — Responsible Use, Polish & Demo:** Add a clear consent notice and AI-generated labeling/watermarking, finalize setup and reproduction documentation, and record a 2-minute demo video.

## Planned Deliverables

- [x] Audio analyzer script (waveform + Mel-spectrogram plots)
- [x] Interactive voice-cloning Gradio/Streamlit web studio
- [ ] GitHub repo + 2-minute demo video (with sample outputs)

## Learning Resources

- Valerio Velardo, *The Sound of AI* — Audio Signal Processing for Machine Learning
- [Librosa Tutorials](https://librosa.org/doc/latest/auto_tutorials/)
- 3Blue1Brown — *But What Is the Fourier Transform?*
- [MyShell OpenVoice](https://github.com/myshell-ai/OpenVoice) · [Coqui XTTS Documentation](https://coqui-tts.readthedocs.io/en/latest/models/xtts.html) · [Gradio Quickstart](https://gradio.app/guides/quickstart)

## Setup & Week 1 Demo

Create a virtual environment, install the dependencies, and run the Week 1 scripts:

```bash
python3.12 -m venv .venv
source .venv/bin/activate

# If you have an NVIDIA RTX 50-series GPU, install CUDA 12.8 PyTorch first:
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128

pip install -r requirements.txt

# 1. Pure sine wave + FFT demo
python src/sine_fft_demo.py --freq 440 --out outputs/sine_fft_440.png

# 2. Generate a synthetic WAV sample and plot waveform + Mel-spectrogram
python src/audio_analyzer.py --generate-sample outputs/sample.wav --out outputs/sample_analysis.png

# 3. Analyze any local .wav recording
python src/audio_analyzer.py path/to/clip.wav --out outputs/analysis.png

# 4. Compare two local .wav recordings side by side
python src/audio_analyzer.py --compare data/private/voice_a.wav data/private/voice_b.wav \
  --label-a "Speaker A" --label-b "Speaker B" --out outputs/comparison.png
```

## Week 3 Interactive Studio

Launch the Gradio web studio (reuses `src/audio_analyzer.py` for matched waveform and Mel-spectrogram comparisons, `noisereduce` for optional input cleanup, and Coqui XTTS-v2 for zero-shot synthesis):

```bash
python src/studio_app.py
```

Open `http://127.0.0.1:7860` in your browser, upload or record a 5–10 second consented voice clip, enter text, optionally enable noise cleanup, and click **Generate Cloned Speech**.

Run the automated checks:

```bash
pytest -v tests/test_studio_pipeline.py
```

### Model & License Note

- Uses **Coqui XTTS-v2** (`tts_models/multilingual/multi-dataset/xtts_v2`) via the maintained `coqui-tts` package.
- XTTS-v2 weights are licensed under the **Coqui Public Model License (CPML)** for non-commercial use. Always clone only your own voice or a voice you have explicit permission to use.
- Verified locally on Python 3.12 with an NVIDIA GeForce RTX 5050 Laptop GPU (8 GB VRAM, CUDA 12.8).
