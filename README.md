# Voice Cloning and Speech Synthesis Studio

Tinkering Lab Winter Project 2026

## What this project does
You give it a short voice sample (5 to 10 seconds) and type some text.
The app reads that text aloud in a voice similar to the sample.
It also shows spectrograms of the original and generated audio side by side.

## Planned features
- [ ] Plot the waveform and Mel-spectrogram of a `.wav` file
- [ ] Clone a voice with Coqui XTTS-v2 on Google Colab
- [ ] Web app (Gradio) to record or upload a sample and type text
- [ ] Noise cleaning on the input audio
- [ ] Side-by-side spectrogram comparison
- [ ] Consent notice and watermark on generated audio

## Tech stack
Python, librosa, matplotlib, Coqui XTTS-v2, noisereduce, Gradio, Google Colab

## Roadmap
1. Sound waves, FFT and spectrograms
2. Voice cloning notebook
3. Web app and comparison view
4. Ethics, polish and demo video
