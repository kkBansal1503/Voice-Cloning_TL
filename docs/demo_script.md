# 2-Minute Demo Video Script

Record your screen while walking through these 5 quick segments (~2 minutes total). Stick to your own voice or explicitly consented audio for the demo.

## 0:00–0:20 — Intro & Goal
- Show the GitHub repository and `README.md`.
- Explain the goal: take a **5–10 second consented voice sample**, analyze it with Digital Signal Processing (DSP), clone speech using **Coqui XTTS-v2**, and wrap everything in a **Gradio Studio UI** with visual comparisons and responsible-AI safeguards.

## 0:20–0:50 — Week 1: Waveforms, FFT & Mel-Spectrograms
- Run `python -m src.audio_analysis samples/my_voice.wav --compare samples/second_voice.wav` (or show a generated comparison image from `outputs/`).
- Point out the 3 panels: **Waveform** (amplitude over time), **FFT Spectrum** (fundamental pitch & harmonic peaks), and **Mel-Spectrogram** (energy across frequencies over time).

## 0:50–1:20 — Week 2: Zero-Shot Cloning on Google Colab (XTTS-v2)
- Open `notebooks/week2_voice_cloning_mvp.ipynb` showing the **Tesla T4 GPU** run (`7.42s` synthesis time on a `~7.5s` reference clip) and the rendered **Mel-spectrogram comparison plot**.
- Briefly share your real evaluation takeaways:
  - `1.31s` clip rejected by validation.
  - Child voice mapped older (~25–30 yr old woman) due to adult training-data bias.
  - Short expressive broadcast clip sounded flatter/sharper.
  - `~7.5s` calm adult clip gave noticeably closer voice similarity.

## 1:20–1:45 — Week 3: Interactive Gradio Studio & `noisereduce`
- Launch `python app.py` and show the web UI (upload/microphone input, text box, language dropdown, noise-reduction toggle & strength slider).
- Click **Preview / Clean Reference** on a noisy clip to show the **Original Reference (Preserved)** vs. **Denoised Reference** audio players and side-by-side Waveform / FFT / Mel-Spectrogram comparison.

## 1:45–2:00 — Week 4: Responsible AI & Wrap-Up
- Show that clicking **Generate Cloned Speech** without checking the **consent confirmation** box is blocked with an error message.
- Mention the optional **audible intro watermark chime** and automatic `.disclosure.json` sidecar file — and honestly note that disclosure metadata/chimes can be stripped and do not guarantee misuse prevention.
- Finish with the passing `pytest` summary and repo link.
