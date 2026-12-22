# Voice Cloning & Speech Synthesis Studio (Manish95230)

IIT Roorkee Tinkering Lab, Winter Projects 2026. Mentor: Krishan Kant Bansal.

Goal: build a "studio" that takes a short recording of my voice and can speak
any text in that voice, with consent checks and a watermark.

## Plan (4 weeks)

| Week | What | Status |
|------|------|--------|
| 1 | Audio basics (DSP): waveform, FFT, Mel spectrogram, pitch, preprocessing, comparing two speakers | Done |
| 2 | Zero-shot voice cloning (XTTS-v2 / Chatterbox, on a Google Colab GPU) | Next |
| 3 | Gradio "studio" UI: upload, type text, hear the cloned voice | |
| 4 | Consent check, audio watermark, tests, demo video | |

## Setup

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install numpy librosa soundfile matplotlib
```

Put your recordings in the `data/` folder (e.g. `data/my_voice.wav`).
`data/` and all audio files are in `.gitignore`: a recording of my voice is
never pushed to the public repo.

## Week 1 scripts

Every script takes the file path on the command line. `--help` shows all options.

| Script | What it does | Example |
|--------|--------------|---------|
| `analyze_audio.py` | Waveform, FFT spectrum, Mel spectrogram | `python analyze_audio.py data/my_voice.wav` |
| `preprocess.py` | Trims silence at start/end, normalizes volume, saves `_clean.wav` | `python preprocess.py data/my_voice.wav` |
| `pitch.py` | Pitch (F0) with pYIN, plus its histogram | `python pitch.py data/my_voice_clean.wav` |
| `compare_speakers.py` | Two speakers side by side: waveform, mel, pitch, average spectrum | `python compare_speakers.py data/my_voice_clean.wav data/friend_clean.wav --names Manish Friend` |

Order: run `preprocess.py` first, then the other scripts on the `_clean.wav` file.

## Week 1 results (my voice vs a friend's)

|                        | Manish  | Friend  |
|------------------------|---------|---------|
| Median pitch (Hz)      | 130     | 139     |
| Pitch range 5-95% (Hz) | 115-162 | 115-237 |
| Spectral centroid (Hz) | 1187    | 2623    |

Our pitch is almost the same, yet the voices sound different. The difference
is timbre: my friend's voice has much more energy above 1 kHz (twice the
spectral centroid). The two recordings were made on different devices,
which also changes the spectrum, so part of that gap may come from the mic.

## What I learned in Week 1

- **Sample rate**: how many numbers per second. librosa loads at 22050 Hz by
  default; nothing above half of that (11025 Hz, the Nyquist frequency) can be
  captured.
- **FFT**: splits a time signal into frequencies. A voice spectrum has a peak
  at the pitch (F0) and smaller peaks at its multiples (harmonics). The
  loudest peak is often the 2nd harmonic, not F0 (130 Hz pitch, 246 Hz peak
  in my recording).
- **Mel spectrogram**: frequencies over time, on an ear-like scale (more detail
  at the low end). Voice cloning models take this as input.
- **Pitch (F0)**: how "high" a voice is. Typically ~85-180 Hz for men,
  ~165-255 Hz for women.
- **Timbre**: why two people sound different even at the same pitch. The
  heights of the harmonics in the average spectrum and the spectral centroid
  show this difference.
