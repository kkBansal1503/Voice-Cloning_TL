# Audio Samples

Place your consented `.wav` recordings here (e.g., 5–10 seconds of clear speech) to inspect waveforms, FFT spectra, and Mel-spectrograms in Week 1.

**Responsible-use reminder:** Only record or analyze your own voice or audio from speakers who have given explicit permission.

## Example Usage (Week 1)

Analyze a single recording:

```bash
python -m src.audio_analysis samples/my_voice.wav
```

Compare two voices side-by-side (e.g., pitch and timbre):

```bash
python -m src.audio_analysis samples/my_voice.wav --compare samples/friend_voice.wav
```

Generated plots are saved under `outputs/` (ignored by Git).
