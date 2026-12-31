# Voice-Cloning_TL
# Voice Cloning MVP with XTTS-v2

## What this notebook does

`week2_voice_cloning_xtts.ipynb` clones a voice from a short reference clip using **Coqui XTTS-v2**, a zero-shot multilingual text-to-speech model, and generates speech for any text in that voice. Each generated clip is then compared with its reference using the tools from Week 1.

1. **Voice cloning:** reference `.wav` + text in, cloned speech out (24 kHz, mono)
2. **Experiments:** reference length, reference noise and text type
3. **Analysis:** Mel-spectrograms, pitch contour (`librosa.pyin`) and the average spectrum while speaking, for the reference vs the generated clip
4. **Results table:** every run is logged to `results.csv`

XTTS-v2 clones a voice from roughly a 6-second clip and supports 17 languages. All runs here used English and a free Colab **T4 GPU**.

## Setup (Google Colab)

1. Open `week2_voice_cloning_xtts.ipynb` in Google Colab.
2. Select **Runtime → Change runtime type → T4 GPU**.
3. Install the maintained fork of the library, then **restart the session** before importing:
   ```python
   !pip install -q coqui-tts
   ```
4. Upload the reference clips (`ref_mine.wav`, `ref_friend.wav`) with `files.upload()`.
5. Run the remaining cells from top to bottom. The first run downloads the model (about 2 GB).

## Usage

```python
import os, torch
os.environ["COQUI_TOS_AGREED"] = "1"
from TTS.api import TTS

device = "cuda" if torch.cuda.is_available() else "cpu"
tts = TTS("tts_models/multilingual/multi-dataset/xtts_v2").to(device)

tts.tts_to_file(
    text="Digital signal processing turns sound into numbers, and numbers back into sound.",
    speaker_wav="ref_mine_10s.wav",
    language="en",
    file_path="out_mine.wav",
)
```

## Project structure

```
week2_voice_cloning/
├── week2_voice_cloning_xtts.ipynb
├── exp/                      (reference clips and generated audio for every run)
├── figures/                  (reference vs generated comparisons)
├── results.csv
└── README.md
```

## Experiments

Each experiment changes one factor and keeps the rest fixed. Unless stated otherwise, the test sentence was *"Digital signal processing turns sound into numbers, and numbers back into sound."* and the reference was my own voice (the 10 s clip, median pitch about 105 Hz). Each variant was generated **once**.

| Experiment | What was varied |
|---|---|
| E1: Reference length | The same reference cut to 3 s, 6 s and 10 s |
| E2: Reference noise | A clean 10 s clip vs the same clip with white noise added at 20, 10 and 5 dB SNR |
| E3: Text type | Short sentence, question, numbers, tongue twister and a long paragraph, all with the clean 10 s reference |

## How the comparison works

Both clips are resampled to 24 kHz, then:

- **Median pitch:** `librosa.pyin` on audio downsampled to 16 kHz, search range 75 to 300 Hz (the same fix as in Week 1).
- **Average spectrum:** mean Mel spectrum, in dB, over the frames where the speaker is talking (silence is ignored).
- **Spectral correlation:** correlation between the two average-spectrum curves. Closer to 1 means a more similar spectral *shape*. It ignores overall level and says nothing about timing or intelligibility, so it is a rough measure and not a speaker-verification score.

## Results

| Experiment | Variant | Output length (s) | Generation time (s) | Pitch ref (Hz) | Pitch generated (Hz) | Pitch diff (Hz) | Spectral correlation |
|---|---|---|---|---|---|---|---|
| E1 reference length | 3 s | 7.1 | 3.4 | 108.5 | 109.2 | 0.6 | 0.954 |
| E1 reference length | 6 s | 6.8 | 3.2 | 106.1 | 107.9 | 1.9 | 0.956 |
| E1 reference length | 10 s | 6.8 | 3.5 | 105.5 | 109.2 | 3.7 | 0.965 |
| E2 noise | clean | 6.4 | 3.4 | 105.5 | 109.8 | 4.4 | 0.963 |
| E2 noise | 20 dB SNR | 9.2 | 5.1 | 105.5 | 102.5 | 3.0 | 0.971 |
| E2 noise | 10 dB SNR | **27.5** | 13.9 | 105.5 | 93.9 | 11.5 | 0.937 |
| E2 noise | 5 dB SNR | **27.5** | 13.7 | 106.1 | 93.9 | 12.1 | 0.934 |
| E3 text | short | 2.1 | 1.4 | 105.5 | 109.2 | 3.7 | 0.925 |
| E3 text | question | 5.9 | 2.8 | 105.5 | 106.1 | 0.6 | 0.974 |
| E3 text | numbers | 5.9 | 2.9 | 105.5 | 108.5 | 3.1 | 0.967 |
| E3 text | tongue twister | 3.4 | 1.6 | 105.5 | 117.0 | 11.6 | 0.932 |
| E3 text | long paragraph | 24.8 | 12.6 | 105.5 | 107.3 | 1.8 | 0.974 |

### Reference vs generated (my voice, 6 s variant)
![Reference vs generated](figures/mine_ref_vs_gen.png)

### Clean 10 s reference
![Clean reference](figures/E2_noise_clean.png)

### 3 s reference
![3 s reference](figures/E1_reflen_3s.png)

### 5 dB SNR reference
![5 dB noise](figures/E2_noise_snr5dB.png)

## Observations

**The clone matches the speaker's pitch and spectral shape.** With a clean reference, the generated clips have a median pitch within about 4 Hz of the reference (105 to 110 Hz) and a spectral correlation of 0.95 to 0.97. In the Mel-spectrograms the harmonic stripes sit at the same heights as in the reference, and the pitch contours overlap. The average-spectrum curves have nearly the same shape, but the generated one sits roughly 10 dB higher. That is a level difference (the model output is louder), not a timbre difference, and the correlation metric ignores it.

**Reference length (E1): even 3 seconds was enough.** The pitch error stayed below 4 Hz for all three lengths, and the spectral correlation rose only slightly with length (0.954, 0.956, 0.965). Each variant was generated once and XTTS uses random sampling, so differences this small are within run-to-run variation and should not be read as a trend. The 3 s output ends with a short fade and a faint artifact near 6.5 s (see the 3 s figure), which is a visible sign of a weaker reference.

**Reference noise (E2) was the biggest effect, and the metrics hid it.** At 20 dB SNR the output was still normal in pitch and correlation (0.971), though it was longer than the clean one (9.2 s vs 6.4 s). At **10 dB and 5 dB SNR the generation broke down**: the sentence takes about 6 s to say, but the outputs were 27.5 s long and took four times as long to generate. The 5 dB spectrogram shows what happened: speech for the first 5 s or so, then a steady drone with perfectly constant harmonics and a pitch locked at about 94 Hz for the remaining 22 s. The model apparently failed to stop and generated a sustained tone instead of more speech. The 10 dB run has the same length, generation time and pitch value, so it very likely failed in the same way (its spectrogram was not inspected). Two lessons follow:

- The **median pitch and spectral correlation for these runs are misleading.** The 94 Hz pitch is the pitch of the drone, and the correlation of 0.93 is still high because the metric looks only at average spectral shape. Output duration and the spectrogram exposed the failure, and the numbers alone did not.
- Noise in the reference clip can break the cloning completely, which is the reason for adding **noise cleaning on the input in Week 3**.

**Text type (E3).** Generation time scaled with output length (about 0.5 s of compute per second of audio on the T4). The question, numbers and long paragraph kept the pitch within 3 Hz of the reference with correlation of 0.967 to 0.974. The tongue twister drifted the most in pitch (117 Hz, 11.6 Hz above the reference), and the very short sentence had the lowest correlation (0.925), probably because it has little speech to average over. These are signal measures only, so they cannot tell whether the words were pronounced correctly.

## Limitations and ethics

- XTTS-v2 is licensed for non-commercial use only.
- Only my own voice (and a friend's, with permission) was used. A voice should never be cloned without the speaker's consent.
- Cloned speech can be misused for impersonation and fraud. A consent notice and an audio watermark or metadata tag are planned for Week 4.
- XTTS-v2 outputs 24 kHz audio, so its bandwidth is limited to 12 kHz (Nyquist). This covers the frequencies that matter for speech but not the full 20 kHz hearing range, so a clone can sound slightly less bright than a full-band recording.
- Each variant was generated once, with no repeats, and the similarity measures are simple signal statistics. Conclusions are indicative, not statistically tested.

## Key takeaways

- A zero-shot model can clone a voice from a few seconds of speech with no training on that speaker, and a 3 s clip already preserved pitch and spectral shape.
- The cleanliness of the reference matters far more than its length: noise at 10 dB SNR or worse made the model run on for about 27 s with a sustained tone.
- Summary metrics can look fine while the output is broken, so check output duration and the spectrogram as well.
- The Week 1 tools (Mel-spectrograms, `pyin` pitch) are reusable for measuring a clone against its reference.

## Libraries

`coqui-tts`, `torch`, `librosa`, `soundfile`, `numpy`, `pandas`, `matplotlib`
