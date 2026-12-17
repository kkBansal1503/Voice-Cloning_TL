# Week 1 — Sound, FFT and Mel-spectrograms

## What this does
`analyze.py` loads a speech clip and shows it four ways:

| Plot | What it shows |
| :--- | :--- |
| Waveform | Air-pressure amplitude over time, sampled 16,000 times a second |
| FFT spectrum | How much energy the whole clip has at each frequency |
| Mel-spectrogram | Short FFTs (64 ms windows, 16 ms apart) over time, grouped into 80 bands spaced the way human hearing spaces pitch |
| Pitch (F0) | The fundamental frequency of the voice per frame, found with pYIN |

`compare` puts several speakers saying the same sentence side by side, with their pitch drawn on the spectrogram and a pitch histogram.

## Run
```bash
pip install -r requirements.txt
python week1/analyze.py single path/to/arctic_a0001.wav --out figures
python week1/analyze.py compare clb.wav slt.wav bdl.wav rms.wav --labels clb slt bdl rms --out figures
```

## Data
CMU ARCTIC (http://festvox.org/cmu_arctic/), speakers clb, slt (female) and bdl, rms (male). Audio is not stored in this repo. Download a speaker archive and point the script at its `wav/` files.

## First result: sentence `arctic_a0001`
"Author of the danger trail, Philip Steels, etc."

![Four speakers compared](../figures/compare_speakers.png)

| Speaker | Length (s) | Median F0 (Hz) | F0 range, 5–95% (Hz) | Voiced frames | Spectral centroid (Hz) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| clb (F) | 3.69 | 178.8 | 77.5 | 0.74 | 1130 |
| slt (F) | 3.35 | 193.8 | 73.7 | 0.73 | 1351 |
| bdl (M) | 3.24 | 132.8 | 60.6 | 0.55 | 1517 |
| rms (M) | 3.00 | 88.9 | 35.8 | 0.54 | 1095 |

What the plots show:
- **Pitch separates the voices most clearly.** rms speaks lowest (~89 Hz), bdl around 133 Hz, the two female voices around 180–195 Hz.
- **Harmonics.** The horizontal stripes in each voiced section are multiples of F0. Lower voices have stripes packed closer together.
- **Timbre is more than pitch.** bdl has a higher spectral centroid than rms, and slt higher than clb, so their energy sits higher even at similar pitch. A voice-cloning model has to capture this, not just F0.
- The male clips show fewer voiced frames (0.54–0.55 vs 0.73–0.74). This is one sentence only. It may be the speakers or pYIN missing low-pitched frames; not yet checked.

## Dataset credit
CMU ARCTIC databases, Carnegie Mellon University, Language Technologies Institute (John Kominek and Alan W Black). Used under its licence: free for any use, copyright notice retained.
