# Voice-Cloning_TL
# Audio Analyzer, Sound Waves, FFT & Spectrograms
## What this script does
 
`audio_analyzer.py` takes one or two `.wav` files and, for each file, produces a 4-panel figure:
 
1. **Waveform**: amplitude vs time
2. **FFT magnitude spectrum**: which frequencies are present in the whole clip (0 to 4 kHz)
3. **Spectrogram (STFT)**: frequency vs time, intensity in dB
4. **Mel-spectrogram**: the same idea on the Mel scale (128 bands), the representation used by most modern TTS and voice-cloning models
 
When two files are given, it also saves a side-by-side **Mel-spectrogram comparison** with each speaker's estimated mean pitch (via `librosa.pyin`).
 
**Parameters used:** `n_fft = 2048`, `hop_length = 512`, `n_mels = 128`.
 
## Setup
 
```bash
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
```
 
## Usage
 
Run from inside the `week1_audio_analysis/` folder:
 
```bash
# for single file
python audio_analyzer.py samples/my_voice.wav
 
# for comparing two voices
python audio_analyzer.py samples/my_voice.wav samples/friend_voice.wav
```
 
Plots are saved to `outputs/` (change with `--out <folder>`).
 
## Project structure
 
```
week1_audio_analysis/
├── audio_analyzer.py
├── samples/
│   ├── my_voice.wav
│   └── friend_voice.wav
├── outputs/
│   ├── my_voice_analysis.png
│   ├── friend_voice_analysis.png
│   └── comparison_mel.png
└── README.md
```
 
## Results
 
Two recordings of the same short sentence: my voice (~4.3 s) and a friend's voice (~4.1 s).
 
### My voice
![My voice analysis](outputs/my_voice_analysis.png)
 
### Friend's voice
![Friend voice analysis](outputs/friend_voice_analysis.png)
 
### Side-by-side Mel-spectrogram comparison
![Mel comparison](outputs/comparison_mel.png)
 
## Observations
 
**Waveform (time domain)**
- Both clips show silence, then bursts of energy for each word, then silence again. Flat regions are pauses or background noise.
- My speech starts at about 0.95 s and runs continuously until about 3.5 s. My friend's starts at about 0.55 s and has clearer gaps between words (for example around 2.2 to 2.6 s).
- My recording is quieter (peak amplitude about 0.4) compared to my friend's (peak about 1.0, close to full scale), so loudness and microphone gain differ between the two recordings.
 
**FFT spectrum (frequency domain)**
- In both clips almost all the energy sits below about 1 kHz and decays quickly above it, which is typical for speech.
- My spectrum has one dominant peak at roughly 123 Hz followed by evenly spaced peaks (about 230, 345 and 460 Hz). These are the harmonics of the fundamental frequency.
- My friend's spectrum is more spread out, with peaks around 100 to 110 Hz and a strong peak near 430 Hz, so more of the energy sits in the upper harmonics and formant region.
- The whole-clip FFT shows *which* frequencies exist but not *when*, which is why the spectrogram is needed.
 
**Spectrogram and Mel-spectrogram (time-frequency)**
- Horizontal stripes at low frequencies (below about 1 kHz) are the harmonics of the voiced sounds (vowels). The curved, moving bands are formants changing as the mouth shape changes between sounds.
- Wide vertical bursts reaching high frequencies (4 to 12 kHz and above) are consonants such as "s", "t" and "k" (fricatives and plosives). For example, my friend's clip has a strong burst near 2.0 s.
- The Mel scale stretches the low-frequency region, so the harmonic structure and formant movement are much easier to see than on the linear-frequency spectrogram.
 
**Differences between the two voices**
- **Pitch:** the median fundamental frequency (F0) estimated with `librosa.pyin` is about
  123 Hz for my voice and about 92 Hz for my friend's, so my friend's voice is
  noticeably lower. The estimate was done on audio downsampled to 16 kHz with the search
  range limited to 75 to 300 Hz. An earlier run on the 48 kHz audio gave wrong values
  (around 60 to 70 Hz) because the analysis window was too short relative to the
  sampling rate, so `pyin` kept choosing the lowest allowed pitch. The first harmonic
  peak in my FFT (about 118 Hz) agrees with the `pyin` result.
- **Timbre:** the distribution of energy across harmonics and high frequencies differs between the speakers, which is what makes each voice sound distinct.
- **Recording quality:** my recording has a visible noise floor across the spectrogram (including a faint steady line near 2.5 kHz), while my friend's is much cleaner with a dark background. My friend's spectrogram also has a sharp cut-off near 12 kHz, probably from compression when the file was converted. This matters for voice cloning, because noisy reference audio can reduce cloning quality. Noise cleaning is planned for Week 3.
 
## Key takeaways
 
- The FFT tells you what frequencies are in a signal, and the STFT/spectrogram tells you when they occur.
- Window size trades time resolution against frequency resolution.
- The Mel-spectrogram is the input representation for the voice-cloning model used in Week 2.
- Recording quality (noise, level, compression) is clearly visible in the plots, and will affect cloning quality.
 
## Libraries
 
`numpy`, `matplotlib`, `librosa`, `soundfile`, `scipy`
