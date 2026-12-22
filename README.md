# Voice-Cloning_TL

## Week 1 — Sound Waves, FFT & Spectrograms

### Objective

Build a strong foundation in digital audio processing and speech feature extraction for zero-shot voice cloning.

### Concepts Covered

- Sound waves, amplitude, frequency, phase, pitch and timbre
- Digital audio representation, sampling and quantization
- Nyquist theorem and aliasing
- Audio loading, resampling and normalization
- Discrete Fourier Transform (DFT) and Fast Fourier Transform (FFT)
- Frequency-domain analysis and spectral peak detection
- Spectral leakage and windowing
- Short-Time Fourier Transform (STFT)
- Spectrograms and Mel-spectrograms
- Mel-Frequency Cepstral Coefficients (MFCCs)
- Voice comparison and fundamental frequency estimation

### Repository Structure

```text
week1/
├── fundamentals/
│   ├── 01_sound_waves.py
│   ├── 02_quantization.py
│   ├── 02_sampling.py
│   ├── 03_fft_basics.py
│   ├── 03_fft_complex_signal.py
│   └── 03_spectral_leakage.py
├── experiments/
│   ├── 02_audio_processing.py
│   ├── 03_voice_fft.py
│   └── 05_voice_comparison.py
└── pipeline/
    ├── 02_audio_preprocessing.py
    └── 04_audio_features.py
```

### Technologies Used

- Python
- NumPy
- Librosa
- Matplotlib
- SciPy
- SoundFile
- FFmpeg for audio format conversion

### Installation

```bash
pip install -r requirements.txt
```

### Running the Audio Processing Pipeline

Place your WAV recording in `audio_samples/my_voice.wav`.

Run the following commands from the project root:

```bash
python week1/pipeline/02_audio_preprocessing.py
python week1/pipeline/04_audio_features.py
```

The pipeline generates:

- Preprocessed mono audio
- Audio waveform
- STFT spectrogram
- Log-Mel spectrogram
- MFCC visualization

### Voice Comparison

Place two recordings in the following locations:

```text
audio_samples/my_voice.wav
audio_samples/friend_voice.wav
```

Run:

```bash
python week1/experiments/05_voice_comparison.py
```

The experiment compares waveforms, Mel-spectrograms, pitch contours and median fundamental frequencies.

### Week 1 Milestone

- [x] Understand digital audio fundamentals
- [x] Implement FFT-based frequency analysis
- [x] Implement audio preprocessing
- [x] Generate Mel-spectrograms from WAV recordings
- [x] Compare two speakers using audio visualizations
- [x] Organize scripts into fundamentals, experiments and reusable pipeline components

### Privacy

Personal voice recordings and generated outputs are excluded from version control. Reference recordings should only be used with the speaker's consent.

### Next Steps

Integrate a pretrained zero-shot voice cloning model and generate synthesized speech using reference voice recordings.