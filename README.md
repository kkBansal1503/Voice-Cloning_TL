# Voice Cloning & Speech Synthesis Studio

A Python-based voice cloning and speech synthesis project that explores audio analysis, audio preprocessing, and AI-powered speech generation using a pretrained XTTS-v2 model.

The project takes a reference voice recording, analyzes its audio characteristics, preprocesses the recording, and uses it as a speaker reference to generate speech from user-provided text.

## Project Overview

The project is divided into three main components:

1. **Audio Analysis:** Analyzes the characteristics of the input voice using time-domain and frequency-domain techniques.
2. **Audio Preprocessing:** Prepares the reference audio by converting it into a suitable format, reducing noise, trimming silence, and normalizing the signal.
3. **Voice Generation:** Uses the pretrained XTTS-v2 model to synthesize speech using the processed reference voice.

## Features Implemented

### 1. Audio Analysis

The project includes audio analysis techniques to understand the characteristics of a reference voice recording.

Implemented analysis techniques:

- Time-domain waveform visualization.
- Fast Fourier Transform (FFT) for frequency analysis.
- Short-Time Fourier Transform (STFT) for time-frequency analysis.
- Mel spectrogram visualization.

These visualizations help understand the structure and frequency characteristics of the input audio.

### 2. Audio Preprocessing

The reference audio is processed before being passed to the voice synthesis model.

Implemented preprocessing operations:

- Loading audio files.
- Converting audio to mono.
- Resampling audio to 24 kHz.
- Noise reduction.
- Trimming silent portions.
- Audio normalization.

The processed recording is saved separately so that the original recording remains unchanged.

### 3. Voice Cloning and Speech Synthesis

The project uses the pretrained **XTTS-v2** model from Coqui TTS.

The model uses a reference audio recording to condition speech generation.

Implemented functionality:

- Loading the pretrained XTTS-v2 model.
- Using processed reference audio as the speaker sample.
- Accepting text as input.
- Generating speech in the reference speaker's voice.
- Saving the generated speech as an audio file.

The generated output depends on the quality of the reference recording and the model's ability to reproduce the speaker's characteristics.

## Project Structure

```text
Voice-Cloning_TL/
│
├── Audio_Samples/
│   ├── my_voice.wav
│   └── processed_voice.wav
│
├── Outputs/
│   ├── waveform.png
│   ├── fft_spectrum.png
│   ├── stft_spectrogram.png
│   ├── mel_spectrogram.png
│   └── preprocessing_comparison.png
│
├── audio_analysier.py
├── audio_preprocessing.py
├── generate_voice.py
├── requirements.txt
├── .gitignore
└── README.md
```

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Librosa | Audio loading and analysis |
| NumPy | Numerical computations |
| Matplotlib | Audio visualization |
| SciPy | Signal processing |
| Noisereduce | Noise reduction |
| PyTorch | Deep learning framework |
| Coqui TTS | Text-to-speech implementation |
| XTTS-v2 | Pretrained voice cloning model |

## Installation and Setup

### Prerequisites

- Python 3.11 (recommended for the XTTS-v2 environment used in this project).
- Git.
- FFmpeg.
- A working internet connection for downloading the pretrained model.

### 1. Clone the repository

```bash
git clone <YOUR_REPOSITORY_URL>
cd Voice-Cloning_TL
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it on Windows:

```powershell
.venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

Make sure FFmpeg is installed and accessible through your system PATH.

## Running the Project

The project consists of separate Python modules for each stage.

### Audio Analysis

```bash
python audio_analysier.py
```

This module contains the audio analysis functionality and generates visual representations of the reference audio.

### Audio Preprocessing

```bash
python audio_preprocessing.py
```

This module contains the preprocessing functionality. The processed audio is saved separately from the original recording.

### Voice Generation

```bash
python generate_voice.py
```

The voice generation module loads XTTS-v2, uses the processed reference recording, and generates speech from the configured text input.

**Note:** The scripts can also be used through their implemented Python functions. The reference audio path and input text should be configured according to the implementation.

## Sample Outputs

The repository includes sample visualizations generated during audio analysis and preprocessing.

- Waveform visualization
- FFT frequency spectrum
- STFT spectrogram
- Mel spectrogram
- Original versus processed audio comparison

The `Audio_Samples` directory also contains an example reference recording and its corresponding processed output.

## Current Project Status

The following components have been implemented:

- [x] Audio loading and analysis.
- [x] Time-domain waveform visualization.
- [x] FFT-based frequency analysis.
- [x] STFT and Mel spectrogram generation.
- [x] Audio preprocessing.
- [x] Noise reduction and silence trimming.
- [x] Audio normalization and resampling.
- [x] Integration of pretrained XTTS-v2.
- [x] Reference-voice-based speech generation.

Further improvements can include refining voice similarity, improving generation quality, and integrating the existing modules into a user-friendly interface.

## Important Notes

- XTTS-v2 downloads pretrained model files when first initialized.
- Model inference can be computationally intensive, especially on a CPU.
- A clear reference recording generally helps improve generated speech quality.
- FFmpeg must be installed and accessible for the audio-processing dependencies.
- XTTS-v2 is subject to its own licensing terms. Refer to the [Coqui CPML license](https://coqui.ai/cpml) and applicable model terms before using it, especially for commercial applications.

## Acknowledgements

- [Coqui TTS](https://github.com/coqui-ai/TTS)
- [XTTS-v2](https://huggingface.co/coqui/XTTS-v2)
- [Librosa](https://librosa.org/)

---

**Voice Cloning & Speech Synthesis Studio**  
A project exploring digital audio processing, speaker-conditioned speech synthesis, and pretrained deep learning models.