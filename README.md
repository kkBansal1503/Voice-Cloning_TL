# Voice-Cloning_TL

## Zero-Shot Voice Cloning using XTTS-v2

### Overview
This project implements zero-shot voice cloning using the
pretrained XTTS-v2 model. It generates speech using a short
reference audio without additional speaker-specific training.

### Features
- Zero-shot voice cloning
- GPU-accelerated inference using CUDA
- Text-to-speech generation with reference audio
- CPU fallback support

### Tested Environment
- Python 3.11
- NVIDIA GeForce RTX 4050 Laptop GPU (6 GB)
- PyTorch 2.8.0 with CUDA 12.6
- Coqui TTS 0.28.0
- Transformers 4.57.6

### Installation

```bash
python -m pip install -r requirements.txt
```

### Usage

1. Create a dataset folder in the project root.
2. Place an authorized reference recording as dataset/reference.wav.
3. Create an outputs folder in the project root.
4. Modify the input text in zero_shot/voice_clone.py.
5. Run:

```bash
python zero_shot/voice_clone.py
```

The generated speech is saved to outputs/cloned_voice.wav.

### Initial Results
Zero-shot voice cloning was successfully executed using
an 11.26-second reference audio recording.

Objective speaker similarity and speech quality evaluation
are planned for subsequent experiments.

### Responsible Use
Use only your own voice or recordings from speakers who
have explicitly consented to voice cloning.

## Extended Audio Analysis and Evaluation

### New Features

- Interactive multi-reference voice cloning
- English and Hindi speech generation
- Inference time and Real-Time Factor measurement
- Automated CSV experiment logging
- ECAPA-TDNN speaker embedding extraction
- Cosine similarity evaluation
- Waveform visualization
- FFT frequency spectrum analysis
- STFT and Mel-spectrogram visualization
- Side-by-side original and cloned audio comparison
- Silence trimming, noise reduction and normalization

### Usage

Run the interactive voice cloning program:

```bash
python zero_shot/multispeaker.py
```

Generate audio analysis plots:

```bash
python audio_analysis/analyzer.py
```

Compare original and cloned recordings:

```bash
python audio_analysis/comparison.py
```

Preprocess the reference audio:

```bash
python audio_analysis/preprocessing.py
```

Evaluate speaker similarity:

```bash
python zero_shot/evaluation.py
```

### Preliminary Experimental Results

- Observed Real-Time Factor: 0.595
- Generated audio duration: 8.16 seconds
- Inference time: 4.85 seconds
- Cleaned reference cosine similarity: 0.6683

These are preliminary single-speaker results.
Controlled repeated experiments are required to
establish the effectiveness of audio preprocessing.

### Future Work

- Interactive Gradio voice cloning studio
- Real-time spectrogram comparison
- Consent mechanism and synthetic audio disclosure
- Final testing and demonstration
