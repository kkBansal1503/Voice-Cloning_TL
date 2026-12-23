
# System Architecture

## 1. Project Overview

Voice Cloning & Speech Synthesis Studio is an AI-powered application that generates speech using the voice characteristics of an authorized reference speaker.

The application accepts:
- A short reference voice recording.
- Text that the user wants to synthesize.

It processes these inputs through a pretrained voice cloning model and generates speech resembling the reference speaker.

## 2. High-Level Architecture

```text
                 USER
                   |
                   v
          GRADIO WEB INTERFACE
                   |
          +--------+--------+
          |                 |
          v                 v
    Reference Audio     Text Input
          |                 |
          v                 |
    AUDIO PROCESSING        |
    - Load audio            |
    - Validate format       |
    - Resample              |
    - Convert to mono       |
          |                 |
          +--------+--------+
                   |
                   v
          VOICE CLONING ENGINE
          - Speaker conditioning
          - Text processing
          - Speech synthesis
                   |
                   v
            GENERATED AUDIO
                   |
          +--------+--------+
          |                 |
          v                 v
     AUDIO OUTPUT      VISUALIZATION
     - Playback        - Waveform
     - Download        - Mel-spectrogram
                       - Comparison
```

*This represents the planned architecture. Implementation details may evolve during development.*

## 3. Main Components

### 3.1 User Interface

Technology: Gradio

Responsibilities:
- Accept reference audio uploads or recordings.
- Accept text input.
- Provide a generation control.
- Display generated audio.
- Allow audio playback and download.
- Display audio visualizations.

### 3.2 Audio Processing Module

Technology: Librosa, NumPy, SoundFile

Responsibilities:
- Load audio recordings.
- Validate audio format and duration.
- Convert stereo audio to mono when required.
- Handle sample-rate conversion.
- Extract audio characteristics.
- Generate waveform and Mel-spectrogram visualizations.

### 3.3 Voice Cloning Engine

Technology: PyTorch and a pretrained voice cloning model.

Responsibilities:
- Process reference speaker audio.
- Extract speaker characteristics.
- Condition speech synthesis on the reference speaker.
- Generate speech from user-provided text.

The exact pretrained model will be selected after evaluating compatibility, quality, runtime requirements and licensing.

### 3.4 Visualization Module

Technology: Librosa and Matplotlib

Responsibilities:
- Plot reference audio waveforms.
- Generate Mel-spectrograms.
- Visualize generated audio.
- Display reference and generated audio characteristics.

### 3.5 Responsible AI Module

Responsibilities:
- Require confirmation of authorization to use the reference voice.
- Display an AI-generated speech disclosure.
- Encourage safe and consent-based usage.
- Avoid storing private recordings unnecessarily.

## 4. Audio Processing Workflow

1. Receive reference audio.
2. Validate the recording.
3. Load and preprocess the audio.
4. Analyze audio characteristics.
5. Pass the reference audio and input text to the voice cloning engine.
6. Generate speech.
7. Save or return the generated audio.
8. Visualize and compare reference and generated audio.

## 5. Proposed Repository Structure

```text
Voice-Cloning_TL/
├── src/
│   ├── audio/
│   ├── model/
│   └── ui/
├── tests/
├── docs/
├── notebooks/
├── assets/
├── outputs/
├── README.md
├── Contribute.md
├── requirements.txt
└── .gitignore
```

## 6. Design Considerations

- Keep audio processing separate from model inference.
- Keep the user interface independent of the underlying model.
- Use reusable and testable Python modules.
- Avoid committing model weights and private recordings.
- Document model limitations and licensing.
- Prioritize consent and transparency.

## 7. Current Implementation Status

The repository structure and Python environment have been established.

The audio processing pipeline, pretrained model integration, user interface and visualization components are planned for subsequent development milestones.

## Implemented Components

### 1. Audio Loading

Location: `src/audio/loader.py`

Implemented using Librosa.

Responsibilities:
- Load WAV, MP3 and FLAC audio files.
- Preserve original sample rate.
- Preserve mono or multichannel audio.
- Extract waveform and audio metadata.
- Handle missing, unsupported and unreadable files.

### 2. Audio Validation

Location: `src/audio/validator.py`

Responsibilities:
- Validate file existence and supported extensions.
- Validate duration configuration.
- Check loaded audio metadata.
- Enforce configurable duration limits.

Default duration range: 1–30 seconds.

### 3. Audio Preprocessing

Location: `src/audio/preprocessing.py`

Responsibilities:
- Convert multichannel audio to mono.
- Resample audio to a target sample rate.
- Normalize waveform peak amplitude.
- Reject silent audio during normalization.

Default target sample rate: 22,050 Hz.

## Audio Processing Workflow

The current processing workflow is:

1. Receive an audio file.
2. Validate its path and extension.
3. Load the audio using Librosa.
4. Validate the loaded audio metadata and duration.
5. Convert audio to mono when required.
6. Resample to the desired sample rate.
7. Normalize the waveform.
8. Pass the processed audio to subsequent pipeline components.

## Automated Testing

Three test modules have been implemented:

- `tests/test_audio_loader.py`
- `tests/test_audio_validator.py`
- `tests/test_preprocessing.py`

Latest result: 22 tests passed.

## Implementation Status

| Component | Status |
|---|---|
| Project foundation | Completed |
| Audio loading | Completed |
| Audio validation | Completed |
| Audio preprocessing | Completed |
| Automated tests | Completed |
| Voice cloning model integration | Pending |
| Interactive web interface | Pending |