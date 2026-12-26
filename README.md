# Voice Cloning Studio

An AI-based voice cloning project built using OpenVoice V2. The application takes a reference audio recording and converts generated speech to match the speaker's voice.

## Features

- **Voice Cloning:** Generate speech using a reference voice recording.
- **Text-to-Speech:** Enter custom text to generate speech.
- **Noise Reduction:** Reduce background noise in the reference recording.
- **Audio Comparison:** Listen to the original and noise-reduced reference audio.
- **Mel Spectrograms:** Compare the original and generated audio visually.
- **Audio Statistics:** View duration, sample rate, RMS level and peak amplitude.
- **Generation History:** Access and download previously generated audio.

## Technologies Used

- Python
- OpenVoice V2
- MeloTTS
- PyTorch
- Gradio
- Librosa
- NumPy
- Matplotlib
- SoundFile
- Noisereduce

## Project Structure

```text
Voice-Cloning_TL/
│
├── voice_studio/
│   ├── app.py
│   └── generate_voice.py
│
├── practice/
│   ├── audio_analyzer.py
│   └── audio_analyzer.ipynb
│
├── README.md
└── Contribute.md
```

## How It Works

1. Upload a reference audio recording.
2. Enter the text you want to generate.
3. The reference audio is processed to reduce background noise.
4. MeloTTS generates the initial speech.
5. OpenVoice V2 converts the generated speech to match the reference speaker's voice.
6. The application displays the generated audio and audio analysis results.

## Audio Analyzer

The project also includes a separate audio analysis script that uses Librosa to examine audio signals.

It includes:
- Waveform visualization
- Amplitude envelope
- RMS energy
- Zero Crossing Rate
- STFT spectrogram
- Log-frequency spectrogram
- Mel spectrogram

## Requirements

- Python
- CUDA-compatible GPU for the voice generation workflow
- OpenVoice V2 checkpoints
- Required Python libraries listed in the project code

The voice generation application is designed to run in a Google Colab GPU environment. Its backend uses a separate Python environment for OpenVoice and MeloTTS.

## Future Improvements

- Improve speech quality and pronunciation.
- Add more audio analysis features.
- Improve the user interface.
- Support additional languages and speaker options.

## Live Demo

[Open Voice Cloning Studio](https://12de169f641faa08d7.gradio.live)

Note: The live demo is hosted through Google Colab and is available only while the runtime is active.

## Acknowledgements

This project uses [OpenVoice](https://github.com/myshell-ai/OpenVoice) by MyShell AI for voice cloning and tone color conversion.

Built as part of the Tinkering Lab project at IIT Roorkee.
