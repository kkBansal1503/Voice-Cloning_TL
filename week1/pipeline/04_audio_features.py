
import numpy as np
import librosa
import librosa.display
import matplotlib.pyplot as plt
from pathlib import Path

# Configuration
AUDIO_PATH = "outputs/processed_voice.wav"
N_FFT = 1024
HOP_LENGTH = 256
N_MELS = 80
N_MFCC = 13

def extract_features(audio, sr):

    # Short-Time Fourier Transform
    stft = librosa.stft(
        audio,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
        window="hann"
    )

    # Magnitude and power spectrograms
    magnitude = np.abs(stft)
    power = magnitude ** 2

    # Spectrogram in decibels
    spectrogram_db = librosa.amplitude_to_db(
        magnitude, ref=np.max
    )

    # Mel-spectrogram
    mel = librosa.feature.melspectrogram(
        S=power,
        sr=sr,
        n_fft=N_FFT,
        n_mels=N_MELS
    )

    mel_db = librosa.power_to_db(
        mel, ref=np.max
    )

    # MFCC features
    mfcc = librosa.feature.mfcc(
        S=mel_db,
        n_mfcc=N_MFCC
    )

    return {
        "stft": stft,
        "magnitude": magnitude,
        "power": power,
        "spectrogram_db": spectrogram_db,
        "mel": mel,
        "mel_db": mel_db,
        "mfcc": mfcc
    }

def plot_features(audio, sr, features):

    fig, axes = plt.subplots(
        4, 1, figsize=(14, 14)
    )

    # 1. Waveform
    librosa.display.waveshow(
        audio, sr=sr, ax=axes[0]
    )
    axes[0].set_title("Voice Waveform")

    # 2. Spectrogram
    img1 = librosa.display.specshow(
        features["spectrogram_db"],
        sr=sr,
        hop_length=HOP_LENGTH,
        x_axis="time",
        y_axis="linear",
        cmap="magma",
        ax=axes[1]
    )
    axes[1].set_title("STFT Spectrogram")
    fig.colorbar(img1, ax=axes[1], format="%+2.0f dB")

    # 3. Mel-spectrogram
    img2 = librosa.display.specshow(
        features["mel_db"],
        sr=sr,
        hop_length=HOP_LENGTH,
        x_axis="time",
        y_axis="mel",
        cmap="magma",
        ax=axes[2]
    )
    axes[2].set_title("Log-Mel Spectrogram")
    fig.colorbar(img2, ax=axes[2], format="%+2.0f dB")

    # 4. MFCC
    img3 = librosa.display.specshow(
        features["mfcc"],
        sr=sr,
        hop_length=HOP_LENGTH,
        x_axis="time",
        cmap="coolwarm",
        ax=axes[3]
    )
    axes[3].set_title("MFCC")
    axes[3].set_ylabel("Coefficient")
    fig.colorbar(img3, ax=axes[3])

    plt.tight_layout()

    output_dir = Path("outputs")
    output_dir.mkdir(exist_ok=True)

    plt.savefig(
        output_dir / "day4_audio_features.png",
        dpi=150
    )

    plt.show()

def main():

    audio, sr = librosa.load(
        AUDIO_PATH, sr=None, mono=True
    )

    features = extract_features(audio, sr)

    print("AUDIO INFORMATION")
    print("Sampling rate:", sr)
    print("Duration:", len(audio) / sr)
    print("Number of samples:", len(audio))

    print("\nFEATURE SHAPES")

    for name, values in features.items():
        print(f"{name}: {values.shape}")

    plot_features(audio, sr, features)

if __name__ == "__main__":
    main()