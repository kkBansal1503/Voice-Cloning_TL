"""
audio_analyzer.py
Plots waveform, spectrum, spectrogram and Mel-spectrogram of one or two .wav files.

Usage:
    python audio_analyzer.py samples/my_voice.wav
    python audio_analyzer.py samples/my_voice.wav samples/friend_voice.wav
"""
import argparse
import os

import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np

N_FFT = 2048
HOP = 512
N_MELS = 128

def analyze(path):
    y, sr = librosa.load(path, sr=None)
    y16 = librosa.resample(y, orig_sr=sr, target_sr=16000)
    f0, _, _ = librosa.pyin(y16, fmin=75, fmax=300, sr=16000)

    info = {
        "name": os.path.basename(path),
        "sr": sr,
        "duration": len(y) / sr,
        "median_pitch": float(np.nanmedian(f0)),
    }
    return y, sr, info

def plot_one(path, out_dir):
    y, sr, info = analyze(path)
    print(info)

    fig, ax = plt.subplots(4, 1, figsize=(10, 14))

    librosa.display.waveshow(y, sr=sr, ax=ax[0])
    ax[0].set_title(f"Waveform - {info['name']}")

    Y = np.abs(np.fft.rfft(y))
    freqs = np.fft.rfftfreq(len(y), d=1 / sr)
    ax[1].plot(freqs, Y)
    ax[1].set_xlim(0, 4000)
    ax[1].set_title("FFT magnitude spectrum")
    ax[1].set_xlabel("Frequency (Hz)")

    D = librosa.amplitude_to_db(np.abs(librosa.stft(y, n_fft=N_FFT, hop_length=HOP)),
                                ref=np.max)
    img = librosa.display.specshow(D, sr=sr, hop_length=HOP,
                                   x_axis="time", y_axis="hz", ax=ax[2])
    ax[2].set_title("Spectrogram")
    fig.colorbar(img, ax=ax[2], format="%+2.0f dB")

    M = librosa.power_to_db(
        librosa.feature.melspectrogram(y=y, sr=sr, n_fft=N_FFT,
                                       hop_length=HOP, n_mels=N_MELS),
        ref=np.max)
    img = librosa.display.specshow(M, sr=sr, hop_length=HOP,
                                   x_axis="time", y_axis="mel", ax=ax[3])
    ax[3].set_title("Mel-spectrogram")
    fig.colorbar(img, ax=ax[3], format="%+2.0f dB")

    fig.tight_layout()
    out = os.path.join(out_dir, info["name"].replace(".wav", "_analysis.png"))
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print("Saved:", out)


def compare(path_a, path_b, out_dir):
    fig, ax = plt.subplots(1, 2, figsize=(14, 4), sharey=True)
    for a, p in zip(ax, (path_a, path_b)):
        y, sr, info = analyze(p)
        M = librosa.power_to_db(
            librosa.feature.melspectrogram(y=y, sr=sr, n_fft=N_FFT,
                                           hop_length=HOP, n_mels=N_MELS),
            ref=np.max)
        librosa.display.specshow(M, sr=sr, hop_length=HOP,
                                 x_axis="time", y_axis="mel", ax=a)
        a.set_title(f"{info['name']} (median pitch {info['median_pitch']:.0f} Hz)")
    fig.tight_layout()
    out = os.path.join(out_dir, "comparison_mel.png")
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print("Saved:", out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Audio analyzer")
    parser.add_argument("files", nargs="+", help="one or two .wav files")
    parser.add_argument("--out", default="outputs", help="output folder")
    args = parser.parse_args()

    os.makedirs(args.out, exist_ok=True)
    for f in args.files:
        plot_one(f, args.out)
    if len(args.files) == 2:
        compare(args.files[0], args.files[1], args.out)