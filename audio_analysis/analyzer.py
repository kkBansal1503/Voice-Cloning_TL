import librosa.display
import librosa
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
audio_path = BASE_DIR / "dataset" / "reference.wav"

# Load audio without changing sample rate
y, sr = librosa.load(str(audio_path), sr=None)

# Calculate audio properties
duration = len(y) / sr

print("Sampling rate:", sr, "Hz")
print("Total samples:", len(y))
print("Audio duration:", duration, "seconds")
print("Maximum amplitude:", np.max(np.abs(y)))

# Create time axis
time = np.arange(len(y)) / sr

# Plot waveform
plt.figure(figsize=(12, 4))

plt.plot(time, y, color="royalblue", linewidth=0.6)

plt.title("Original Voice Waveform")
plt.xlabel("Time (seconds)")
plt.ylabel("Amplitude")
plt.grid(alpha=0.3)
plt.tight_layout()

output_path = BASE_DIR / "outputs" / "waveform.png"

plt.savefig(output_path, dpi=200)
plt.show()



# Fast Fourier Transform (FFT)

N = len(y)

# Convert time domain into frequency domain
fft_values = np.fft.rfft(y)

# Calculate normalized magnitude
magnitude = np.abs(fft_values) / N

# Calculate corresponding frequencies
frequencies = np.fft.rfftfreq(N, d=1/sr)

# Plot frequency spectrum
plt.figure(figsize=(12, 4))

plt.plot(frequencies, magnitude, color="darkgreen")

plt.title("Original Voice Frequency Spectrum")
plt.xlabel("Frequency (Hz)")
plt.ylabel("Normalized FFT Magnitude")
plt.xlim(0, 6000)
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    BASE_DIR / "outputs" / "fft_spectrum.png",
    dpi=200
)

plt.show()


# Short-Time Fourier Transform

n_fft = 1024
hop_length = 256

# Calculate STFT
D = librosa.stft(
    y,
    n_fft=n_fft,
    hop_length=hop_length,
    window="hann"
)

# Calculate magnitude spectrogram
S = np.abs(D)

# Convert magnitude to decibels
S_db = librosa.amplitude_to_db(S, ref=np.max)

print("STFT matrix shape:", D.shape)

# Plot spectrogram
plt.figure(figsize=(12, 5))

librosa.display.specshow(
    S_db,
    sr=sr,
    hop_length=hop_length,
    x_axis="time",
    y_axis="linear",
    cmap="magma"
)

plt.colorbar(format="%+2.0f dB")
plt.title("Original Voice Spectrogram")
plt.xlabel("Time (seconds)")
plt.ylabel("Frequency (Hz)")
plt.ylim(0, 6000)
plt.tight_layout()

plt.savefig(
    BASE_DIR / "outputs" / "spectrogram.png",
    dpi=200
)

plt.show()


# Mel-spectrogram

mel_spec = librosa.feature.melspectrogram(
    y=y,
    sr=sr,
    n_fft=1024,
    hop_length=256,
    n_mels=128,
    fmin=0,
    fmax=sr / 2,
    power=2.0
)

# Convert power to decibels
mel_db = librosa.power_to_db(
    mel_spec,
    ref=np.max
)

print("Mel-spectrogram shape:", mel_db.shape)

# Plot Mel-spectrogram
plt.figure(figsize=(12, 5))

librosa.display.specshow(
    mel_db,
    sr=sr,
    hop_length=256,
    x_axis="time",
    y_axis="mel",
    fmax=sr / 2,
    cmap="magma"
)

plt.colorbar(format="%+2.0f dB")
plt.title("Original Voice Mel-Spectrogram")
plt.xlabel("Time (seconds)")
plt.ylabel("Frequency (Mel scale)")
plt.tight_layout()

plt.savefig(
    BASE_DIR / "outputs" / "mel_spectrogram.png",
    dpi=200
)

plt.show()
