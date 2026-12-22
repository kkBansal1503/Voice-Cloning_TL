
import numpy as np
import librosa
import librosa.display
import matplotlib.pyplot as plt
from scipy.signal import find_peaks
from pathlib import Path

# Load preprocessed voice recording
audio_path = "outputs/processed_voice.wav"

audio, sr = librosa.load(
    audio_path, sr=None, mono=True
)

N = len(audio)

# Apply Hann window
window = np.hanning(N)
windowed_audio = audio * window

# Compute one-sided FFT
fft_values = np.fft.rfft(windowed_audio)

# Generate frequency bins
frequencies = np.fft.rfftfreq(N, d=1/sr)

# Calculate amplitude spectrum
magnitude = np.abs(fft_values) / np.sum(window)

if N % 2 == 0:
    magnitude[1:-1] *= 2
else:
    magnitude[1:] *= 2

# Convert amplitude to decibels
magnitude_db = librosa.amplitude_to_db(
    magnitude, ref=np.max
)

# Detect prominent spectral peaks
peaks, properties = find_peaks(
    magnitude_db,
    height=-40,
    prominence=6
)

# Sort peaks by amplitude
sorted_peaks = peaks[
    np.argsort(magnitude[peaks])[::-1]
]

# Select top 10 peaks
top_peaks = sorted_peaks[:10]

# Print audio information
print("VOICE RECORDING INFORMATION")
print("Sampling rate:", sr, "Hz")
print("Number of samples:", N)
print("Duration:", N / sr, "seconds")
print("Frequency resolution:", sr / N, "Hz")
print("FFT coefficients:", len(fft_values))

print("\nTOP SPECTRAL PEAKS")

for peak in top_peaks:
    print(
        f"Frequency: {frequencies[peak]:.2f} Hz, "
        f"Magnitude: {magnitude_db[peak]:.2f} dB"
    )

# Plot results
fig, axes = plt.subplots(3, 1, figsize=(13, 10))

# Original waveform
librosa.display.waveshow(
    audio, sr=sr, ax=axes[0]
)

axes[0].set_title("Voice Recording - Time Domain")
axes[0].set_xlabel("Time (seconds)")
axes[0].set_ylabel("Amplitude")

# Linear amplitude spectrum
axes[1].plot(frequencies, magnitude)
axes[1].set_xlim(0, sr / 2)
axes[1].set_title("Voice - Linear Amplitude Spectrum")
axes[1].set_xlabel("Frequency (Hz)")
axes[1].set_ylabel("Amplitude")

# Decibel spectrum
axes[2].plot(frequencies, magnitude_db)

axes[2].scatter(
    frequencies[top_peaks],
    magnitude_db[top_peaks],
    color="red",
    s=20,
    label="Top Spectral Peaks"
)

axes[2].set_xlim(0, sr / 2)
axes[2].set_ylim(-85, 5)
axes[2].set_title("Voice - Decibel Spectrum")
axes[2].set_xlabel("Frequency (Hz)")
axes[2].set_ylabel("Magnitude (dB)")
axes[2].legend()

for ax in axes:
    ax.grid(True)

plt.tight_layout()

# Save output
output_dir = Path("outputs")
output_dir.mkdir(exist_ok=True)

plt.savefig(
    output_dir / "day3_voice_fft.png",
    dpi=150
)

plt.show()
