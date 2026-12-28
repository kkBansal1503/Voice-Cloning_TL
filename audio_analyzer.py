import os
import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np

audio_path = "out_base.wav"  # Change this to your WAV file

if not os.path.exists(audio_path):
    raise FileNotFoundError(f"Audio file not found: {audio_path}")

y, sr = librosa.load(audio_path, sr=None, mono=True)
if y.size == 0:
    raise ValueError(f"Audio file is empty: {audio_path}")

peak = float(np.max(np.abs(y)))
duration = len(y) / sr

print("\n========== AUDIO INFORMATION ==========")
print(f"Sample Rate       : {sr} Hz")
print(f"Duration          : {duration:.2f} seconds")
print(f"Number of Samples : {len(y)}")
print("Number of Channels: Mono")
print(f"Maximum Amplitude : {peak:.4f}")

if peak == 0.0:
    print("Warning: Audio is digital silence; FFT/Mel plots will be flat.")

# FFT (windowed magnitude in dB)
window = np.hanning(len(y))
fft_values = np.fft.rfft(y * window)
frequencies = np.fft.rfftfreq(len(y), d=1.0 / sr)
magnitude_db = 20.0 * np.log10(np.maximum(np.abs(fft_values), 1e-8))

# Mel Spectrogram
n_fft = min(2048, len(y))
hop_length = max(1, n_fft // 4)
mel_spectrogram = librosa.feature.melspectrogram(
    y=y, sr=sr, n_fft=n_fft, hop_length=hop_length, n_mels=128
)
mel_db = librosa.power_to_db(mel_spectrogram, ref=np.max if peak > 0 else 1.0)

fig, axes = plt.subplots(3, 1, figsize=(14, 12))

librosa.display.waveshow(y, sr=sr, ax=axes[0])
axes[0].set_title("Audio Waveform")
axes[0].set_xlabel("Time (seconds)")
axes[0].set_ylabel("Amplitude")

axes[1].plot(frequencies, magnitude_db, linewidth=0.8)
axes[1].set_title("FFT Frequency Spectrum (dB)")
axes[1].set_xlabel("Frequency (Hz)")
axes[1].set_ylabel("Magnitude (dB)")
axes[1].set_xlim(0, min(5000, sr / 2))
axes[1].grid(True, alpha=0.3)

img = librosa.display.specshow(
    mel_db, sr=sr, hop_length=hop_length, x_axis="time", y_axis="mel", cmap="magma", ax=axes[2]
)
fig.colorbar(img, ax=axes[2], format="%+2.0f dB")
axes[2].set_title("Mel Spectrogram")
axes[2].set_xlabel("Time (seconds)")
axes[2].set_ylabel("Frequency (Mel)")

fig.tight_layout()
fig.savefig("audio_analysis.png", dpi=300)
plt.close(fig)

print("\nAnalysis completed successfully!")
print("Visualization saved as audio_analysis.png")