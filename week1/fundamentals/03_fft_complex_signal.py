
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import find_peaks

# Signal parameters
sample_rate = 22050
duration = 1

t = np.arange(sample_rate * duration) / sample_rate

# Generate individual sine waves
signal1 = np.sin(2 * np.pi * 440 * t)
signal2 = 0.5 * np.sin(2 * np.pi * 880 * t)
signal3 = 0.25 * np.sin(2 * np.pi * 1320 * t)

# Combine the signals
signal = signal1 + signal2 + signal3

N = len(signal)

# Compute one-sided FFT
fft_values = np.fft.rfft(signal)

# Generate frequency bins
frequencies = np.fft.rfftfreq(
    N, d=1/sample_rate
)

# Calculate one-sided amplitude spectrum
magnitude = np.abs(fft_values) / N

if N % 2 == 0:
    magnitude[1:-1] *= 2
else:
    magnitude[1:] *= 2

# Detect significant frequency peaks
peaks, properties = find_peaks(
    magnitude, height=0.05
)

print("Number of input samples:", N)
print("Number of FFT coefficients:", len(fft_values))
print("Frequency resolution:", sample_rate / N, "Hz")

print("\nDetected frequency components:")

for peak in peaks:
    print(
        f"Frequency: {frequencies[peak]:.2f} Hz, "
        f"Amplitude: {magnitude[peak]:.4f}"
    )

# Plot results
fig, axes = plt.subplots(2, 1, figsize=(12, 8))

# Time domain
axes[0].plot(t, signal)
axes[0].set_xlim(0, 0.01)
axes[0].set_title("Time Domain - Combined Signal")
axes[0].set_xlabel("Time (seconds)")
axes[0].set_ylabel("Amplitude")
axes[0].grid(True)

# Frequency domain
axes[1].plot(frequencies, magnitude)

axes[1].scatter(
    frequencies[peaks],
    magnitude[peaks],
    color="red",
    label="Detected Peaks"
)

axes[1].set_xlim(0, 2000)
axes[1].set_title("One-Sided Amplitude Spectrum")
axes[1].set_xlabel("Frequency (Hz)")
axes[1].set_ylabel("Amplitude")
axes[1].legend()
axes[1].grid(True)

plt.tight_layout()
plt.show()
