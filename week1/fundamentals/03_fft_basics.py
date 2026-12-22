import numpy as np
import matplotlib.pyplot as plt

# Signal parameters
sample_rate = 22050
duration = 1
frequency = 440
amplitude = 1

# Generate a sine wave
t = np.arange(sample_rate * duration) / sample_rate

signal = amplitude * np.sin(2 * np.pi * frequency * t)

# Number of samples
N = len(signal)

# Compute FFT
fft_values = np.fft.fft(signal)

# Calculate frequency bins
frequencies = np.fft.fftfreq(N, d=1/sample_rate)

# Calculate normalized magnitude
magnitude = np.abs(fft_values) / N

# Display information
print("Number of samples:", N)
print("FFT shape:", fft_values.shape)
print("FFT data type:", fft_values.dtype)
print("Frequency resolution:", sample_rate / N, "Hz")

# Plot results
fig, axes = plt.subplots(2, 1, figsize=(12, 8))

# Time domain
axes[0].plot(t, signal)
axes[0].set_xlim(0, 0.01)
axes[0].set_title("Time Domain - 440 Hz Sine Wave")
axes[0].set_xlabel("Time (seconds)")
axes[0].set_ylabel("Amplitude")
axes[0].grid(True)

# Frequency domain
axes[1].plot(
    np.fft.fftshift(frequencies),
    np.fft.fftshift(magnitude)
)
axes[1].set_xlim(-1500, 1500)
axes[1].set_title("Frequency Domain - Two-Sided Spectrum")
axes[1].set_xlabel("Frequency (Hz)")
axes[1].set_ylabel("Magnitude")
axes[1].grid(True)

plt.tight_layout()
plt.show()
