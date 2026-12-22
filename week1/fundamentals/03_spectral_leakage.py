
import numpy as np
import matplotlib.pyplot as plt

# Signal parameters
sample_rate = 22050
duration = 1

t = np.arange(sample_rate * duration) / sample_rate
N = len(t)

# Generate two signals
signal1 = np.sin(2 * np.pi * 440 * t)
signal2 = np.sin(2 * np.pi * 440.5 * t)

# Create Hann window
window = np.hanning(N)

# Apply window
windowed_signal = signal2 * window

# Frequency bins
frequencies = np.fft.rfftfreq(
    N, d=1/sample_rate
)

# Function to calculate amplitude spectrum
def calculate_spectrum(signal, scale):
    fft_values = np.fft.rfft(signal)
    magnitude = np.abs(fft_values) / scale

    if N % 2 == 0:
        magnitude[1:-1] *= 2
    else:
        magnitude[1:] *= 2

    return magnitude

# Calculate spectra
spectrum1 = calculate_spectrum(signal1, N)
spectrum2 = calculate_spectrum(signal2, N)

spectrum3 = calculate_spectrum(
    windowed_signal, np.sum(window)
)

# Plot results
fig, axes = plt.subplots(3, 1, figsize=(12, 10))

experiments = [
    (spectrum1, "440 Hz - No Spectral Leakage"),
    (spectrum2, "440.5 Hz - Spectral Leakage"),
    (spectrum3, "440.5 Hz - Hann Window")
]

for ax, (spectrum, title) in zip(axes, experiments):

    ax.plot(frequencies, spectrum, marker=".")

    ax.set_xlim(420, 460)
    ax.set_ylim(0, 1.05)

    ax.set_title(title)
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Amplitude")
    ax.grid(True)

plt.tight_layout()
plt.show()
