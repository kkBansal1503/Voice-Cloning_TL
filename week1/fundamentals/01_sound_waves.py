import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import soundfile as sf
from pathlib import Path

# Signal configuration
sample_rate = 22050
duration = 1

t = np.linspace(
    0,
    duration,
    int(sample_rate * duration),
    endpoint=False
)


# Function to generate sine waves
def generate_wave(frequency, amplitude=1, phase=0):
    return amplitude * np.sin(
        2 * np.pi * frequency * t + phase
    )


# 1. Different amplitudes
wave1 = generate_wave(440, amplitude=1)
wave2 = generate_wave(440, amplitude=0.5)

# 2. Different frequencies
wave3 = generate_wave(220)
wave4 = generate_wave(880)

# 3. Different phases
wave5 = generate_wave(440, phase=0)
wave6 = generate_wave(440, phase=np.pi / 2)

# 4. Complex wave with harmonics
fundamental = generate_wave(440)
second_harmonic = generate_wave(880, 0.5)
third_harmonic = generate_wave(1320, 0.25)

complex_wave = (
    fundamental
    + second_harmonic
    + third_harmonic
)

# Number of samples in 10 milliseconds
n = int(sample_rate * 0.01)

# Convert time axis to milliseconds
time_ms = t[:n] * 1000

# Create four plots
fig, axes = plt.subplots(2, 2, figsize=(12, 8))

# Amplitude comparison
axes[0, 0].plot(time_ms, wave1[:n], label="A = 1")
axes[0, 0].plot(time_ms, wave2[:n], label="A = 0.5")
axes[0, 0].set_title("Amplitude Comparison")

# Frequency comparison
axes[0, 1].plot(time_ms, wave3[:n], label="220 Hz")
axes[0, 1].plot(time_ms, wave4[:n], label="880 Hz")
axes[0, 1].set_title("Frequency Comparison")

# Phase comparison
axes[1, 0].plot(time_ms, wave5[:n], label="0 degrees")
axes[1, 0].plot(time_ms, wave6[:n], label="90 degrees")
axes[1, 0].set_title("Phase Comparison")

# Harmonics comparison
axes[1, 1].plot(
    time_ms,
    fundamental[:n],
    label="Pure sine wave"
)

axes[1, 1].plot(
    time_ms,
    complex_wave[:n],
    label="Complex wave"
)

axes[1, 1].set_title("Harmonics and Timbre")

# Common plot settings
for ax in axes.flat:
    ax.set_xlabel("Time (ms)")
    ax.set_ylabel("Amplitude")
    ax.legend()
    ax.grid(True)

plt.tight_layout()

# Create output directory
output_dir = Path("outputs")
output_dir.mkdir(exist_ok=True)

# Save the visualization
plt.savefig(
    output_dir / "day1_sound_waves.png",
    dpi=150
)

# Normalize the complex wave to avoid clipping
complex_normalized = (
    complex_wave / np.max(np.abs(complex_wave))
)

# Save audio files
sf.write(
    output_dir / "pure_wave.wav",
    fundamental * 0.5,
    sample_rate
)

sf.write(
    output_dir / "complex_wave.wav",
    complex_normalized * 0.5,
    sample_rate
)

print("Sample rate:", sample_rate, "Hz")
print("Total samples:", len(t))
print("Duration:", duration, "second")
print("Plots and audio saved successfully!")

plt.show()
