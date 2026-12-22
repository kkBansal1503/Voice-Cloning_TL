import numpy as np
import matplotlib.pyplot as plt

# Generate a sine wave
sample_rate = 22050
frequency = 440
duration = 0.01

t = np.arange(0, duration, 1 / sample_rate)

signal = np.sin(2 * np.pi * frequency * t)


# Uniform quantization function
def quantize(signal, bit_depth):

    levels = 2 ** bit_depth

    # Map values from [-1, 1] to [0, levels - 1]
    scaled = (signal + 1) * (levels - 1) / 2

    # Round to the nearest amplitude level
    rounded = np.round(scaled)

    # Convert back to [-1, 1]
    quantized = 2 * rounded / (levels - 1) - 1

    return quantized


bit_depths = [2, 4, 8, 16]

fig, axes = plt.subplots(2, 2, figsize=(12, 8))

for ax, bits in zip(axes.flat, bit_depths):

    quantized_signal = quantize(signal, bits)

    error = signal - quantized_signal

    mse = np.mean(error ** 2)

    ax.plot(
        t * 1000,
        signal,
        label="Original",
        color="gray"
    )

    ax.step(
        t * 1000,
        quantized_signal,
        where="mid",
        label="Quantized"
    )

    ax.set_title(
        f"{bits}-bit Quantization"
    )

    ax.set_xlabel("Time (ms)")
    ax.set_ylabel("Amplitude")
    ax.legend()
    ax.grid(True)

    print(f"Bit depth: {bits}")
    print(f"Levels: {2 ** bits}")
    print(f"Mean squared error: {mse:.12f}")
    print()

plt.tight_layout()
plt.show()
