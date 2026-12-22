
import numpy as np
import matplotlib.pyplot as plt

frequency = 440
duration = 0.02

# Dense samples to approximate a continuous signal
t_original = np.linspace(
    0, duration, 10000, endpoint=False
)

original_signal = np.sin(
    2 * np.pi * frequency * t_original
)

# Different sampling rates
sample_rates = [4000, 1000, 600]

fig, axes = plt.subplots(
    3, 1, figsize=(12, 9)
)

for ax, sample_rate in zip(axes, sample_rates):

    # Generate discrete sampling times
    t_sampled = np.arange(
        0, duration, 1 / sample_rate
    )

    sampled_signal = np.sin(
        2 * np.pi * frequency * t_sampled
    )

    # Plot original signal
    ax.plot(
        t_original * 1000,
        original_signal,
        color="gray",
        alpha=0.6,
        label="Original signal"
    )

    # Plot discrete samples
    ax.stem(
        t_sampled * 1000,
        sampled_signal,
        linefmt="b-",
        markerfmt="bo",
        basefmt="k-",
        label="Sampled signal"
    )

    ax.set_title(
        f"Sampling Rate = {sample_rate} Hz"
    )

    ax.set_xlabel("Time (ms)")
    ax.set_ylabel("Amplitude")
    ax.legend()
    ax.grid(True)

plt.tight_layout()
plt.show()
