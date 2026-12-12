
import numpy as np
import matplotlib

matplotlib.use("QtAgg")

import matplotlib.pyplot as plt
import librosa

# Generate a 440 Hz sound wave
sample_rate = 22050
duration = 1
frequency = 440

t = np.linspace(
    0, duration,
    int(sample_rate * duration),
    endpoint=False
)

signal = np.sin(2 * np.pi * frequency * t)

# Visualize the first 10 milliseconds
plt.figure(figsize=(10, 4))
plt.plot(t[:220], signal[:220])
plt.xlabel("Time (seconds)")
plt.ylabel("Amplitude")
plt.title("440 Hz Sine Wave")
plt.grid()
plt.tight_layout()
plt.show()
