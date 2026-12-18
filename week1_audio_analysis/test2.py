import numpy as np
import librosa
import matplotlib.pyplot as plt

y, sr = librosa.load("samples/my_voice.wav", sr=None)

Y = np.fft.rfft(y)                          # FFT for real signals
freqs = np.fft.rfftfreq(len(y), d=1/sr)     # frequency axis in Hz
magnitude = np.abs(Y)

plt.figure(figsize=(10, 4))
plt.plot(freqs, magnitude)
plt.xlim(0, 4000)                           # speech energy is mostly below 4 kHz
plt.title("FFT magnitude spectrum (whole clip)")
plt.xlabel("Frequency (Hz)")
plt.ylabel("Magnitude")
plt.tight_layout()
plt.show()