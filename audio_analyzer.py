import sys
import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np

path = sys.argv[1]
y, sr = librosa.load(path, sr=None)
print(f"Sampling rate: {sr} Hz, duration: {len(y) / sr:.2f} s")

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 7))

librosa.display.waveshow(y, sr=sr, ax=ax1)
ax1.set_title("Waveform")

mel = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=128)
mel_db = librosa.power_to_db(mel, ref=np.max)
img = librosa.display.specshow(mel_db, sr=sr, x_axis="time", y_axis="mel", ax=ax2)
ax2.set_title("Mel-spectrogram")
fig.colorbar(img, ax=ax2, format="%+2.0f dB")

plt.tight_layout()
plt.savefig("spectrogram.png")
plt.show()