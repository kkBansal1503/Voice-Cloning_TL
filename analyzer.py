import librosa, librosa.display
import numpy as np, matplotlib.pyplot as plt

fig, ax = plt.subplots(3, 2, figsize=(12, 9))

for i, file in enumerate(["sample/Voice_1.mp3", "sample/Voice_2.mp3"]):
    y, sr = librosa.load(file, sr=22050)

    librosa.display.waveshow(y, sr=sr, ax=ax[0, i])
    ax[0, i].set_title(f"Waveform: {file}")

    freqs = np.fft.rfftfreq(len(y), 1/sr)
    ax[1, i].plot(freqs, np.abs(np.fft.rfft(y)))
    ax[1, i].set(title=f"FFT: {file}", xlim=(0, 4000), xlabel="Hz")

    S = librosa.feature.melspectrogram(y=y, sr=sr)
    librosa.display.specshow(librosa.power_to_db(S, ref=np.max), sr=sr, x_axis="time", y_axis="mel", ax=ax[2, i])
    ax[2, i].set_title(f"Mel: {file}")

plt.tight_layout()
plt.show()