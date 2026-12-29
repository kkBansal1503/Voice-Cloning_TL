import librosa
import librosa.display
import matplotlib.pyplot as plt
import noisereduce as nr
import numpy as np

N_FFT = 2048
HOP = 512


def plot_audio(y, sr, wave_ax, mel_ax, title):
    mel = librosa.feature.melspectrogram(y=y, sr=sr, n_fft=N_FFT, hop_length=HOP)
    mel_db = librosa.power_to_db(mel, ref=np.max)

    librosa.display.waveshow(y, sr=sr, ax=wave_ax)
    wave_ax.set_title(title)
    img = librosa.display.specshow(
        mel_db, sr=sr, hop_length=HOP, x_axis="time", y_axis="mel", ax=mel_ax
    )
    return img


clean, sr = librosa.load("my_voice.wav")
noisy, sr = librosa.load("noisy.wav")
cleaned = nr.reduce_noise(y=noisy, sr=sr)

import soundfile as sf
sf.write("cleaned.wav", cleaned, sr)

fig, axs = plt.subplots(2, 3, figsize=(16, 6), layout="constrained", sharey="row")
plot_audio(clean, sr, axs[0, 0], axs[1, 0], "Clean")
plot_audio(noisy, sr, axs[0, 1], axs[1, 1], "Noisy")
img = plot_audio(cleaned, sr, axs[0, 2], axs[1, 2], "Noisy, after noisereduce")
fig.colorbar(img, ax=axs[1, :], format="%+2.0f dB")

plt.savefig("compare.png")
plt.show()






