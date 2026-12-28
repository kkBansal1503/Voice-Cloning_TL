import librosa 
import librosa.display
import matplotlib.pyplot as plt
import numpy as np

N_FFT = 2048
HOP = 512

y, sr = librosa.load("my_voice.wav")
print("shape:", y.shape, "| dtype:", y.dtype, "| sr:", sr)
print("duration in seconds:", len(y) / sr)

mel = librosa.feature.melspectrogram(y = y, sr = sr, n_fft = N_FFT, hop_length = HOP)
mel_db = librosa.power_to_db(mel, ref = np.max)
print("mel shape:", mel_db.shape)

fig, (top, bottom) = plt.subplots(2, 1, figsize = (10, 6), layout = "constrained")
librosa.display.waveshow(y, sr = sr, ax = top)
top.set_title("Waveform")
img = librosa.display.specshow(mel_db, sr = sr, hop_length = HOP, x_axis = "time", y_axis = "mel", ax = bottom)
bottom.set_title("Mel-spectrogram")
fig.colorbar(img, ax = bottom, format = "%+2.0f dB")
plt.savefig("myvoice.png")
plt.show()
