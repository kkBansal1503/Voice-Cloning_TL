import numpy as np
import librosa
import librosa.display
import matplotlib.pyplot as plt

y, sr = librosa.load("samples/my_voice.wav", sr=None)

M = librosa.feature.melspectrogram(y=y, sr=sr, n_fft=2048,
                                   hop_length=512, n_mels=128)
M_db = librosa.power_to_db(M, ref=np.max)

plt.figure(figsize=(10, 4))
librosa.display.specshow(M_db, sr=sr, hop_length=512,
                         x_axis="time", y_axis="mel")
plt.colorbar(format="%+2.0f dB")
plt.title("Mel-spectrogram")
plt.tight_layout()
plt.show()