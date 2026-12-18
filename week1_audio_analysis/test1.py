import librosa
import librosa.display
import matplotlib.pyplot as plt

path = "samples/my_voice.wav"
y, sr = librosa.load(path, sr=None)   # sr=None keeps the original sampling rate

print("Sampling rate:", sr)
print("Number of samples:", len(y))
print("Duration (s):", len(y) / sr)

plt.figure(figsize=(10, 3))
librosa.display.waveshow(y, sr=sr)
plt.title("Waveform")
plt.xlabel("Time (s)")
plt.ylabel("Amplitude")
plt.tight_layout()
plt.show()