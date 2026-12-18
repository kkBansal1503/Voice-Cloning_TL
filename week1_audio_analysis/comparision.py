import numpy as np
import librosa

def mean_pitch(path):
    y, sr = librosa.load(path, sr=None)
    f0, voiced, _ = librosa.pyin(y,
                                 fmin=librosa.note_to_hz("C2"),
                                 fmax=librosa.note_to_hz("C6"))
    return np.nanmean(f0)

print("My mean pitch (Hz):", mean_pitch("samples/my_voice.wav"))
print("Friend mean pitch (Hz):", mean_pitch("samples/friend_voice.wav"))