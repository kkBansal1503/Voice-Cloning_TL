from pathlib import Path
import librosa
import numpy as np



SAMPLING_FREQUENCY = 16000
MEL_BANDS = 128
def gen_meldb(audio_path, sampling_freq, mel_bands):

    y, sr = librosa.load(
        audio_path,
        sr=sampling_freq
    )

    target_len = 2 * sampling_freq

    if len(y) < target_len:
        y = np.pad(
            y,
            (0, target_len - len(y))
        )

    else:
        y = y[:target_len]

    mel = librosa.feature.melspectrogram(
        y=y,
        sr=sr,
        n_fft=512,
        hop_length=160,
        win_length=400,
        n_mels=mel_bands,
        fmin=20,
        fmax=8000
    )
    mel_db = librosa.power_to_db(mel, ref=np.max)
    return mel_db





