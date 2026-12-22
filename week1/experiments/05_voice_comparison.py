
import numpy as np
import librosa
import librosa.display
import matplotlib.pyplot as plt
from pathlib import Path

# Configuration
SAMPLE_RATE = 22050
N_FFT = 1024
HOP_LENGTH = 256
N_MELS = 80

audio_paths = [
    "audio_samples/my_voice.wav",
    "audio_samples/friend_voice.wav"
]

speaker_names = ["My Voice", "Friend's Voice"]


def analyze_voice(path):

    # Load and resample audio
    audio, sr = librosa.load(
        path, sr=SAMPLE_RATE, mono=True
    )

    # Remove leading and trailing silence
    audio, _ = librosa.effects.trim(audio, top_db=30)

    # Normalize amplitude
    audio = librosa.util.normalize(audio) * 0.95

    # Mel-spectrogram
    mel = librosa.feature.melspectrogram(
        y=audio,
        sr=sr,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
        n_mels=N_MELS
    )

    mel_db = librosa.power_to_db(
        mel, ref=np.max
    )

    # Estimate fundamental frequency
    f0, voiced_flag, voiced_prob = librosa.pyin(
        audio,
        fmin=65,
        fmax=500,
        sr=sr,
        frame_length=2048,
        hop_length=HOP_LENGTH
    )

    valid_f0 = f0[np.isfinite(f0)]

    median_pitch = (
        np.median(valid_f0)
        if len(valid_f0) > 0
        else np.nan
    )

    pitch_times = librosa.frames_to_time(
        np.arange(len(f0)),
        sr=sr,
        hop_length=HOP_LENGTH
    )

    return audio, sr, mel_db, f0, pitch_times, median_pitch


results = [
    analyze_voice(path)
    for path in audio_paths
]

fig, axes = plt.subplots(
    3, 2, figsize=(15, 10),
    sharex=True
)

max_duration = max(
    len(result[0]) / result[1]
    for result in results
)

for i, result in enumerate(results):

    audio, sr, mel_db, f0, times, pitch = result

    print(f"\n{speaker_names[i]}")
    print(f"Duration: {len(audio)/sr:.2f} seconds")
    print(f"Median pitch: {pitch:.2f} Hz")
    print(f"Mel shape: {mel_db.shape}")

    # Waveform
    librosa.display.waveshow(
        audio, sr=sr, ax=axes[0, i]
    )

    axes[0, i].set_title(
        f"{speaker_names[i]} - Waveform"
    )
    axes[0, i].set_ylim(-1.05, 1.05)

    # Mel-spectrogram
    img = librosa.display.specshow(
        mel_db,
        sr=sr,
        hop_length=HOP_LENGTH,
        x_axis="time",
        y_axis="mel",
        cmap="magma",
        vmin=-80,
        vmax=0,
        ax=axes[1, i]
    )

    axes[1, i].set_title(
        f"{speaker_names[i]} - Mel Spectrogram"
    )

    fig.colorbar(
        img, ax=axes[1, i],
        format="%+2.0f dB"
    )

    # Pitch contour
    axes[2, i].plot(times, f0)

    axes[2, i].set_title(
        f"Pitch Contour - Median: {pitch:.1f} Hz"
    )

    axes[2, i].set_xlabel("Time (seconds)")
    axes[2, i].set_ylabel("Frequency (Hz)")
    axes[2, i].set_ylim(65, 500)
    axes[2, i].grid(True)
    axes[2, i].set_xlim(0, max_duration)

plt.tight_layout()

output_dir = Path("outputs")
output_dir.mkdir(exist_ok=True)

plt.savefig(
    output_dir / "voice_comparison.png",
    dpi=150
)

plt.show()
