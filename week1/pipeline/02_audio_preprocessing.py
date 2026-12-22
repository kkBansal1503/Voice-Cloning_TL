import numpy as np
import librosa
import librosa.display
import matplotlib.pyplot as plt
import soundfile as sf
from pathlib import Path

# Configuration
audio_path = "audio_samples/my_voice.wav"
target_sr = 22050

# 1. Load original audio
audio, sr = librosa.load(
    audio_path,
    sr=None,
    mono=False
)

# 2. Convert to mono
mono_audio = librosa.to_mono(audio)

# 3. Resample audio
resampled_audio = librosa.resample(
    mono_audio,
    orig_sr=sr,
    target_sr=target_sr
)

# 4. Normalize audio
normalized_audio = (
    librosa.util.normalize(resampled_audio) * 0.95
)

# 5. Compare audio properties
print("ORIGINAL AUDIO")
print("Sampling rate:", sr)
print("Shape:", audio.shape)
print("Duration:", audio.shape[-1] / sr)
print("Peak amplitude:", np.max(np.abs(audio)))

print("\nPROCESSED AUDIO")
print("Sampling rate:", target_sr)
print("Shape:", normalized_audio.shape)
print("Duration:", len(normalized_audio) / target_sr)
print("Peak amplitude:", np.max(np.abs(normalized_audio)))

# 6. Save processed audio
output_dir = Path("outputs")
output_dir.mkdir(exist_ok=True)

sf.write(
    output_dir / "processed_voice.wav",
    normalized_audio,
    target_sr,
    subtype="PCM_16"
)

# 7. Visualize each processing stage
fig, axes = plt.subplots(3, 1, figsize=(12, 9))

signals = [
    (mono_audio, sr, "Original Mono Audio"),
    (resampled_audio, target_sr, "Resampled Audio"),
    (normalized_audio, target_sr, "Normalized Audio")
]

for ax, (signal, rate, title) in zip(axes, signals):

    librosa.display.waveshow(
        signal,
        sr=rate,
        ax=ax
    )

    ax.set_title(title)
    ax.set_xlabel("Time (seconds)")
    ax.set_ylabel("Amplitude")
    ax.set_ylim(-1.05, 1.05)
    ax.grid(True)

plt.tight_layout()

plt.savefig(
    output_dir / "day2_preprocessing.png",
    dpi=150
)

plt.show()
