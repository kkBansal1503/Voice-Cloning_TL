
import librosa
import librosa.display
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

DATASET = BASE_DIR / "dataset"
OUTPUTS = BASE_DIR / "outputs"

original_path = DATASET / "reference.wav"

# Find generated recordings
files = sorted(OUTPUTS.glob("*.wav"))

if not files:
    raise FileNotFoundError("No generated audio found.")

# Select cloned audio
print("Available generated recordings:")

for i, file in enumerate(files, start=1):
    print(f"{i}. {file.name}")

choice = int(input("Select audio number: "))

if not 1 <= choice <= len(files):
    raise ValueError("Invalid selection.")

cloned_path = files[choice - 1]

# Load both recordings at the same sampling rate
sr = 24000

original, _ = librosa.load(original_path, sr=sr)
cloned, _ = librosa.load(cloned_path, sr=sr)

# Mel-spectrogram function
def get_mel(y):
    return librosa.feature.melspectrogram(
        y=y,
        sr=sr,
        n_fft=1024,
        hop_length=256,
        n_mels=128,
        fmax=sr / 2
    )

original_mel = get_mel(original)
cloned_mel = get_mel(cloned)

# Use a common reference for both recordings
ref_power = max(original_mel.max(), cloned_mel.max())

original_db = librosa.power_to_db(
    original_mel, ref=ref_power, top_db=None
)

cloned_db = librosa.power_to_db(
    cloned_mel, ref=ref_power, top_db=None
)

# Create comparison plots
fig, axes = plt.subplots(
    2, 2, figsize=(15, 8),
    constrained_layout=True
)

for i, (audio, mel, title) in enumerate([
    (original, original_db, "Original Voice"),
    (cloned, cloned_db, "Cloned Voice")
]):

    # Waveform
    time = np.arange(len(audio)) / sr

    axes[0, i].plot(
        time, audio,
        color="royalblue",
        linewidth=0.6
    )

    axes[0, i].set_title(title + " - Waveform")
    axes[0, i].set_xlabel("Time (seconds)")
    axes[0, i].set_ylabel("Amplitude")
    axes[0, i].set_ylim(-1, 1)

    # Mel-spectrogram
    img = librosa.display.specshow(
        mel,
        sr=sr,
        hop_length=256,
        x_axis="time",
        y_axis="mel",
        cmap="magma",
        vmin=-80,
        vmax=0,
        ax=axes[1, i]
    )

    axes[1, i].set_title(
        title + " - Mel-Spectrogram"
    )

# Apply common time range
max_duration = max(len(original), len(cloned)) / sr

for ax in axes.flat:
    ax.set_xlim(0, max_duration)

fig.colorbar(
    img, ax=axes[1, :],
    format="%+2.0f dB"
)

fig.suptitle(
    "Original vs Cloned Voice Analysis",
    fontsize=16
)

plt.savefig(
    OUTPUTS / "voice_comparison.png",
    dpi=200
)

plt.show()
