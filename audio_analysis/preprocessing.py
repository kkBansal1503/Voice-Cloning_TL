
import librosa
import noisereduce as nr
import soundfile as sf
import numpy as np
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

input_path = BASE_DIR / "dataset" / "reference.wav"

output_path = (
    BASE_DIR / "dataset" / "reference_cleaned.wav"
)

# Load audio
y, sr = librosa.load(input_path, sr=24000)

# Step 1: Trim initial and ending silence
trimmed, index = librosa.effects.trim(
    y,
    top_db=35
)

# Step 2: Reduce background noise
reduced = nr.reduce_noise(
    y=trimmed,
    sr=sr,
    stationary=False,
    prop_decrease=0.5
)

# Step 3: Peak normalization
peak = np.max(np.abs(reduced))

if peak > 0:
    normalized = 0.95 * reduced / peak
else:
    normalized = reduced

# Save processed audio
sf.write(
    output_path,
    normalized,
    sr,
    subtype="PCM_16"
)

print("Original duration:", len(y) / sr)
print("Processed duration:", len(normalized) / sr)
print("Original peak:", np.max(np.abs(y)))
print("Processed peak:", np.max(np.abs(normalized)))

print("Cleaned audio saved:", output_path)
