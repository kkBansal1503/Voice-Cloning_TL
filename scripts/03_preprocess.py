import sys
import librosa
import noisereduce as nr
import numpy as np
import soundfile as sf

# Usage: python scripts/03_preprocess.py samples/my_voice.wav samples/my_voice_clean.wav
in_path = sys.argv[1] if len(sys.argv) > 1 else "samples/my_voice.wav"
out_path = sys.argv[2] if len(sys.argv) > 2 else "samples/my_voice_clean.wav"

TARGET_SR = 22050
MAX_SECONDS = 15  # XTTS works best with a short, clean reference

# 1. Load, convert to mono, resample
y, sr = librosa.load(in_path, sr=TARGET_SR, mono=True)
print(f"Loaded {in_path}: {len(y)/sr:.1f}s")

# 2. Reduce background noise
#y = nr.reduce_noise(y=y, sr=sr)

# 3. Trim silence at the start and end
y, _ = librosa.effects.trim(y, top_db=30)

# 4. Keep only the first MAX_SECONDS
y = y[: MAX_SECONDS * sr]

# 5. Normalize volume (peak about 0.9)
peak = np.max(np.abs(y))
if peak > 0:
    y = y / peak * 0.9

sf.write(out_path, y, sr)
print(f"Saved {out_path}: {len(y)/sr:.1f}s at {sr} Hz")import sys
import librosa
import noisereduce as nr
import numpy as np
import soundfile as sf

# Usage: python scripts/03_preprocess.py samples/my_voice.wav samples/my_voice_clean.wav
in_path = sys.argv[1] if len(sys.argv) > 1 else "samples/my_voice.wav"
out_path = sys.argv[2] if len(sys.argv) > 2 else "samples/my_voice_clean.wav"

TARGET_SR = 22050
MAX_SECONDS = 15  # XTTS works best with a short reference clip
USE_NOISE_REDUCTION = False  # aggressive denoising made the clone sound thinner

# 1. Load, convert to mono, resample
y, sr = librosa.load(in_path, sr=TARGET_SR, mono=True)
print(f"Loaded {in_path}: {len(y)/sr:.1f}s")

# 2. Optional noise reduction (off by default, see notes.md)
if USE_NOISE_REDUCTION:
    y = nr.reduce_noise(y=y, sr=sr)

# 3. Trim silence at the start and end
y, _ = librosa.effects.trim(y, top_db=30)

# 4. Keep only the first MAX_SECONDS
y = y[: MAX_SECONDS * sr]

# 5. Normalize volume (peak about 0.9)
peak = np.max(np.abs(y))
if peak > 0:
    y = y / peak * 0.9

sf.write(out_path, y, sr)
print(f"Saved {out_path}: {len(y)/sr:.1f}s at {sr} Hz")