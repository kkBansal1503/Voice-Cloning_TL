import argparse

import numpy as np
import librosa
import soundfile as sf
import matplotlib.pyplot as plt
import librosa.display
from pathlib import Path

# The folder this script lives in (explained in analyze_audio.py)
BASE_DIR = Path(__file__).parent

# Input/output paths from the command line (explained in analyze_audio.py)
#   python preprocess.py                                 -> data/my_voice.wav
#   python preprocess.py data/friend.wav                 -> data/friend_clean.wav
#   python preprocess.py data/friend.wav -o clean.wav    -> custom output name
parser = argparse.ArgumentParser(description="Trim silence and normalize volume")
parser.add_argument("input", nargs="?", default=BASE_DIR / "data" / "my_voice.wav",
                    type=Path, help="original audio (default: data/my_voice.wav)")
parser.add_argument("-o", "--output", type=Path, default=None,
                    help="where to save the cleaned file (default: <name>_clean.wav)")
args = parser.parse_args()

if not args.input.exists():
    parser.error(f"file not found: {args.input}")

INPUT_PATH = args.input
# If no output is given, add "_clean" to the input file name
OUTPUT_PATH = args.output or INPUT_PATH.with_name(INPUT_PATH.stem + "_clean.wav")

# How quiet something must be to count as "silence" (dB below the loudest part)
TRIM_TOP_DB = 30
# How much room to leave on each side after trimming (seconds). The sound of a
# word fades out slowly (its "tail"); padding keeps it from being cut off.
PAD_SEC = 0.25
# Loudest point after normalizing (1.0 = maximum). Kept a little below 1 so
# later processing does not make the audio clip (distort).
TARGET_PEAK = 0.95

# ---------------------------------------------------------------
# 1. Load: 22050 Hz, mono (as explained in analyze_audio.py)
# ---------------------------------------------------------------
y, sr = librosa.load(INPUT_PATH, sr=22050, mono=True)
print(f"Original : {len(y) / sr:.2f} sec, peak = {np.max(np.abs(y)):.3f}")

# ---------------------------------------------------------------
# 2. Trim: cut the silence at the start and end
# ---------------------------------------------------------------
# librosa splits the audio into short frames and measures the loudness (dB)
# of each one. Frames more than TRIM_TOP_DB dB quieter than the loudest frame
# count as silence. It only cuts from the START and END; pauses in the middle
# (breaths between words) are kept.
_, (start, end) = librosa.effects.trim(y, top_db=TRIM_TOP_DB)

# Padding: move start a bit earlier and end a bit later
# (max/min so we never go past the beginning or end of the file)
pad = int(PAD_SEC * sr)
start = max(0, start - pad)
end = min(len(y), end + pad)
y_trim = y[start:end]
print(f"Trimmed  : {len(y_trim) / sr:.2f} sec "
      f"(cut {start / sr:.2f}s from start, {(len(y) - end) / sr:.2f}s from end)")

# ---------------------------------------------------------------
# 3. Normalize: bring the volume to a standard level
# ---------------------------------------------------------------
# Peak normalization: multiply the whole signal by one number so that its
# loudest point becomes TARGET_PEAK. Everything scales by the same ratio, so
# the "character" of the voice does not change, only the volume.
peak = np.max(np.abs(y_trim))
gain = TARGET_PEAK / peak
y_clean = y_trim * gain
print(f"Normalize: peak {peak:.3f} -> {np.max(np.abs(y_clean)):.3f} "
      f"(volume x{gain:.1f}, i.e. {20 * np.log10(gain):+.1f} dB)")

# ---------------------------------------------------------------
# 4. Save: WAV, 22050 Hz, 16-bit PCM
# ---------------------------------------------------------------
sf.write(OUTPUT_PATH, y_clean, sr, subtype="PCM_16")
print(f"Saved    : {OUTPUT_PATH}")

# ---------------------------------------------------------------
# 5. Before vs after comparison plot
# ---------------------------------------------------------------
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6), sharey=True)

librosa.display.waveshow(y, sr=sr, ax=ax1)
ax1.axvspan(0, start / sr, color="red", alpha=0.2, label="trimmed")
ax1.axvspan(end / sr, len(y) / sr, color="red", alpha=0.2)
ax1.set_title("Before (original)")
ax1.legend(loc="upper right")

librosa.display.waveshow(y_clean, sr=sr, ax=ax2, color="green")
ax2.set_title("After (trimmed + normalized)")

plt.tight_layout()
plt.savefig(BASE_DIR / "preprocess_compare.png")
print("Plot     : preprocess_compare.png")
