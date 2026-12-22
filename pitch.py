import argparse

import numpy as np
import librosa
import matplotlib.pyplot as plt
import librosa.display
from pathlib import Path

# The folder this script lives in (explained in analyze_audio.py)
BASE_DIR = Path(__file__).parent

# File path from the command line (explained in analyze_audio.py)
#   python pitch.py                            -> data/my_voice_clean.wav
#   python pitch.py data/friend_clean.wav      -> any other file
parser = argparse.ArgumentParser(description="Extract pitch (F0) with pYIN")
parser.add_argument("audio", nargs="?", default=BASE_DIR / "data" / "my_voice_clean.wav",
                    type=Path, help="cleaned audio (default: data/my_voice_clean.wav)")
args = parser.parse_args()

if not args.audio.exists():
    parser.error(f"file not found: {args.audio}")

AUDIO_PATH = args.audio

# ---------------------------------------------------------------
# 1. Load the cleaned (preprocessed) voice
# ---------------------------------------------------------------
y, sr = librosa.load(AUDIO_PATH, sr=22050)

# ---------------------------------------------------------------
# 2. Extract pitch (F0) with the pYIN algorithm
# ---------------------------------------------------------------
# In every frame (~23 ms) pYIN looks for how long it takes the waveform to
# "repeat itself". One repeat is 1 period, and F0 = 1 / period. It also says
# whether the frame is voiced or not.
#
# fmin/fmax: the range to search for pitch in. A speaking human voice is
# usually between 65 and 500 Hz. A narrow range makes the algorithm faster
# and gives fewer wrong answers (like mistaking a harmonic for F0).
f0, voiced_flag, voiced_prob = librosa.pyin(
    y,
    sr=sr,
    fmin=librosa.note_to_hz("C2"),  # ~65 Hz
    fmax=librosa.note_to_hz("C5"),  # ~523 Hz
)
# f0 is an array: one number (Hz) per frame.
# In unvoiced frames (s, sh, silence) f0 is NaN ("not a number").
times = librosa.times_like(f0, sr=sr)

# ---------------------------------------------------------------
# 3. Statistics: on voiced frames only
# ---------------------------------------------------------------
f0_voiced = f0[~np.isnan(f0)]  # drop the NaNs

print(f"Total frames : {len(f0)}")
print(f"Voiced       : {len(f0_voiced)} ({100 * len(f0_voiced) / len(f0):.0f}%)")
print(f"Median pitch : {np.median(f0_voiced):.0f} Hz   <- your 'typical' pitch")
# We use the 5th and 95th percentile instead of min/max, because a single
# wrong frame (an algorithm mistake) can throw off the min/max.
p5, p95 = np.percentile(f0_voiced, [5, 95])
print(f"Range (5-95%): {p5:.0f} - {p95:.0f} Hz")
print(f"Note         : {librosa.hz_to_note(np.median(f0_voiced))} (musical note)")

# ---------------------------------------------------------------
# 4. Plot: pitch line on top of the spectrogram + pitch histogram
# ---------------------------------------------------------------
fig, (ax1, ax2) = plt.subplots(
    2, 1, figsize=(10, 7), gridspec_kw={"height_ratios": [2, 1]}
)

# Normal (linear) spectrogram, so the Hz axis can be read directly
S_db = librosa.amplitude_to_db(np.abs(librosa.stft(y)), ref=np.max)
img = librosa.display.specshow(S_db, sr=sr, x_axis="time", y_axis="linear", ax=ax1)
ax1.plot(times, f0, color="cyan", linewidth=2.5, label="F0 (pitch)")
ax1.set_ylim(0, 1000)  # only the lower part, where the pitch is
ax1.set_title("Spectrogram + Pitch (F0)")
ax1.legend(loc="upper right")

ax2.hist(f0_voiced, bins=40, color="steelblue")
ax2.axvline(np.median(f0_voiced), color="red", linestyle="--",
            label=f"median = {np.median(f0_voiced):.0f} Hz")
ax2.set_xlabel("Pitch (Hz)")
ax2.set_ylabel("Number of frames")
ax2.set_title("Pitch distribution")
ax2.legend()

plt.tight_layout()
plt.savefig(BASE_DIR / "pitch_analysis.png")
print("Plot         : pitch_analysis.png")
