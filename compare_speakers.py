import argparse
from pathlib import Path

import numpy as np
import librosa
import librosa.display
import matplotlib.pyplot as plt

# The folder this script lives in (explained in analyze_audio.py)
BASE_DIR = Path(__file__).parent

# ---------------------------------------------------------------
# 0. Read the two files from the command line
# ---------------------------------------------------------------
#   python compare_speakers.py data/my_voice_clean.wav data/friend_clean.wav
#   python compare_speakers.py a.wav b.wav --names Manish Friend
# Tip: clean both files with preprocess.py first, so differences in silence
# and volume do not distort the comparison.
parser = argparse.ArgumentParser(description="Compare two speakers' voices side by side")
parser.add_argument("audio_a", type=Path, help="first speaker's file")
parser.add_argument("audio_b", type=Path, help="second speaker's file")
parser.add_argument("--names", nargs=2, metavar=("A", "B"), default=None,
                    help="names shown in the plot (default: file names)")
parser.add_argument("--out", type=Path, default=BASE_DIR / "speaker_compare.png",
                    help="where to save the plot (default: speaker_compare.png)")
parser.add_argument("--no-show", action="store_true",
                    help="do not open a plot window, only save the file")
args = parser.parse_args()

for p in (args.audio_a, args.audio_b):
    if not p.exists():
        parser.error(f"file not found: {p}")

names = args.names or [args.audio_a.stem, args.audio_b.stem]
SR = 22050


# ---------------------------------------------------------------
# 1. The full analysis of one file, in one function
# ---------------------------------------------------------------
# A function, because the same work has to be done twice. With copy-paste you
# would change one copy and forget the other. The function returns a
# dictionary holding everything about that speaker, by name.
def analyze(path):
    y, sr = librosa.load(path, sr=SR, mono=True)

    # Mel spectrogram (same as analyze_audio.py)
    mel_db = librosa.power_to_db(
        librosa.feature.melspectrogram(y=y, sr=sr, n_mels=80), ref=np.max
    )

    # Pitch (same as pitch.py)
    f0, _, _ = librosa.pyin(y, sr=sr,
                            fmin=librosa.note_to_hz("C2"), fmax=librosa.note_to_hz("C5"))
    f0_voiced = f0[~np.isnan(f0)]

    # Average spectrum: take the FFT of short frames (STFT) and average over
    # time. One FFT of the whole file (as in analyze_audio.py) would also work,
    # but two files of different length would then have different bins. With
    # STFT every frame is 2048 samples, so both speakers' bins land on the
    # same frequencies and can be compared directly.
    S = np.abs(librosa.stft(y, n_fft=2048))
    avg_spec = S.mean(axis=1)
    avg_spec_db = 20 * np.log10(avg_spec / avg_spec.max() + 1e-10)
    freqs = librosa.fft_frequencies(sr=sr, n_fft=2048)

    # Spectral centroid: the "centre of mass" of the spectrum. Higher = a
    # "brighter/sharper" voice (more high frequencies), lower = "deeper/darker".
    centroid = librosa.feature.spectral_centroid(S=S, sr=sr).mean()

    return {
        "y": y, "sr": sr, "mel_db": mel_db,
        "f0_voiced": f0_voiced,
        "freqs": freqs, "avg_spec_db": avg_spec_db,
        "duration": len(y) / sr,
        "median_f0": np.median(f0_voiced) if len(f0_voiced) else np.nan,
        "f0_range": np.percentile(f0_voiced, [5, 95]) if len(f0_voiced) else (np.nan, np.nan),
        "voiced_pct": 100 * len(f0_voiced) / len(f0),
        "centroid": centroid,
    }


print("Analyzing (pYIN takes a little while)...")
A = analyze(args.audio_a)
B = analyze(args.audio_b)

# ---------------------------------------------------------------
# 2. Table of numbers
# ---------------------------------------------------------------
print()
print(f"{'':22}{names[0]:>14}{names[1]:>14}")
print(f"{'Duration (sec)':22}{A['duration']:>14.2f}{B['duration']:>14.2f}")
print(f"{'Median pitch (Hz)':22}{A['median_f0']:>14.0f}{B['median_f0']:>14.0f}")
print(f"{'Pitch range 5-95% (Hz)':22}"
      f"{'%.0f-%.0f' % tuple(A['f0_range']):>14}{'%.0f-%.0f' % tuple(B['f0_range']):>14}")
print(f"{'Voiced frames (%)':22}{A['voiced_pct']:>14.0f}{B['voiced_pct']:>14.0f}")
print(f"{'Spectral centroid (Hz)':22}{A['centroid']:>14.0f}{B['centroid']:>14.0f}")

# ---------------------------------------------------------------
# 3. Plot: two columns on top (each speaker's waveform + mel),
#    full-width overlays of both below (pitch + spectrum)
# ---------------------------------------------------------------
fig = plt.figure(figsize=(12, 10))
grid = fig.add_gridspec(4, 2, height_ratios=[1, 1.4, 1.2, 1.2])
colors = ["tab:blue", "tab:orange"]

# Same waveform y-axis for both, so the volume difference is visible too
ylim = max(np.abs(A["y"]).max(), np.abs(B["y"]).max()) * 1.05
for col, (d, name, c) in enumerate(zip([A, B], names, colors)):
    ax = fig.add_subplot(grid[0, col])
    librosa.display.waveshow(d["y"], sr=d["sr"], ax=ax, color=c)
    ax.set_ylim(-ylim, ylim)
    ax.set_title(f"{name}: waveform")

    ax = fig.add_subplot(grid[1, col])
    img = librosa.display.specshow(d["mel_db"], sr=d["sr"], x_axis="time",
                                   y_axis="mel", ax=ax, vmin=-80, vmax=0)
    ax.set_title(f"{name}: mel spectrogram")
fig.colorbar(img, ax=ax, format="%+2.0f dB")

# Pitch histograms on one graph, so you can see directly whose pitch is higher.
# density=True: bar height is "share of frames", not "number of frames",
# so a long and a short recording compare fairly.
ax = fig.add_subplot(grid[2, :])
bins = np.linspace(60, 500, 45)
for d, name, c in zip([A, B], names, colors):
    ax.hist(d["f0_voiced"], bins=bins, alpha=0.5, density=True, color=c,
            label=f"{name} (median {d['median_f0']:.0f} Hz)")
    ax.axvline(d["median_f0"], color=c, linestyle="--")
ax.set_xlabel("Pitch (Hz)")
ax.set_ylabel("Share of frames (density)")
ax.set_title("Pitch distribution")
ax.legend()

# Average spectrum overlay
ax = fig.add_subplot(grid[3, :])
for d, name, c in zip([A, B], names, colors):
    ax.plot(d["freqs"][1:], d["avg_spec_db"][1:], color=c, linewidth=1.2, label=name)
ax.set_xscale("log")
ax.set_xlim(50, SR / 2)
ax.set_ylim(-90, 5)
ax.set_xlabel("Frequency (Hz)")
ax.set_ylabel("Level (dB)")
ax.set_title("Average spectrum (differences in timbre show up here)")
ax.legend()

plt.tight_layout()
plt.savefig(args.out)
print(f"\nPlot saved: {args.out}")
if not args.no_show:
    plt.show()
