"""Week 1 audio analyzer: waveform, FFT spectrum, Mel-spectrogram and pitch.

Single clip:
    python week1/analyze.py single <file.wav> --out figures/

Compare speakers saying the same sentence:
    python week1/analyze.py compare <a.wav> <b.wav> ... --labels clb slt ... --out figures/
"""
import argparse
from pathlib import Path

import librosa
import librosa.display
import matplotlib

matplotlib.use("Agg")  # write image files, no window
import matplotlib.pyplot as plt
import numpy as np

SR = 16000      # CMU ARCTIC sample rate; every clip is loaded at this rate
N_FFT = 1024    # FFT window: 64 ms at 16 kHz
HOP = 256       # step between windows: 16 ms
N_MELS = 80     # Mel bands, the same count most TTS models use
FMIN, FMAX = 60, 400  # pitch search range in Hz, covers male and female speech


def load(path):
    y, _ = librosa.load(path, sr=SR, mono=True)
    return y


def fft_spectrum(y):
    """Magnitude of the FFT of the whole clip, in dB, with its frequency axis."""
    mag = np.abs(np.fft.rfft(y * np.hanning(len(y))))
    freqs = np.fft.rfftfreq(len(y), d=1 / SR)
    return freqs, 20 * np.log10(mag / mag.max() + 1e-10)


def mel_db(y):
    """Mel-spectrogram in dB: short FFTs over time, grouped into Mel bands."""
    m = librosa.feature.melspectrogram(y=y, sr=SR, n_fft=N_FFT, hop_length=HOP, n_mels=N_MELS)
    return librosa.power_to_db(m, ref=np.max)


def pitch(y):
    """Fundamental frequency (F0) per frame using pYIN; NaN where the frame is unvoiced."""
    f0, voiced, _ = librosa.pyin(y, fmin=FMIN, fmax=FMAX, sr=SR, frame_length=N_FFT, hop_length=HOP)
    times = librosa.times_like(f0, sr=SR, hop_length=HOP)
    return times, f0


def features(y):
    """A few numbers that describe a voice."""
    _, f0 = pitch(y)
    centroid = librosa.feature.spectral_centroid(y=y, sr=SR, n_fft=N_FFT, hop_length=HOP)
    return {
        "duration_s": len(y) / SR,
        "f0_median_hz": float(np.nanmedian(f0)),
        "f0_range_hz": float(np.nanpercentile(f0, 95) - np.nanpercentile(f0, 5)),
        "voiced_frac": float(np.mean(~np.isnan(f0))),
        "centroid_hz": float(np.median(centroid)),
    }


def plot_single(path, out_dir):
    y = load(path)
    t = np.arange(len(y)) / SR
    freqs, spec = fft_spectrum(y)
    S = mel_db(y)
    pt, f0 = pitch(y)

    fig, ax = plt.subplots(4, 1, figsize=(11, 11), constrained_layout=True)
    ax[0].plot(t, y, lw=0.5)
    ax[0].set(title=f"Waveform: {Path(path).name}", xlabel="Time (s)", ylabel="Amplitude", xlim=(0, t[-1]))

    ax[1].plot(freqs, spec, lw=0.6)
    ax[1].set(title="FFT magnitude spectrum (whole clip)", xlabel="Frequency (Hz)", ylabel="dB", xlim=(0, SR / 2), ylim=(-100, 0))

    img = librosa.display.specshow(S, sr=SR, hop_length=HOP, x_axis="time", y_axis="mel", ax=ax[2])
    ax[2].set(title=f"Mel-spectrogram ({N_MELS} bands)")
    fig.colorbar(img, ax=ax[2], format="%+.0f dB")

    ax[3].plot(pt, f0, ".", ms=3)
    ax[3].set(title="Pitch (F0, pYIN)", xlabel="Time (s)", ylabel="Hz", xlim=(0, t[-1]), ylim=(FMIN, FMAX))

    out = Path(out_dir) / f"{Path(path).stem}_analysis.png"
    fig.savefig(out, dpi=120)
    plt.close(fig)
    return out


def plot_compare(paths, labels, out_dir):
    clips = [load(p) for p in paths]
    n = len(clips)
    fig, ax = plt.subplots(n + 1, 1, figsize=(11, 3 * n + 3), constrained_layout=True)
    rows = []
    for i, (y, lab) in enumerate(zip(clips, labels)):
        librosa.display.specshow(mel_db(y), sr=SR, hop_length=HOP, x_axis="time", y_axis="mel", ax=ax[i])
        pt, f0 = pitch(y)
        ax[i].plot(pt, f0, color="w", lw=1.2)  # pitch drawn on top; Mel axis is in Hz
        ax[i].set(title=f"{lab}: Mel-spectrogram with pitch (white)")
        f = features(y)
        rows.append((lab, f))
        ax[n].hist(f0[~np.isnan(f0)], bins=40, range=(FMIN, FMAX), alpha=0.5, label=lab)
    ax[n].set(title="Pitch distribution", xlabel="F0 (Hz)", ylabel="Frames")
    ax[n].legend()

    out = Path(out_dir) / "compare_speakers.png"
    fig.savefig(out, dpi=110)
    plt.close(fig)

    header = f"{'speaker':8} {'dur s':>6} {'F0 med':>7} {'F0 range':>9} {'voiced':>7} {'centroid':>9}"
    lines = [header] + [
        f"{lab:8} {f['duration_s']:6.2f} {f['f0_median_hz']:7.1f} {f['f0_range_hz']:9.1f} {f['voiced_frac']:7.2f} {f['centroid_hz']:9.0f}"
        for lab, f in rows
    ]
    (Path(out_dir) / "compare_speakers.txt").write_text("\n".join(lines) + "\n")
    return out, "\n".join(lines)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("single")
    s.add_argument("wav")
    s.add_argument("--out", default="figures")
    c = sub.add_parser("compare")
    c.add_argument("wavs", nargs="+")
    c.add_argument("--labels", nargs="+")
    c.add_argument("--out", default="figures")
    a = p.parse_args()
    Path(a.out).mkdir(parents=True, exist_ok=True)

    if a.cmd == "single":
        print(plot_single(a.wav, a.out))
    else:
        labels = a.labels or [Path(w).stem for w in a.wavs]
        out, table = plot_compare(a.wavs, labels, a.out)
        print(out)
        print(table)


if __name__ == "__main__":
    main()
