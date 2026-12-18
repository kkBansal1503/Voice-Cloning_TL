"""Evaluate the AI watermark (audit M4): false alarms on real speech, and robustness to edits.

    python week4/evaluate_watermark.py false-alarms <cmu_arctic_dir> <out_csv>
        Runs the detector on every real CMU ARCTIC recording (none is watermarked).
    python week4/evaluate_watermark.py robustness <clones_dir> <out_csv>
        Watermarks each clone (<speaker>/ref10s/*.wav), applies common edits, and checks
        whether the mark and its 16-bit ID survive. Unmarked versions of the same edits are
        checked too, for false alarms.
Results are reported as counts (detected / total), not just percentages.
"""
import io
import sys
from pathlib import Path

import librosa
import numpy as np
import pandas as pd
import soundfile as sf

from voiceclone import watermark


def codec_roundtrip(y, sr, fmt, subtype, target_sr=None):
    """Encode to a lossy format in memory and decode again."""
    if target_sr and target_sr != sr:
        y, sr = librosa.resample(y, orig_sr=sr, target_sr=target_sr), target_sr
    buf = io.BytesIO()
    sf.write(buf, y, sr, format=fmt, subtype=subtype)
    buf.seek(0)
    out, out_sr = sf.read(buf, dtype="float32")
    return out, out_sr


def add_noise(y, snr_db, rng):
    noise = rng.standard_normal(y.size).astype(np.float32)
    return y + noise * np.sqrt(np.mean(y ** 2) / 10 ** (snr_db / 10) / np.mean(noise ** 2))


EDITS = {
    "unchanged": lambda y, sr, rng: (y, sr),
    "resample_16k": lambda y, sr, rng: (librosa.resample(y, orig_sr=sr, target_sr=16000), 16000),
    "mp3": lambda y, sr, rng: codec_roundtrip(y, sr, "MP3", "MPEG_LAYER_III"),
    "opus": lambda y, sr, rng: codec_roundtrip(y, sr, "OGG", "OPUS", target_sr=48000),
    "noise_30dB": lambda y, sr, rng: (add_noise(y, 30, rng), sr),
    "noise_20dB": lambda y, sr, rng: (add_noise(y, 20, rng), sr),
    "crop_1.5s": lambda y, sr, rng: (y[(s := int(rng.integers(0, max(1, len(y) - int(1.5 * sr))))): s + int(1.5 * sr)], sr),
    "speed_1.1x": lambda y, sr, rng: (librosa.effects.time_stretch(y, rate=1.1), sr),
}


def false_alarms(cmu_dir, out_csv):
    rows = []
    for wav in sorted(Path(cmu_dir).glob("cmu_us_*_arctic/wav/*.wav")):
        y, sr = sf.read(wav, dtype="float32")
        prob, _ = watermark.detect(y, sr)
        rows.append({"file": f"{wav.parts[-3]}/{wav.name}", "p": prob})
    df = pd.DataFrame(rows)
    df.to_csv(out_csv, index=False)
    n_fa = int((df.p > 0.5).sum())
    print(f"real recordings: {len(df)}, flagged as watermarked: {n_fa} ({n_fa / len(df) * 100:.2f}%), max p {df.p.max():.3f}")


def robustness(clones_dir, out_csv, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for clip in sorted(Path(clones_dir).glob("*/ref10s/*.wav")):
        y, sr = sf.read(clip, dtype="float32")
        marked = watermark.embed(y, sr)
        snr_db = 10 * np.log10(np.sum(y ** 2) / np.sum((marked - y) ** 2))
        for name, edit in EDITS.items():
            state = rng.bit_generator.state
            ym, srm = edit(marked, sr, rng)
            rng.bit_generator.state = state          # same random edit for the unmarked copy
            yp, srp = edit(y, sr, rng)
            p_m, id_ok = watermark.detect(ym, srm)
            p_p, _ = watermark.detect(yp, srp)
            rows.append({"clip": f"{clip.parts[-3]}/{clip.name}", "edit": name, "p_marked": p_m, "id_ok": id_ok, "p_plain": p_p,
                         "wm_snr_db": snr_db})
    df = pd.DataFrame(rows)
    df.to_csv(out_csv, index=False)
    n = df["clip"].nunique()
    snr = df.groupby("clip").wm_snr_db.first().median()
    print(f"clones: {n}, watermark SNR median {snr:.1f} dB")
    for name, g in df.groupby("edit", sort=False):
        # The detector always returns 16 bits, even when it finds no watermark, so an ID only
        # counts as read correctly when the watermark was also detected.
        print(f"{name:13} detected {int((g.p_marked > 0.5).sum()):3d}/{n} | ID correct {int(((g.p_marked > 0.5) & g.id_ok).sum()):3d}/{n} | "
              f"false alarms on unmarked {int((g.p_plain > 0.5).sum()):3d}/{n}")


if __name__ == "__main__":
    {"false-alarms": false_alarms, "robustness": robustness}[sys.argv[1]](*sys.argv[2:4])
