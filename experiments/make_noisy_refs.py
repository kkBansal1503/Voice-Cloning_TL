"""Make noisy versions of the 10 s reference clips, to test cloning from non-studio recordings.

Each condition starts from the clean 10 s reference of every speaker, adds one kind of damage,
then runs the studio's own reference clean-up (`voiceclone.audio_checks.prepare_reference`),
with or without its noise-reduction option, exactly as an upload would be treated.

Conditions:
  clean               no damage (control; same clean-up as the others)
  white20, white10    white noise at 20 dB and 10 dB signal-to-noise ratio
  babble10            5 other CMU ARCTIC speakers talking at once, 10 dB SNR
  reverb              synthetic room echo (exponential decay, RT60 about 0.6 s)
  white10_dn, babble10_dn, reverb_dn   the same damage, with the studio's noise reduction on

Writes <out_dir>/<condition>/<speaker>_ref10s.wav (16 kHz) and conditions.csv.

Usage:
    python experiments/make_noisy_refs.py <eval_set_dir> <cmu_arctic_dir> <out_dir>
"""
import csv
import sys
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
from scipy.signal import fftconvolve

from voiceclone.audio_checks import prepare_reference

SR = 16000
SEED = 2026
BABBLE_POOL = ["clb", "slt", "bdl", "rms", "ksp", "awb", "jmk"]
BABBLE_TALKERS = 5
BABBLE_IDS = [f"arctic_a{n:04d}" for n in range(200, 260)]  # far from the test and tuning sentences
RT60_S = 0.6
KINDS = [None, "white", "babble", "reverb"]

CONDITIONS = {  # name: (damage, snr_db, denoise)
    "clean": (None, None, False),
    "white20": ("white", 20, False),
    "white10": ("white", 10, False),
    "babble10": ("babble", 10, False),
    "reverb": ("reverb", None, False),
    "white10_dn": ("white", 10, True),
    "babble10_dn": ("babble", 10, True),
    "reverb_dn": ("reverb", None, True),
}


def rms(y):
    return float(np.sqrt(np.mean(y ** 2)) + 1e-12)


def at_snr(speech, noise, snr_db):
    """Scale noise so that speech power / noise power equals snr_db, and add it."""
    noise = noise[: len(speech)]
    return speech + noise * (rms(speech) / rms(noise)) / (10 ** (snr_db / 20))


def babble(arctic_dir, target, n, rng):
    """Sum of BABBLE_TALKERS other speakers, each a run of joined sentences at equal loudness."""
    others = [s for s in BABBLE_POOL if s != target]
    talkers = rng.choice(others, size=BABBLE_TALKERS, replace=False)
    mix = np.zeros(n, dtype=np.float64)
    for spk in talkers:
        parts, total = [], 0
        for i in rng.permutation(BABBLE_IDS):
            y, _ = librosa.load(Path(arctic_dir) / f"cmu_us_{spk}_arctic" / "wav" / f"{i}.wav", sr=SR)
            parts.append(y)
            total += len(y)
            if total >= n:
                break
        y = np.concatenate(parts)[:n]
        mix += y / rms(y)
    return mix


def room_impulse(rng, rt60=RT60_S):
    """Synthetic room response: a direct sound plus decaying random reflections (60 dB down at rt60)."""
    t = np.arange(int(rt60 * SR)) / SR
    tail = rng.standard_normal(len(t)) * 10 ** (-3 * t / rt60)
    ir = 0.5 * tail / np.sqrt(np.sum(tail ** 2))
    ir[0] = 1.0
    return ir


def damage(y, kind, snr_db, spk, arctic_dir, rng):
    if kind is None:
        return y
    if kind == "white":
        return at_snr(y, rng.standard_normal(len(y)), snr_db)
    if kind == "babble":
        return at_snr(y, babble(arctic_dir, spk, len(y), rng), snr_db)
    if kind == "reverb":
        wet = fftconvolve(y, room_impulse(rng))[: len(y)]
        return wet * rms(y) / rms(wet)
    raise ValueError(kind)


def main(eval_dir, arctic_dir, out_dir):
    eval_dir, out_dir = Path(eval_dir), Path(out_dir)
    refs = sorted((eval_dir / "refs").glob("*_ref10s.wav"))
    rows = []
    for name, (kind, snr_db, denoise) in CONDITIONS.items():
        (out_dir / name).mkdir(parents=True, exist_ok=True)
        for ref in refs:
            spk = ref.name.split("_")[0]
            # same random damage for the plain and noise-reduced version of a condition
            rng = np.random.default_rng([SEED, BABBLE_POOL.index(spk), KINDS.index(kind)])
            y, sr = sf.read(ref, dtype="float32")
            assert sr == SR, (ref, sr)
            noisy = np.clip(damage(y.astype(np.float64), kind, snr_db, spk, arctic_dir, rng), -1, 1)
            out = prepare_reference(noisy.astype(np.float32), denoise=denoise, sr=SR)
            sf.write(out_dir / name / ref.name, out, SR)
            rows.append([name, kind or "none", snr_db if snr_db is not None else "", denoise, spk,
                         round(len(out) / SR, 2)])
        print(name, "done", flush=True)
    with open(out_dir / "conditions.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["condition", "damage", "snr_db", "denoise", "speaker", "seconds"])
        w.writerows(rows)


if __name__ == "__main__":
    main(*sys.argv[1:4])
