"""Build the Week 2 evaluation set from CMU ARCTIC.

For each speaker it writes:
  refs/<spk>_ref<N>s.wav   reference audio of about N seconds (N = 3, 6, 10), made by
                           joining consecutive 'b' clips with short pauses
  real/<spk>_<id>.wav      the speaker's real recording of each test sentence
and one shared tests.csv (id, text) with test sentences that no reference uses.

Usage:
    python week2/build_eval_set.py <cmu_arctic_dir> <out_dir> [--dev] [speaker ...]
(default speakers: clb slt bdl rms; the accented set uses ksp awb jmk)
--dev builds a tuning set instead: the next N_DEV sentences after the test sentences, so settings
can be chosen without looking at the test sentences. The references are the same.
"""
import csv
import re
import sys
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

SPEAKERS = ["clb", "slt", "bdl", "rms"]
SR = 16000
REF_SECONDS = [3, 6, 10]
N_TESTS = 30
N_DEV = 20
TARGET_RMS_DB = -20.0   # every clip is scaled to this loudness
GAP_S = 0.15            # pause inserted between joined clips
SKIP = {"arctic_a0507"}  # bdl has no transcript for this clip


def read_transcripts(spk_dir):
    pat = re.compile(r'^\( (\S+) "(.*)" \)$')
    out = {}
    for line in (spk_dir / "etc" / "txt.done.data").read_text(encoding="utf-8").splitlines():
        m = pat.match(line.strip())
        if m:
            out[m.group(1)] = m.group(2)
    return out


def load_clean(path):
    y, _ = librosa.load(path, sr=SR, mono=True)
    y, _ = librosa.effects.trim(y, top_db=35)
    rms = np.sqrt(np.mean(y ** 2)) + 1e-9
    y = y * (10 ** (TARGET_RMS_DB / 20) / rms)
    return np.clip(y, -1, 1).astype(np.float32)


def build_reference(spk_dir, seconds):
    """Join 'b' clips in order until the total reaches the target length."""
    parts, total, used = [], 0.0, []
    gap = np.zeros(int(GAP_S * SR), dtype=np.float32)
    for wav in sorted((spk_dir / "wav").glob("arctic_b*.wav")):
        y = load_clean(wav)
        if parts:
            parts.append(gap)
        parts.append(y)
        used.append(wav.stem)
        total = sum(len(p) for p in parts) / SR
        if total >= seconds:
            break
    return np.concatenate(parts), used


def main(arctic_dir, out_dir, speakers=None, dev=False):
    arctic_dir, out_dir = Path(arctic_dir), Path(out_dir)
    speakers = speakers or SPEAKERS
    (out_dir / "refs").mkdir(parents=True, exist_ok=True)
    (out_dir / "real").mkdir(parents=True, exist_ok=True)

    texts = {s: read_transcripts(arctic_dir / f"cmu_us_{s}_arctic") for s in speakers}
    common = sorted(set.intersection(*(set(t) for t in texts.values())) - SKIP)
    a_ids = [i for i in common if i.startswith("arctic_a")]
    tests = a_ids[N_TESTS:N_TESTS + N_DEV] if dev else a_ids[:N_TESTS]

    with open(out_dir / "tests.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "text"])
        for i in tests:
            w.writerow([i, texts[speakers[0]][i]])

    manifest = []
    for s in speakers:
        spk_dir = arctic_dir / f"cmu_us_{s}_arctic"
        for sec in REF_SECONDS:
            y, used = build_reference(spk_dir, sec)
            sf.write(out_dir / "refs" / f"{s}_ref{sec}s.wav", y, SR)
            manifest.append([s, sec, round(len(y) / SR, 2), " ".join(used)])
        for i in tests:
            sf.write(out_dir / "real" / f"{s}_{i}.wav", load_clean(spk_dir / "wav" / f"{i}.wav"), SR)

    with open(out_dir / "refs_manifest.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["speaker", "target_s", "actual_s", "clips"])
        w.writerows(manifest)
    for row in manifest:
        print(row)
    print(f"{len(tests)} test sentences:", tests)


if __name__ == "__main__":
    rest = sys.argv[3:]
    main(sys.argv[1], sys.argv[2], [a for a in rest if a != "--dev"] or None, dev="--dev" in rest)
