"""Measure basic audio quality of a CMU ARCTIC speaker folder.

Usage:
    python scripts/dataset_quality.py <speaker_dir> <out_dir>

<speaker_dir> is an extracted folder such as cmu_us_clb_arctic (it holds wav/ and etc/).
Writes <out_dir>/<speaker>_files.csv (one row per clip) and <out_dir>/<speaker>_summary.json.
Files are read one at a time, so memory use stays small.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

FRAME = 0.025   # 25 ms analysis frame
HOP = 0.010     # 10 ms hop
SILENCE_DB = -40  # frames this far below the clip's loudest frame count as silence


def frame_db(x, sr):
    """RMS level of each short frame, in dB relative to full scale."""
    n, h = int(FRAME * sr), int(HOP * sr)
    if len(x) < n:
        return np.array([20 * np.log10(np.sqrt(np.mean(x ** 2)) + 1e-12)])
    frames = np.lib.stride_tricks.sliding_window_view(x, n)[::h]
    rms = np.sqrt(np.mean(frames ** 2, axis=1))
    return 20 * np.log10(rms + 1e-12)


def measure(path):
    info = sf.info(path)
    x, sr = sf.read(path, dtype="float32", always_2d=True)
    x = x[:, 0]
    db = frame_db(x, sr)
    voiced = db > db.max() + SILENCE_DB
    idx = np.flatnonzero(voiced)
    lead = idx[0] * HOP if idx.size else len(x) / sr
    trail = (len(db) - 1 - idx[-1]) * HOP if idx.size else 0.0
    noise_floor = float(np.percentile(db, 10))
    speech_level = float(np.percentile(db, 90))
    return {
        "file": path.name,
        "sample_rate": sr,
        "channels": info.channels,
        "subtype": info.subtype,
        "duration_s": len(x) / sr,
        "peak_dbfs": float(20 * np.log10(np.max(np.abs(x)) + 1e-12)),
        "rms_dbfs": float(20 * np.log10(np.sqrt(np.mean(x ** 2)) + 1e-12)),
        "clipped_frac": float(np.mean(np.abs(x) >= 0.999)),
        "lead_silence_s": float(lead),
        "trail_silence_s": float(trail),
        "noise_floor_db": noise_floor,
        "snr_est_db": speech_level - noise_floor,
    }


def main(speaker_dir, out_dir):
    speaker_dir, out_dir = Path(speaker_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    name = speaker_dir.name.replace("cmu_us_", "").replace("_arctic", "")
    wavs = sorted((speaker_dir / "wav").glob("*.wav"))
    rows = [measure(p) for p in wavs]
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / f"{name}_files.csv", index=False)

    prompts = speaker_dir / "etc" / "txt.done.data"
    n_prompts = sum(1 for _ in prompts.open(encoding="utf-8")) if prompts.exists() else None

    q = lambda c, p: round(float(df[c].quantile(p)), 2)
    summary = {
        "speaker": name,
        "n_clips": len(df),
        "n_transcripts": n_prompts,
        "total_minutes": round(df.duration_s.sum() / 60, 1),
        "sample_rates": sorted(df.sample_rate.unique().tolist()),
        "channels": sorted(df.channels.unique().tolist()),
        "subtypes": sorted(df.subtype.unique().tolist()),
        "duration_s": {"min": q("duration_s", 0), "median": q("duration_s", .5), "max": q("duration_s", 1)},
        "clips_5_to_10s": int(((df.duration_s >= 5) & (df.duration_s <= 10)).sum()),
        "rms_dbfs_median": q("rms_dbfs", .5),
        "peak_dbfs_max": q("peak_dbfs", 1),
        "clips_with_clipping": int((df.clipped_frac > 0).sum()),
        "noise_floor_db_median": q("noise_floor_db", .5),
        "snr_est_db": {"p10": q("snr_est_db", .1), "median": q("snr_est_db", .5)},
        "lead_silence_s_median": q("lead_silence_s", .5),
        "trail_silence_s_median": q("trail_silence_s", .5),
    }
    (out_dir / f"{name}_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
