"""Week 4: Multi-format audio/video extraction helper (MP4/MOV/MP3/M4A -> mono PCM WAV)."""

from pathlib import Path
import shutil
import subprocess
from typing import Optional

from audio_io import load_wav, save_wav

DIRECT_WAV_EXTS = {".wav"}


def has_ffmpeg() -> bool:
    """Return True if the `ffmpeg` binary is available on PATH."""
    return shutil.which("ffmpeg") is not None


def extract_audio_from_media(
    input_path: str,
    output_wav: str,
    start_sec: float = 0.0,
    duration_sec: Optional[float] = 12.0,
    sr: int = 22050,
) -> Path:
    """
    Convert any video or audio file (.mp4, .mov, .mp3, .m4a, .wav) into a clean
    mono 16-bit PCM WAV clip at `sr` Hz suitable for reference voice cloning.
    """
    src = Path(input_path)
    if not src.exists():
        raise FileNotFoundError(f"Media file not found: {input_path}")

    dst = Path(output_wav)
    dst.parent.mkdir(parents=True, exist_ok=True)

    # Fast pure-Python path when input is already a WAV file and no clipping is requested
    if src.suffix.lower() in DIRECT_WAV_EXTS:
        sig, loaded_sr = load_wav(str(src), target_sr=sr)
        start_idx = max(0, int(round(start_sec * loaded_sr)))
        if duration_sec is not None and duration_sec > 0:
            end_idx = min(len(sig), start_idx + int(round(duration_sec * loaded_sr)))
            sig = sig[start_idx:end_idx]
        else:
            sig = sig[start_idx:]
        return save_wav(str(dst), sig, sr=loaded_sr)

    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        raise RuntimeError(
            f"Extracting audio from '{src.suffix}' requires `ffmpeg`. "
            "Install ffmpeg (e.g., `brew install ffmpeg` or run in Google Colab) or pass a .wav file."
        )

    cmd = [ffmpeg_bin, "-y", "-i", str(src)]
    if start_sec > 0:
        cmd.extend(["-ss", f"{start_sec:.2f}"])
    if duration_sec is not None and duration_sec > 0:
        cmd.extend(["-t", f"{duration_sec:.2f}"])
    cmd.extend(["-vn", "-ac", "1", "-ar", str(sr), "-sample_fmt", "s16", str(dst), "-loglevel", "error"])
    subprocess.run(cmd, check=True)
    return dst
