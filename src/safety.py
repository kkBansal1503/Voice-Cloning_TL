"""Responsible-AI safeguards: consent checks, audible watermark, and metadata disclosure."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from src.audio_utils import save_audio

DISCLOSURE_LIMITATION_NOTE = (
    "Disclosure files and audible chimes help communicate synthetic origin, "
    "but they can be removed or ignored and do not guarantee misuse prevention."
)


def require_consent(consent_confirmed: bool) -> None:
    """Ensure the user explicitly confirmed voice ownership or speaker permission."""
    if not consent_confirmed:
        raise ValueError(
            "Consent confirmation is required before cloning speech. "
            "Please confirm that you own this voice recording or have explicit permission."
        )


def _generate_chime(sample_rate: int, duration_sec: float = 0.35) -> np.ndarray:
    """Create a short, soft two-tone chime to mark synthetic audio output."""
    half = duration_sec / 2.0
    n_half = max(1, int(sample_rate * half))
    t = np.linspace(0.0, half, n_half, endpoint=False, dtype=np.float32)

    fade = np.minimum(1.0, np.linspace(0.0, 1.0, n_half, dtype=np.float32) * 8.0)
    fade *= np.minimum(1.0, np.linspace(1.0, 0.0, n_half, dtype=np.float32) * 8.0)

    tone_1 = 0.14 * np.sin(2.0 * np.pi * 660.0 * t) * fade
    tone_2 = 0.14 * np.sin(2.0 * np.pi * 880.0 * t) * fade
    pause = np.zeros(int(sample_rate * 0.08), dtype=np.float32)
    return np.concatenate([tone_1, tone_2, pause])


def add_audible_watermark(
    audio_path: str | Path,
    output_path: str | Path | None = None,
    position: str = "start",
) -> Path:
    """Add a brief audible chime at the start or end of a generated .wav clip."""
    src_path = Path(audio_path)
    if not src_path.is_file():
        raise FileNotFoundError(f"Generated audio file not found: {src_path}")
    if position not in {"start", "end"}:
        raise ValueError(f"position must be 'start' or 'end', got '{position}'.")

    audio, sr = sf.read(str(src_path), dtype="float32")
    chime = _generate_chime(sr)
    if audio.ndim == 2:
        chime = np.repeat(chime[:, None], audio.shape[1], axis=1)

    combined = (
        np.concatenate([chime, audio], axis=0)
        if position == "start"
        else np.concatenate([audio, chime], axis=0)
    )
    target = src_path if output_path is None else Path(output_path)
    return save_audio(combined, sr, target)


def embed_wav_disclosure(
    audio_path: str | Path,
    model_name: str,
    language: str,
    audible_watermark: bool = False,
    consent_confirmed: bool = True,
) -> Path:
    """Write a JSON sidecar disclosure file alongside the generated audio clip."""
    wav_path = Path(audio_path)
    if not wav_path.is_file():
        raise FileNotFoundError(f"Generated audio file not found: {wav_path}")

    disclosure_path = wav_path.with_suffix(".disclosure.json")
    payload: dict[str, Any] = {
        "ai_generated": True,
        "audio_file": wav_path.name,
        "model": model_name,
        "language": language,
        "consent_confirmed": bool(consent_confirmed),
        "audible_watermark": bool(audible_watermark),
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "notice": "Synthesized speech generated for authorized, responsible use only.",
        "limitations": DISCLOSURE_LIMITATION_NOTE,
    }
    disclosure_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return disclosure_path


def read_wav_disclosure(disclosure_path: str | Path) -> dict[str, Any]:
    """Load and parse a generated disclosure JSON sidecar."""
    path = Path(disclosure_path)
    if not path.is_file():
        raise FileNotFoundError(f"Disclosure file not found: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def build_disclosure_summary(
    audible_watermark: bool,
    disclosure_path: Path,
) -> str:
    """Format a concise responsible-AI status string for UI display."""
    wm_state = "enabled (intro chime)" if audible_watermark else "off"
    return (
        f"Safeguards: consent confirmed | audible watermark={wm_state} | "
        f"disclosure={disclosure_path.name}"
    )
