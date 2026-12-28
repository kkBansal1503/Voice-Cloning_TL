"""Centralized configuration for Voice Cloning & Speech Synthesis Studio.

Loads optional environment variables via ``python-dotenv``, defines
project-root-safe paths, backend sample rates, supported languages, and
configuration validation without creating circular imports.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from pathlib import Path

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover - optional fallback if dotenv is missing
    load_dotenv = None

logger = logging.getLogger(__name__)

# Project root resolved safely relative to this file (never hardcoded).
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
DATA_DIR: Path = PROJECT_ROOT / "data"
OUTPUTS_DIR: Path = PROJECT_ROOT / "outputs"
ENV_FILE: Path = PROJECT_ROOT / ".env"

if load_dotenv is not None and ENV_FILE.is_file():
    load_dotenv(dotenv_path=ENV_FILE, override=False)

# Default model identifier for local Coqui XTTS-v2 synthesis.
DEFAULT_XTTS_MODEL: str = "tts_models/multilingual/multi-dataset/xtts_v2"
DEFAULT_BACKEND: str = "xtts_local"

# Allowed synthesis backends.
BACKEND_CHOICES: tuple[str, ...] = (
    "xtts_local",
    "remote_api",
    "gtts_fallback",
    "demo_passthrough",
)

# Required working sample rates per backend (Hz).
BACKEND_SAMPLE_RATES: dict[str, int] = {
    "xtts_local": 24000,
    "remote_api": 22050,
    "gtts_fallback": 22050,
    "demo_passthrough": 22050,
}

# Human-readable labels clearly distinguishing cloning vs TTS vs demo mode.
BACKEND_LABELS: dict[str, str] = {
    "xtts_local": "Local Coqui XTTS-v2 (Voice Cloning)",
    "remote_api": "Remote API Endpoint (Voice Cloning)",
    "gtts_fallback": "gTTS Fallback (Standard TTS — NOT Voice Cloning)",
    "demo_passthrough": "Demo Passthrough (Smoke Test — NOT Generated Speech)",
}

BACKEND_MODES: dict[str, str] = {
    "xtts_local": "voice_cloning",
    "remote_api": "voice_cloning",
    "gtts_fallback": "standard_tts",
    "demo_passthrough": "demo_passthrough",
}

# Supported languages mapped from display label -> ISO 639-1 code.
SUPPORTED_LANGUAGES: dict[str, str] = {
    "English": "en",
    "Hindi": "hi",
    "Spanish": "es",
    "French": "fr",
    "German": "de",
    "Italian": "it",
    "Portuguese": "pt",
    "Polish": "pl",
    "Turkish": "tr",
    "Russian": "ru",
    "Dutch": "nl",
    "Czech": "cs",
    "Arabic": "ar",
    "Chinese (Simplified)": "zh-cn",
    "Japanese": "ja",
    "Hungarian": "hu",
    "Korean": "ko",
}

# Subset officially supported by the gTTS fallback backend in this app.
GTTS_SUPPORTED_LANGUAGES: dict[str, str] = {
    "English": "en",
    "Hindi": "hi",
    "Spanish": "es",
    "French": "fr",
    "German": "de",
}

# Default DSP parameters.
DEFAULT_TOP_DB: int = 25
DEFAULT_N_FFT: int = 2048
DEFAULT_HOP_LENGTH: int = 512
DEFAULT_N_MELS: int = 80
DEFAULT_REMOTE_TIMEOUT: int = 60

# Default provenance metadata notes (metadata is NOT tamper-proof).
DEFAULT_PROVENANCE_AUTHOR: str = "Voice Cloning Studio"
DEFAULT_PROVENANCE_NOTE: str = "AI-generated audio — requires explicit speaker consent"


def _parse_bool(value: str | None, default: bool = False) -> bool:
    """Parse an environment boolean string safely."""
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _parse_int(value: str | None, default: int, minimum: int = 1) -> int:
    """Parse a positive integer from an environment variable safely."""
    if value is None or not value.strip():
        return default
    try:
        parsed = int(value.strip())
    except ValueError:
        logger.warning("Invalid integer %r in environment; using default %d.", value, default)
        return default
    if parsed < minimum:
        logger.warning("Value %d is below minimum %d; using default %d.", parsed, minimum, default)
        return default
    return parsed


def ensure_directories() -> None:
    """Create required runtime directories if they do not already exist."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)


def get_sample_rate_for_backend(backend: str) -> int:
    """Return the configured sample rate (Hz) for a given backend name."""
    if backend not in BACKEND_SAMPLE_RATES:
        valid = ", ".join(BACKEND_CHOICES)
        raise ValueError(f"Unsupported backend {backend!r}. Expected one of: {valid}.")
    return BACKEND_SAMPLE_RATES[backend]


@dataclass(frozen=True)
class AppSettings:
    """Validated runtime settings loaded from environment variables and defaults."""

    backend: str = DEFAULT_BACKEND
    xtts_model_name: str = DEFAULT_XTTS_MODEL
    remote_api_url: str = ""
    remote_api_key: str = ""
    remote_api_timeout: int = DEFAULT_REMOTE_TIMEOUT
    ffmpeg_bin_dir: str = ""
    coqui_tos_agreed: str = "1"
    hf_hub_disable_telemetry: str = "1"
    provenance_enabled: bool = True
    provenance_author: str = DEFAULT_PROVENANCE_AUTHOR
    provenance_note: str = DEFAULT_PROVENANCE_NOTE
    data_dir: Path = DATA_DIR
    outputs_dir: Path = OUTPUTS_DIR


def validate_settings(settings: AppSettings) -> list[str]:
    """Validate an :class:`AppSettings` instance and return non-fatal warnings.

    Raises:
        ValueError: If a critical configuration value is invalid.
    """
    warnings: list[str] = []

    if settings.backend not in BACKEND_CHOICES:
        valid = ", ".join(BACKEND_CHOICES)
        raise ValueError(f"Invalid TTS_BACKEND {settings.backend!r}. Choose one of: {valid}.")

    if not settings.xtts_model_name.strip():
        raise ValueError("XTTS_MODEL_NAME must not be empty.")

    if settings.remote_api_timeout <= 0:
        raise ValueError("REMOTE_API_TIMEOUT must be a positive integer.")

    if settings.backend == "remote_api" and not settings.remote_api_url.strip():
        warnings.append(
            "TTS_BACKEND is set to 'remote_api', but REMOTE_API_URL is empty. "
            "Configure a valid HTTPS/HTTP endpoint before generating audio."
        )

    if settings.ffmpeg_bin_dir and not Path(settings.ffmpeg_bin_dir).is_dir():
        warnings.append(
            f"Configured FFMPEG_BIN_DIR does not exist: {settings.ffmpeg_bin_dir}. "
            "Verify your FFmpeg shared DLL directory path."
        )

    return warnings


def get_settings(create_dirs: bool = False) -> AppSettings:
    """Load, build, and validate runtime settings from environment variables."""
    if create_dirs:
        ensure_directories()

    backend = os.getenv("TTS_BACKEND", DEFAULT_BACKEND).strip() or DEFAULT_BACKEND
    if backend not in BACKEND_CHOICES:
        logger.warning(
            "Unknown TTS_BACKEND=%r in environment; falling back to default %r.",
            backend,
            DEFAULT_BACKEND,
        )
        backend = DEFAULT_BACKEND

    settings = AppSettings(
        backend=backend,
        xtts_model_name=os.getenv("XTTS_MODEL_NAME", DEFAULT_XTTS_MODEL).strip()
        or DEFAULT_XTTS_MODEL,
        remote_api_url=os.getenv("REMOTE_API_URL", "").strip(),
        remote_api_key=os.getenv("REMOTE_API_KEY", "").strip(),
        remote_api_timeout=_parse_int(os.getenv("REMOTE_API_TIMEOUT"), DEFAULT_REMOTE_TIMEOUT),
        ffmpeg_bin_dir=os.getenv("FFMPEG_BIN_DIR", "").strip(),
        coqui_tos_agreed=os.getenv("COQUI_TOS_AGREED", "1").strip() or "1",
        hf_hub_disable_telemetry=os.getenv("HF_HUB_DISABLE_TELEMETRY", "1").strip() or "1",
        provenance_enabled=_parse_bool(os.getenv("PROVENANCE_ENABLED"), default=True),
        provenance_author=os.getenv("PROVENANCE_AUTHOR", DEFAULT_PROVENANCE_AUTHOR).strip()
        or DEFAULT_PROVENANCE_AUTHOR,
        provenance_note=os.getenv("PROVENANCE_NOTE", DEFAULT_PROVENANCE_NOTE).strip()
        or DEFAULT_PROVENANCE_NOTE,
        data_dir=DATA_DIR,
        outputs_dir=OUTPUTS_DIR,
    )

    for warning_msg in validate_settings(settings):
        logger.warning(warning_msg)

    return settings
