"""Core reusable package for Voice Cloning & Speech Synthesis Studio."""

from __future__ import annotations

from src.audio_utils import (
    AudioProcessingError,
    ProvenanceMetadata,
    apply_subtle_watermark,
    bytes_to_mono_wav,
    clean_audio,
    compute_mel_db,
    embed_wav_provenance,
    export_wav_with_provenance,
    is_denoise_available,
    read_wav_provenance,
    wav_bytes_from_array,
)

__all__ = [
    "AudioProcessingError",
    "ProvenanceMetadata",
    "apply_subtle_watermark",
    "bytes_to_mono_wav",
    "clean_audio",
    "compute_mel_db",
    "embed_wav_provenance",
    "export_wav_with_provenance",
    "is_denoise_available",
    "read_wav_provenance",
    "wav_bytes_from_array",
]
