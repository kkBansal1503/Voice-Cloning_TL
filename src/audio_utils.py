"""Reusable audio DSP utilities for Voice Cloning & Speech Synthesis Studio.

Provides safe audio decoding (WAV/MP3/OGG), mono conversion, resampling,
optional noise reduction and silence trimming, Mel-spectrogram computation,
PCM_16 WAV encoding, and optional lightweight provenance helpers.
"""

from __future__ import annotations

import io
import logging
import os
import struct
import tempfile
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

import librosa
import numpy as np
import soundfile as sf

try:
    import noisereduce as nr

    _NOISEREDUCE_AVAILABLE = True
except ImportError:  # pragma: no cover - handled gracefully when unavailable
    nr = None
    _NOISEREDUCE_AVAILABLE = False

logger = logging.getLogger(__name__)

# Supported input audio extensions probed during Librosa fallback decoding.
_FALLBACK_SUFFIXES: tuple[str, ...] = (".mp3", ".ogg", ".wav", ".flac")
# Minimum audio duration (seconds) required before applying stationary denoising.
_MIN_DENOISE_DURATION_SEC: float = 0.1
# RIFF LIST/INFO chunk tags for lightweight, non-tamper-proof WAV metadata.
_RIFF_MAGIC: bytes = b"RIFF"
_WAVE_MAGIC: bytes = b"WAVE"
_LIST_MAGIC: bytes = b"LIST"
_INFO_MAGIC: bytes = b"INFO"


class AudioProcessingError(ValueError):
    """Raised when audio input is invalid, unsupported, corrupted, or empty."""


@dataclass(frozen=True)
class ProvenanceMetadata:
    """Metadata describing how an audio artifact was produced.

    Note:
        Metadata stored in a WAV ``LIST/INFO`` chunk is **not tamper-proof**
        and can be stripped or modified by media editors or re-encoding tools.
    """

    backend: str
    note: str = "AI-generated audio — requires explicit speaker consent"
    author: str = "Voice Cloning Studio"
    language: str = ""
    model_name: str = ""
    timestamp_utc: str = field(
        default_factory=lambda: datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    )
    watermark_applied: bool = False

    def to_dict(self) -> dict[str, Any]:
        """Serialize metadata to a JSON-friendly dictionary."""
        return {
            "backend": self.backend,
            "mode_note": self.note,
            "author": self.author,
            "language": self.language,
            "model_name": self.model_name,
            "timestamp_utc": self.timestamp_utc,
            "watermark_applied": self.watermark_applied,
            "tamper_proof": False,
        }


def is_denoise_available() -> bool:
    """Return ``True`` if the optional ``noisereduce`` package is installed."""
    return _NOISEREDUCE_AVAILABLE


def _validate_sample_rate(sr: int, name: str = "sr") -> int:
    """Validate that a sample rate is a positive integer."""
    if isinstance(sr, bool) or not isinstance(sr, (int, np.integer)):
        raise AudioProcessingError(f"{name} must be a positive integer, got {type(sr).__name__}.")
    sr_int = int(sr)
    if sr_int <= 0:
        raise AudioProcessingError(f"{name} must be greater than zero, got {sr_int}.")
    return sr_int


def _to_mono_float32(y: np.ndarray, allow_silent: bool = True) -> np.ndarray:
    """Convert an audio array to finite 1-D ``float32`` mono samples."""
    if y is None:
        raise AudioProcessingError("Audio waveform cannot be None.")

    arr = np.asarray(y)
    if arr.size == 0:
        raise AudioProcessingError("Audio waveform is empty.")

    if arr.ndim == 0:
        raise AudioProcessingError("Audio waveform must be a 1-D or 2-D array.")

    if arr.ndim == 2:
        # Handle both (samples, channels) from SoundFile and (channels, samples) from Librosa.
        if arr.shape[0] <= 8 and arr.shape[1] > arr.shape[0]:
            mono = np.mean(arr, axis=0, dtype=np.float64)
        else:
            mono = np.mean(arr, axis=1, dtype=np.float64)
    elif arr.ndim > 2:
        raise AudioProcessingError(f"Unsupported waveform dimensions: {arr.ndim}D.")
    else:
        mono = arr.astype(np.float64, copy=False)

    if not np.all(np.isfinite(mono)):
        raise AudioProcessingError("Audio waveform contains NaN or infinite values.")

    mono_f32 = np.ascontiguousarray(mono, dtype=np.float32)

    if not allow_silent and float(np.max(np.abs(mono_f32))) == 0.0:
        raise AudioProcessingError("Audio waveform is completely silent.")

    return mono_f32


def _decode_with_soundfile(audio_bytes: bytes) -> tuple[np.ndarray, int]:
    """Attempt to decode audio bytes using SoundFile from an in-memory buffer."""
    with io.BytesIO(audio_bytes) as buf:
        data, sr = sf.read(buf, dtype="float32", always_2d=False)
    return np.asarray(data, dtype=np.float32), int(sr)


def _decode_with_librosa(audio_bytes: bytes) -> tuple[np.ndarray, int]:
    """Fallback decoder using Librosa with guaranteed temporary-file cleanup."""
    last_error: Exception | None = None
    for suffix in _FALLBACK_SUFFIXES:
        tmp_path: str | None = None
        try:
            with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp_file:
                tmp_file.write(audio_bytes)
                tmp_path = tmp_file.name
            data, sr = librosa.load(tmp_path, sr=None, mono=False)
            return np.asarray(data, dtype=np.float32), int(sr)
        except Exception as exc:
            last_error = exc
        finally:
            if tmp_path and os.path.exists(tmp_path):
                try:
                    os.unlink(tmp_path)
                except OSError:
                    logger.debug("Could not remove temporary decode file: %s", tmp_path)

    raise AudioProcessingError(
        "Could not decode audio bytes. Supported formats are WAV, MP3, and OGG. "
        "Ensure the file is not corrupted and that FFmpeg/libsndfile is available for MP3 decoding."
    ) from last_error


def _normalize_float32_bounds(y: np.ndarray) -> np.ndarray:
    """Scale waveform gently only if peak magnitude exceeds 1.0."""
    peak = float(np.max(np.abs(y))) if y.size else 0.0
    if peak > 1.0:
        y = y / peak
    return np.ascontiguousarray(np.clip(y, -1.0, 1.0), dtype=np.float32)


def bytes_to_mono_wav(audio_bytes: bytes, target_sr: int = 24000) -> tuple[np.ndarray, int]:
    """Decode WAV, MP3, or OGG bytes into a normalized mono ``float32`` waveform.

    Tries SoundFile first for fast, dependency-light decoding of WAV/OGG/FLAC,
    and falls back to Librosa for formats such as MP3 when needed.

    Args:
        audio_bytes: Raw encoded audio file bytes.
        target_sr: Target sample rate in Hz (default ``24000``).

    Returns:
        Tuple of ``(mono_waveform_float32, target_sr)``.

    Raises:
        AudioProcessingError: If input bytes are empty, invalid, corrupted,
            unsupported, or produce non-finite waveform values.
    """
    target_sr_int = _validate_sample_rate(target_sr, name="target_sr")

    if not isinstance(audio_bytes, (bytes, bytearray, memoryview)) or len(audio_bytes) == 0:
        raise AudioProcessingError("Audio input bytes are empty.")

    raw = bytes(audio_bytes)

    try:
        data, sr = _decode_with_soundfile(raw)
    except Exception as sf_exc:
        logger.debug("SoundFile decoding failed (%s); attempting Librosa fallback.", sf_exc)
        data, sr = _decode_with_librosa(raw)

    sr_int = _validate_sample_rate(sr, name="decoded_sr")
    mono = _to_mono_float32(data)

    if sr_int != target_sr_int:
        try:
            mono = librosa.resample(mono, orig_sr=sr_int, target_sr=target_sr_int)
        except Exception as exc:
            raise AudioProcessingError(
                f"Failed to resample audio from {sr_int} Hz to {target_sr_int} Hz."
            ) from exc

    mono = np.ascontiguousarray(mono, dtype=np.float32)
    if mono.size == 0 or not np.all(np.isfinite(mono)):
        raise AudioProcessingError("Decoded audio produced an empty or non-finite waveform.")

    return _normalize_float32_bounds(mono), target_sr_int


def clean_audio(
    y: np.ndarray,
    sr: int,
    denoise: bool = True,
    top_db: int = 25,
) -> np.ndarray:
    """Apply optional stationary noise reduction and safe silence trimming.

    Args:
        y: Input audio waveform (mono or multichannel).
        sr: Sample rate in Hz.
        denoise: Whether to apply stationary noise reduction via ``noisereduce``.
            If ``noisereduce`` is not installed, logs a warning and returns the
            safely trimmed signal without failing.
        top_db: Threshold in decibels below reference peak for silence trimming.
            Set to a very high value or disable trimming externally to keep all audio.

    Returns:
        Cleaned mono ``float32`` NumPy array (guaranteed non-empty).

    Raises:
        AudioProcessingError: If waveform or sample rate is invalid.
    """
    sr_int = _validate_sample_rate(sr)
    if isinstance(top_db, bool) or not isinstance(top_db, (int, float, np.number)) or top_db <= 0:
        raise AudioProcessingError(f"top_db must be a positive number, got {top_db!r}.")

    signal = _to_mono_float32(y)
    original_signal = signal.copy()

    # Optional stationary noise reduction (skipped for very short clips).
    duration_sec = signal.size / float(sr_int)
    if denoise:
        if not _NOISEREDUCE_AVAILABLE or nr is None:
            logger.warning(
                "Noise reduction requested, but 'noisereduce' is not installed. "
                "Proceeding with silence trimming only."
            )
        elif duration_sec < _MIN_DENOISE_DURATION_SEC:
            logger.debug(
                "Skipping noise reduction for very short audio (%.3fs < %.3fs).",
                duration_sec,
                _MIN_DENOISE_DURATION_SEC,
            )
        elif float(np.max(np.abs(signal))) > 0.0:
            try:
                denoised = nr.reduce_noise(y=signal, sr=sr_int, stationary=True)
                denoised_arr = np.asarray(denoised, dtype=np.float32)
                if denoised_arr.size > 0 and np.all(np.isfinite(denoised_arr)):
                    signal = denoised_arr
                else:
                    logger.warning(
                        "Noise reduction returned invalid samples; retaining original signal."
                    )
            except Exception as exc:
                logger.warning(
                    "Noise reduction failed (%s); retaining original signal.", exc
                )

    # Silence trimming with non-empty guard so silent/quiet audio never disappears.
    if signal.size > 0 and float(np.max(np.abs(signal))) > 0.0:
        try:
            trimmed, _ = librosa.effects.trim(signal, top_db=float(top_db))
            if trimmed.size > 0 and np.all(np.isfinite(trimmed)):
                signal = np.asarray(trimmed, dtype=np.float32)
            else:
                logger.info(
                    "Silence trimming removed all samples; preserving pre-trim waveform."
                )
        except Exception as exc:
            logger.warning("Silence trimming failed (%s); preserving pre-trim waveform.", exc)

    if signal.size == 0 or not np.all(np.isfinite(signal)):
        signal = original_signal

    return _normalize_float32_bounds(signal)


def compute_mel_db(
    y: np.ndarray,
    sr: int,
    n_fft: int = 2048,
    hop_length: int = 512,
    n_mels: int = 80,
) -> np.ndarray:
    """Compute a peak-referenced Mel-spectrogram in decibels.

    Args:
        y: Input audio waveform (mono or multichannel).
        sr: Sample rate in Hz.
        n_fft: FFT window size.
        hop_length: Number of samples between consecutive STFT frames.
        n_mels: Number of Mel frequency bins.

    Returns:
        2-D ``float32`` NumPy array of shape ``(n_mels, n_frames)``.

    Raises:
        AudioProcessingError: If waveform or spectrogram parameters are invalid.
    """
    sr_int = _validate_sample_rate(sr)
    if n_fft <= 0 or hop_length <= 0 or n_mels <= 0:
        raise AudioProcessingError("n_fft, hop_length, and n_mels must all be positive integers.")

    signal = _to_mono_float32(y)

    # Pad very short waveforms cleanly so STFT center padding never fails.
    effective_n_fft = int(n_fft)
    if signal.size < effective_n_fft:
        pad_width = effective_n_fft - signal.size
        signal = np.pad(signal, (0, pad_width), mode="constant")

    mel_power = librosa.feature.melspectrogram(
        y=signal,
        sr=sr_int,
        n_fft=effective_n_fft,
        hop_length=int(hop_length),
        n_mels=int(n_mels),
        power=2.0,
    )

    peak = float(np.max(mel_power)) if mel_power.size else 0.0
    if peak <= 0.0:
        mel_db = librosa.power_to_db(mel_power, ref=1.0)
    else:
        mel_db = librosa.power_to_db(mel_power, ref=peak)

    mel_db_f32 = np.asarray(mel_db, dtype=np.float32)
    if mel_db_f32.shape[0] != int(n_mels) or not np.all(np.isfinite(mel_db_f32)):
        raise AudioProcessingError("Computed Mel-spectrogram has invalid shape or values.")

    return mel_db_f32


def wav_bytes_from_array(y: np.ndarray, sr: int) -> bytes:
    """Encode a waveform as playable PCM_16 WAV bytes using SoundFile.

    Args:
        y: Input audio waveform (mono or multichannel).
        sr: Sample rate in Hz.

    Returns:
        Playable WAV file bytes encoded as ``PCM_16``.

    Raises:
        AudioProcessingError: If waveform or sample rate is invalid.
    """
    sr_int = _validate_sample_rate(sr)
    signal = _to_mono_float32(y)
    clipped = np.clip(signal, -1.0, 1.0).astype(np.float32, copy=False)

    buf = io.BytesIO()
    try:
        sf.write(buf, clipped, sr_int, format="WAV", subtype="PCM_16")
    except Exception as exc:
        raise AudioProcessingError(f"Failed to encode PCM_16 WAV bytes: {exc}") from exc

    return buf.getvalue()


def _pack_info_subchunk(tag: bytes, text: str) -> bytes:
    """Pack a single RIFF INFO subchunk with even-byte word alignment."""
    encoded = text.encode("utf-8", errors="replace") + b"\x00"
    padding = b"\x00" if len(encoded) % 2 == 1 else b""
    return tag + struct.pack("<I", len(encoded)) + encoded + padding


def embed_wav_provenance(wav_bytes: bytes, metadata: ProvenanceMetadata) -> bytes:
    """Append a standard RIFF ``LIST/INFO`` provenance chunk to PCM_16 WAV bytes.

    Preserves standard ``PCM_16`` playback compatibility across browsers,
    SoundFile, and media players.

    Warning:
        RIFF INFO metadata is strictly informational and **not tamper-proof**.
        It can be edited or stripped by audio converters and social platforms.
    """
    if len(wav_bytes) < 12 or wav_bytes[:4] != _RIFF_MAGIC or wav_bytes[8:12] != _WAVE_MAGIC:
        raise AudioProcessingError("Cannot embed provenance: input is not valid RIFF/WAVE bytes.")

    comment = (
        f"backend={metadata.backend}; "
        f"model={metadata.model_name or 'n/a'}; "
        f"lang={metadata.language or 'n/a'}; "
        f"watermark={metadata.watermark_applied}; "
        f"note={metadata.note}"
    )

    info_entries = b"".join(
        [
            _pack_info_subchunk(b"IART", metadata.author),
            _pack_info_subchunk(b"ISFT", f"VoiceCloningStudio/{metadata.backend}"),
            _pack_info_subchunk(b"ICRD", metadata.timestamp_utc),
            _pack_info_subchunk(b"ICMT", comment),
        ]
    )
    list_payload = _INFO_MAGIC + info_entries
    list_chunk = _LIST_MAGIC + struct.pack("<I", len(list_payload)) + list_payload

    combined = wav_bytes + list_chunk
    new_riff_size = len(combined) - 8
    return _RIFF_MAGIC + struct.pack("<I", new_riff_size) + combined[8:]


def read_wav_provenance(wav_bytes: bytes) -> dict[str, str]:
    """Read RIFF ``LIST/INFO`` metadata fields from WAV bytes if present."""
    if len(wav_bytes) < 12 or wav_bytes[:4] != _RIFF_MAGIC or wav_bytes[8:12] != _WAVE_MAGIC:
        return {}

    offset = 12
    length = len(wav_bytes)
    info: dict[str, str] = {}

    while offset + 8 <= length:
        chunk_id = wav_bytes[offset : offset + 4]
        chunk_size = struct.unpack("<I", wav_bytes[offset + 4 : offset + 8])[0]
        chunk_data_start = offset + 8
        chunk_data_end = chunk_data_start + chunk_size

        if chunk_data_end > length:
            break

        if chunk_id == _LIST_MAGIC and chunk_size >= 4:
            if wav_bytes[chunk_data_start : chunk_data_start + 4] == _INFO_MAGIC:
                sub_offset = chunk_data_start + 4
                while sub_offset + 8 <= chunk_data_end:
                    sub_id = wav_bytes[sub_offset : sub_offset + 4].decode("ascii", errors="replace")
                    sub_size = struct.unpack("<I", wav_bytes[sub_offset + 4 : sub_offset + 8])[0]
                    sub_start = sub_offset + 8
                    sub_end = sub_start + sub_size
                    if sub_end > chunk_data_end:
                        break
                    raw_val = wav_bytes[sub_start:sub_end].rstrip(b"\x00")
                    info[sub_id] = raw_val.decode("utf-8", errors="replace")
                    sub_offset = sub_end + (sub_size % 2)

        offset = chunk_data_end + (chunk_size % 2)

    return info


def apply_subtle_watermark(
    y: np.ndarray,
    sr: int,
    strength: float = 0.0015,
    freq_hz: float = 18500.0,
) -> np.ndarray:
    """Apply an optional, very quiet high-frequency sine tag to a copied waveform.

    Note:
        This is a lightweight educational provenance tag intended only for
        demonstration. It is **not** cryptographically secure, resilient to
        lossy compression, or tamper-proof. It never modifies the input array
        in place.
    """
    sr_int = _validate_sample_rate(sr)
    signal = _to_mono_float32(y).copy()

    if strength <= 0.0 or signal.size == 0:
        return signal

    nyquist = sr_int / 2.0
    # Clamp marker frequency safely inside the audible-upper / Nyquist boundary.
    safe_freq = min(float(freq_hz), nyquist * 0.85)
    t = np.arange(signal.size, dtype=np.float64) / float(sr_int)
    marker = float(strength) * np.sin(2.0 * np.pi * safe_freq * t)
    tagged = np.clip(signal.astype(np.float64) + marker, -1.0, 1.0)
    return np.ascontiguousarray(tagged, dtype=np.float32)


def export_wav_with_provenance(
    y: np.ndarray,
    sr: int,
    metadata: ProvenanceMetadata,
    embed_metadata: bool = True,
    apply_watermark: bool = False,
) -> tuple[bytes, dict[str, Any]]:
    """Encode a waveform to PCM_16 WAV bytes with optional provenance metadata.

    Never mutates the caller's original waveform array.
    """
    output_signal = _to_mono_float32(y).copy()
    watermark_used = False

    if apply_watermark:
        output_signal = apply_subtle_watermark(output_signal, sr)
        watermark_used = True

    wav_bytes = wav_bytes_from_array(output_signal, sr)

    effective_metadata = ProvenanceMetadata(
        backend=metadata.backend,
        note=metadata.note,
        author=metadata.author,
        language=metadata.language,
        model_name=metadata.model_name,
        timestamp_utc=metadata.timestamp_utc,
        watermark_applied=watermark_used,
    )

    if embed_metadata:
        wav_bytes = embed_wav_provenance(wav_bytes, effective_metadata)

    summary = effective_metadata.to_dict()
    summary["riff_metadata_embedded"] = embed_metadata
    return wav_bytes, summary
