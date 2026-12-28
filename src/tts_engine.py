"""Modular speech synthesis and voice cloning engine.

Supports four explicitly selected backends without silent fallback:
  - ``xtts_local``       : Local Coqui XTTS-v2 zero-shot voice cloning (24000 Hz)
  - ``remote_api``       : Remote HTTP voice cloning endpoint (22050 Hz)
  - ``gtts_fallback``    : Standard gTTS TTS — NOT voice cloning (22050 Hz)
  - ``demo_passthrough`` : Smoke-test reference copy — NOT speech synthesis (22050 Hz)

Safe environment defaults and optional Windows FFmpeg DLL directory handling
are configured before any heavy audio/model dependency is imported.
"""

from __future__ import annotations

import logging
import os
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# Set safe defaults BEFORE importing heavy audio or model libraries.
os.environ.setdefault("COQUI_TOS_AGREED", "1")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

# Keep Windows os.add_dll_directory() handles alive for the process lifetime.
_DLL_DIRECTORY_HANDLES: list[Any] = []
_REGISTERED_DLL_DIRS: set[str] = set()

logger = logging.getLogger(__name__)


def _configure_ffmpeg_dll_directory() -> tuple[bool, str]:
    """Register ``FFMPEG_BIN_DIR`` on Windows if configured and valid.

    Returns:
        Tuple of ``(registered_or_active, status_message)``.
    """
    raw_dir = os.getenv("FFMPEG_BIN_DIR", "").strip()
    if not raw_dir:
        return False, "FFMPEG_BIN_DIR is not set."

    dll_path = Path(raw_dir).expanduser()
    if not dll_path.is_dir():
        msg = f"Configured FFMPEG_BIN_DIR does not exist: {dll_path}"
        logger.warning(msg)
        return False, msg

    if os.name != "nt":
        return False, "os.add_dll_directory() is only used on Windows."

    resolved = str(dll_path.resolve())
    if resolved in _REGISTERED_DLL_DIRS:
        return True, f"FFmpeg DLL directory already registered: {resolved}"

    add_dll_dir = getattr(os, "add_dll_directory", None)
    if add_dll_dir is None:
        return False, "This Python environment does not support os.add_dll_directory()."

    try:
        handle = add_dll_dir(resolved)
        _DLL_DIRECTORY_HANDLES.append(handle)
        _REGISTERED_DLL_DIRS.add(resolved)
        logger.info("Registered Windows FFmpeg DLL directory: %s", resolved)
        return True, f"Registered FFmpeg DLL directory: {resolved}"
    except OSError as exc:
        msg = f"Failed to register FFmpeg DLL directory '{resolved}': {exc}"
        logger.warning(msg)
        return False, msg


# Configure DLL search path early before downstream imports.
_FFMPEG_DLL_STATUS = _configure_ffmpeg_dll_directory()

import librosa  # noqa: E402
import numpy as np  # noqa: E402
import requests  # noqa: E402

from config.settings import (  # noqa: E402
    BACKEND_CHOICES,
    BACKEND_LABELS,
    BACKEND_MODES,
    DEFAULT_REMOTE_TIMEOUT,
    DEFAULT_XTTS_MODEL,
    GTTS_SUPPORTED_LANGUAGES,
    SUPPORTED_LANGUAGES,
    get_sample_rate_for_backend,
    get_settings,
)
from src.audio_utils import (  # noqa: E402
    AudioProcessingError,
    bytes_to_mono_wav,
    wav_bytes_from_array,
)

WINDOWS_FFMPEG_GUIDANCE = (
    "Windows TorchCodec / FFmpeg troubleshooting steps:\n"
    "1. Verify that a shared FFmpeg build is installed.\n"
    "2. Set FFMPEG_BIN_DIR in your .env file to the folder containing avcodec-*.dll.\n"
    "3. Confirm the required shared DLL files exist inside that folder.\n"
    "4. Restart your VS Code terminal so environment changes take effect.\n"
    "5. Verify that your PyTorch, TorchAudio, and TorchCodec versions are compatible."
)


class TTSEngineError(RuntimeError):
    """Base exception for synthesis engine errors."""


class BackendUnavailableError(TTSEngineError):
    """Raised when a requested backend or its dependencies are unavailable."""


class InvalidInputError(TTSEngineError):
    """Raised when text, language, endpoint, or reference audio is invalid."""


class SynthesisFailedError(TTSEngineError):
    """Raised when speech synthesis fails during generation."""


@dataclass
class SynthesisResult:
    """Standardized result returned by :meth:`VoiceCloneEngine.synthesize`."""

    audio: np.ndarray
    sample_rate: int
    backend: str
    mode: str
    device: str
    warnings: list[str] = field(default_factory=list)


def check_torch_cuda_status() -> dict[str, Any]:
    """Inspect PyTorch and CUDA availability without downloading models."""
    info: dict[str, Any] = {
        "torch_installed": False,
        "torch_version": None,
        "cuda_available": False,
        "cuda_version": None,
        "device_name": None,
        "selected_device": "cpu",
    }
    try:
        import torch

        info["torch_installed"] = True
        info["torch_version"] = str(torch.__version__)
        info["cuda_version"] = torch.version.cuda
        if torch.cuda.is_available():
            info["cuda_available"] = True
            info["selected_device"] = "cuda"
            try:
                info["device_name"] = str(torch.cuda.get_device_name(0))
            except Exception:
                info["device_name"] = "CUDA device 0"
    except ImportError:
        pass
    except Exception as exc:
        logger.warning("Could not query PyTorch CUDA status: %s", exc)
    return info


def get_ffmpeg_dll_status() -> tuple[bool, str]:
    """Return the latest Windows FFmpeg DLL registration status."""
    return _FFMPEG_DLL_STATUS


def _is_torchcodec_or_ffmpeg_error(exc: Exception) -> bool:
    """Detect common Windows TorchCodec/FFmpeg shared-library failures."""
    text = str(exc).lower()
    keywords = ("torchcodec", "ffmpeg", "avcodec", "avformat", "avutil", "dll", "libtorchcodec")
    return any(keyword in text for keyword in keywords)


def _validate_and_prepare_waveform(audio: np.ndarray, sr: int) -> np.ndarray:
    """Validate and coerce waveform to finite 1-D ``float32`` mono samples."""
    if isinstance(sr, bool) or not isinstance(sr, (int, np.integer)) or int(sr) <= 0:
        raise InvalidInputError(f"Invalid sample rate: {sr!r}. Expected a positive integer.")

    if audio is None:
        raise InvalidInputError("Reference audio waveform cannot be None.")

    arr = np.asarray(audio)
    if arr.size == 0:
        raise InvalidInputError("Reference audio waveform is empty.")

    if arr.ndim == 2:
        if arr.shape[0] <= 8 and arr.shape[1] > arr.shape[0]:
            arr = np.mean(arr, axis=0)
        else:
            arr = np.mean(arr, axis=1)
    elif arr.ndim != 1:
        raise InvalidInputError(f"Expected 1-D mono waveform, got {arr.ndim}-D array.")

    if not np.all(np.isfinite(arr)):
        raise InvalidInputError("Audio waveform contains NaN or infinite values.")

    arr_f32 = np.ascontiguousarray(arr, dtype=np.float32)
    peak = float(np.max(np.abs(arr_f32)))
    if peak > 1.0:
        arr_f32 = np.ascontiguousarray(arr_f32 / peak, dtype=np.float32)
    return np.clip(arr_f32, -1.0, 1.0).astype(np.float32, copy=False)


class VoiceCloneEngine:
    """Unified, lazy-loading voice cloning and speech synthesis engine.

    This class never silently switches backends when the requested backend fails.
    """

    def __init__(
        self,
        backend: str | None = None,
        model_name: str | None = None,
        remote_url: str | None = None,
        remote_api_key: str | None = None,
        remote_timeout: int | None = None,
        device: str | None = None,
    ) -> None:
        settings = get_settings(create_dirs=False)

        chosen_backend = (backend or settings.backend).strip()
        if chosen_backend not in BACKEND_CHOICES:
            valid = ", ".join(BACKEND_CHOICES)
            raise InvalidInputError(
                f"Unsupported backend {chosen_backend!r}. Expected one of: {valid}."
            )

        self.backend: str = chosen_backend
        self.model_name: str = (model_name or settings.xtts_model_name or DEFAULT_XTTS_MODEL).strip()
        self.remote_url: str = (
            remote_url if remote_url is not None else settings.remote_api_url
        ).strip()
        self._remote_api_key: str = (
            remote_api_key if remote_api_key is not None else settings.remote_api_key
        ).strip()
        self.remote_timeout: int = int(
            remote_timeout if remote_timeout is not None else settings.remote_api_timeout
        )
        if self.remote_timeout <= 0:
            self.remote_timeout = DEFAULT_REMOTE_TIMEOUT

        self.sample_rate: int = get_sample_rate_for_backend(self.backend)
        self.mode: str = BACKEND_MODES[self.backend]
        self.label: str = BACKEND_LABELS[self.backend]

        self._requested_device: str | None = device.strip().lower() if device else None
        self._active_device: str = "cpu"
        self._xtts_model: Any = None

    @property
    def active_device(self) -> str:
        """Return the device actually in use (``cuda``, ``cpu``, ``remote``, or ``local``)."""
        if self.backend == "remote_api":
            return "remote"
        if self.backend in {"gtts_fallback", "demo_passthrough"}:
            return "cpu"
        return self._active_device

    def describe_runtime(self) -> dict[str, Any]:
        """Return safe, credential-free metadata about this engine instance."""
        dll_ok, dll_msg = get_ffmpeg_dll_status()
        cuda_info = check_torch_cuda_status()
        return {
            "backend": self.backend,
            "label": self.label,
            "mode": self.mode,
            "sample_rate": self.sample_rate,
            "model_name": self.model_name if self.backend == "xtts_local" else "",
            "remote_url_configured": bool(self.remote_url),
            "remote_api_key_configured": bool(self._remote_api_key),
            "xtts_loaded": self._xtts_model is not None,
            "active_device": self.active_device,
            "cuda_available": cuda_info["cuda_available"],
            "torch_version": cuda_info["torch_version"],
            "device_name": cuda_info["device_name"],
            "ffmpeg_dll_registered": dll_ok,
            "ffmpeg_dll_message": dll_msg,
        }

    def _resolve_language_code(self, language: str) -> str:
        """Normalize a language display name or ISO code and validate support."""
        raw = (language or "").strip()
        if not raw:
            raise InvalidInputError("Language must not be empty.")

        # Exact code match (case-insensitive) or display-name match.
        lower_raw = raw.lower()
        for name, code in SUPPORTED_LANGUAGES.items():
            if lower_raw == name.lower() or lower_raw == code.lower():
                if self.backend == "gtts_fallback" and code not in GTTS_SUPPORTED_LANGUAGES.values():
                    supported = ", ".join(
                        f"{k} ({v})" for k, v in GTTS_SUPPORTED_LANGUAGES.items()
                    )
                    raise InvalidInputError(
                        f"Language '{raw}' is not supported by gtts_fallback. "
                        f"Supported gTTS languages: {supported}."
                    )
                return code

        if self.backend == "gtts_fallback":
            supported = ", ".join(f"{k} ({v})" for k, v in GTTS_SUPPORTED_LANGUAGES.items())
            raise InvalidInputError(
                f"Unsupported language '{raw}' for gtts_fallback. Supported: {supported}."
            )

        supported_xtts = ", ".join(f"{k} ({v})" for k, v in SUPPORTED_LANGUAGES.items())
        raise InvalidInputError(
            f"Unsupported language '{raw}'. Supported languages: {supported_xtts}."
        )

    def _load_xtts_model(self) -> tuple[Any, str, list[str]]:
        """Lazily import and load the Coqui XTTS-v2 model on CUDA or CPU."""
        if self._xtts_model is not None:
            return self._xtts_model, self._active_device, []

        warnings: list[str] = []
        try:
            import torch
        except ImportError as exc:
            raise BackendUnavailableError(
                "PyTorch is not installed. Install a compatible PyTorch build "
                "before using the 'xtts_local' backend."
            ) from exc

        try:
            from TTS.api import TTS
        except ImportError as exc:
            raise BackendUnavailableError(
                "Coqui TTS is not installed in this environment. Install `coqui-tts` "
                "(or legacy `TTS` on Python 3.10-3.11) to enable local XTTS-v2 voice cloning. "
                "You can also explicitly select 'remote_api', 'gtts_fallback', or "
                "'demo_passthrough' in the sidebar."
            ) from exc
        except Exception as exc:
            if _is_torchcodec_or_ffmpeg_error(exc):
                raise BackendUnavailableError(
                    f"Failed to import Coqui TTS due to a TorchCodec/FFmpeg issue: {exc}\n\n"
                    f"{WINDOWS_FFMPEG_GUIDANCE}"
                ) from exc
            raise BackendUnavailableError(f"Failed to import Coqui TTS: {exc}") from exc

        # Determine device honestly (never claim CUDA when unavailable).
        cuda_available = False
        try:
            cuda_available = bool(torch.cuda.is_available())
        except Exception as exc:
            warnings.append(f"CUDA probe failed ({exc}); falling back to CPU.")

        if self._requested_device == "cpu":
            target_device = "cpu"
        elif cuda_available:
            target_device = "cuda"
        else:
            target_device = "cpu"
            if self._requested_device == "cuda":
                warnings.append(
                    "CUDA was requested but is unavailable in this PyTorch build; running on CPU."
                )

        logger.info("Loading XTTS model '%s' on device '%s'...", self.model_name, target_device)
        try:
            model = TTS(model_name=self.model_name).to(target_device)
        except Exception as exc:
            # If CUDA initialization fails, retry cleanly on CPU before giving up.
            if target_device == "cuda":
                logger.warning("XTTS CUDA load failed (%s); retrying on CPU.", exc)
                warnings.append(
                    "CUDA initialization failed for XTTS-v2; fell back to CPU execution."
                )
                try:
                    model = TTS(model_name=self.model_name).to("cpu")
                    target_device = "cpu"
                except Exception as cpu_exc:
                    if _is_torchcodec_or_ffmpeg_error(cpu_exc):
                        raise SynthesisFailedError(
                            f"XTTS-v2 failed to load due to a TorchCodec/FFmpeg error: {cpu_exc}\n\n"
                            f"{WINDOWS_FFMPEG_GUIDANCE}"
                        ) from cpu_exc
                    raise SynthesisFailedError(
                        f"Failed to load XTTS-v2 model '{self.model_name}' on CUDA and CPU: "
                        f"{cpu_exc}. Verify internet access for the first model download and "
                        "sufficient disk/memory capacity."
                    ) from cpu_exc
            else:
                if _is_torchcodec_or_ffmpeg_error(exc):
                    raise SynthesisFailedError(
                        f"XTTS-v2 failed to load due to a TorchCodec/FFmpeg error: {exc}\n\n"
                        f"{WINDOWS_FFMPEG_GUIDANCE}"
                    ) from exc
                raise SynthesisFailedError(
                    f"Failed to load XTTS-v2 model '{self.model_name}': {exc}. "
                    "Verify your internet connection for the initial download, Coqui ToS "
                    "setting (COQUI_TOS_AGREED=1), and available memory."
                ) from exc

        self._xtts_model = model
        self._active_device = target_device
        return self._xtts_model, self._active_device, warnings

    def _synthesize_xtts_local(
        self,
        text: str,
        reference_audio: np.ndarray,
        reference_sr: int,
        lang_code: str,
    ) -> SynthesisResult:
        """Run local zero-shot voice cloning using Coqui XTTS-v2."""
        model, device, warnings = self._load_xtts_model()

        # Coqui expects a reference WAV file path on disk; clean up deterministically.
        tmp_ref_path: str | None = None
        try:
            ref_bytes = wav_bytes_from_array(reference_audio, reference_sr)
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp_ref:
                tmp_ref.write(ref_bytes)
                tmp_ref_path = tmp_ref.name

            raw_wav = model.tts(
                text=text,
                speaker_wav=tmp_ref_path,
                language=lang_code,
            )
        except Exception as exc:
            if _is_torchcodec_or_ffmpeg_error(exc):
                raise SynthesisFailedError(
                    f"XTTS-v2 synthesis failed due to a TorchCodec/FFmpeg error: {exc}\n\n"
                    f"{WINDOWS_FFMPEG_GUIDANCE}"
                ) from exc
            if "out of memory" in str(exc).lower():
                raise SynthesisFailedError(
                    "XTTS-v2 ran out of memory during synthesis. Try shorter text, "
                    "close GPU-heavy apps, or restart on CPU."
                ) from exc
            raise SynthesisFailedError(f"XTTS-v2 synthesis failed: {exc}") from exc
        finally:
            if tmp_ref_path and os.path.exists(tmp_ref_path):
                try:
                    os.unlink(tmp_ref_path)
                except OSError:
                    logger.debug("Could not remove temporary reference WAV: %s", tmp_ref_path)

        output_sr = int(
            getattr(getattr(model, "synthesizer", None), "output_sample_rate", self.sample_rate)
            or self.sample_rate
        )
        waveform = _validate_and_prepare_waveform(np.asarray(raw_wav, dtype=np.float32), output_sr)

        if output_sr != self.sample_rate:
            waveform = librosa.resample(waveform, orig_sr=output_sr, target_sr=self.sample_rate)
            waveform = _validate_and_prepare_waveform(waveform, self.sample_rate)

        return SynthesisResult(
            audio=waveform,
            sample_rate=self.sample_rate,
            backend="xtts_local",
            mode=self.mode,
            device=device,
            warnings=warnings,
        )

    def _synthesize_remote_api(
        self,
        text: str,
        reference_audio: np.ndarray,
        reference_sr: int,
        lang_code: str,
    ) -> SynthesisResult:
        """Send speaker reference, text, and language to a remote cloning endpoint."""
        if not self.remote_url:
            raise InvalidInputError(
                "Remote API endpoint URL is not configured. Set REMOTE_API_URL in .env "
                "or enter it in the sidebar before synthesizing."
            )
        if not self.remote_url.startswith(("http://", "https://")):
            raise InvalidInputError("REMOTE_API_URL must start with http:// or https://.")

        ref_bytes = wav_bytes_from_array(reference_audio, reference_sr)
        headers: dict[str, str] = {}
        if self._remote_api_key:
            # Never log headers or API key values.
            headers["Authorization"] = f"Bearer {self._remote_api_key}"

        files = {"speaker_wav": ("reference.wav", ref_bytes, "audio/wav")}
        data = {"text": text, "language": lang_code}

        logger.info("Sending synthesis request to remote endpoint: %s", self.remote_url)
        try:
            response = requests.post(
                self.remote_url,
                data=data,
                files=files,
                headers=headers,
                timeout=self.remote_timeout,
            )
        except requests.Timeout as exc:
            raise SynthesisFailedError(
                f"Remote API request timed out after {self.remote_timeout}s."
            ) from exc
        except requests.RequestException as exc:
            raise SynthesisFailedError(
                f"Could not reach the remote synthesis endpoint: {exc}"
            ) from exc

        if response.status_code >= 400:
            raise SynthesisFailedError(
                f"Remote API returned HTTP {response.status_code}. "
                "Check endpoint health, request format, and credentials."
            )

        if not response.content:
            raise SynthesisFailedError("Remote API returned an empty audio response.")

        try:
            waveform, sr = bytes_to_mono_wav(response.content, target_sr=self.sample_rate)
        except AudioProcessingError as exc:
            raise SynthesisFailedError(
                f"Remote API returned invalid or unreadable audio data: {exc}"
            ) from exc

        return SynthesisResult(
            audio=waveform,
            sample_rate=sr,
            backend="remote_api",
            mode=self.mode,
            device="remote",
            warnings=[],
        )

    def _synthesize_gtts(self, text: str, lang_code: str) -> SynthesisResult:
        """Synthesize standard text-to-speech via gTTS (NOT voice cloning)."""
        try:
            from gtts import gTTS
        except ImportError as exc:
            raise BackendUnavailableError(
                "gTTS is not installed. Run `pip install gTTS` to use the gtts_fallback backend."
            ) from exc

        tmp_mp3_path: str | None = None
        try:
            tts = gTTS(text=text, lang=lang_code)
            with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as tmp_mp3:
                tmp_mp3_path = tmp_mp3.name
            tts.save(tmp_mp3_path)
            mp3_bytes = Path(tmp_mp3_path).read_bytes()
        except Exception as exc:
            raise SynthesisFailedError(
                f"gTTS synthesis failed: {exc}. Confirm internet connectivity and try again."
            ) from exc
        finally:
            if tmp_mp3_path and os.path.exists(tmp_mp3_path):
                try:
                    os.unlink(tmp_mp3_path)
                except OSError:
                    logger.debug("Could not remove temporary gTTS MP3 file: %s", tmp_mp3_path)

        try:
            waveform, sr = bytes_to_mono_wav(mp3_bytes, target_sr=self.sample_rate)
        except AudioProcessingError as exc:
            raise SynthesisFailedError(
                f"Could not decode gTTS MP3 output: {exc}. "
                "Install FFmpeg if your platform lacks native MP3 decoding."
            ) from exc

        return SynthesisResult(
            audio=waveform,
            sample_rate=sr,
            backend="gtts_fallback",
            mode=self.mode,
            device="cpu",
            warnings=[
                "gTTS produces standard text-to-speech and does NOT clone the reference voice."
            ],
        )

    def _synthesize_demo_passthrough(
        self,
        reference_audio: np.ndarray,
        reference_sr: int,
    ) -> SynthesisResult:
        """Return a safe copy of the cleaned reference audio for smoke testing."""
        waveform = _validate_and_prepare_waveform(reference_audio, reference_sr).copy()
        if reference_sr != self.sample_rate:
            waveform = librosa.resample(waveform, orig_sr=reference_sr, target_sr=self.sample_rate)
            waveform = _validate_and_prepare_waveform(waveform, self.sample_rate)

        return SynthesisResult(
            audio=waveform,
            sample_rate=self.sample_rate,
            backend="demo_passthrough",
            mode=self.mode,
            device="cpu",
            warnings=[
                "Demo passthrough mode echoed a copy of the cleaned reference audio. "
                "No new speech was generated."
            ],
        )

    def synthesize(
        self,
        text: str,
        reference_audio: np.ndarray,
        reference_sr: int,
        language: str = "en",
        output_path: str | Path | None = None,
    ) -> SynthesisResult:
        """Synthesize speech using the explicitly configured backend.

        Args:
            text: Target text script to speak (must be non-empty).
            reference_audio: Cleaned mono (or multichannel) reference waveform.
            reference_sr: Sample rate (Hz) of ``reference_audio``.
            language: Language name (e.g., ``"English"``) or ISO code (e.g., ``"en"``).
            output_path: Optional destination WAV path. Parent directories are
                created automatically if supplied.

        Returns:
            :class:`SynthesisResult` containing ``float32`` mono audio and metadata.
        """
        cleaned_text = (text or "").strip()
        if not cleaned_text:
            raise InvalidInputError("Text prompt must not be empty.")

        validated_ref = _validate_and_prepare_waveform(reference_audio, reference_sr)
        lang_code = self._resolve_language_code(language)

        if self.backend == "xtts_local":
            result = self._synthesize_xtts_local(
                cleaned_text, validated_ref, int(reference_sr), lang_code
            )
        elif self.backend == "remote_api":
            result = self._synthesize_remote_api(
                cleaned_text, validated_ref, int(reference_sr), lang_code
            )
        elif self.backend == "gtts_fallback":
            result = self._synthesize_gtts(cleaned_text, lang_code)
        elif self.backend == "demo_passthrough":
            result = self._synthesize_demo_passthrough(validated_ref, int(reference_sr))
        else:  # pragma: no cover - guarded in __init__
            raise InvalidInputError(f"Unsupported backend: {self.backend!r}")

        # Final output integrity verification.
        result.audio = _validate_and_prepare_waveform(result.audio, result.sample_rate)

        if output_path is not None:
            dest = Path(output_path)
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(wav_bytes_from_array(result.audio, result.sample_rate))

        return result
