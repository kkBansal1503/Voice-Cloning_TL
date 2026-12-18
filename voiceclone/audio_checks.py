"""Input checks and clean-up for the studio. Pure numpy/librosa/soundfile: no models, so it is
fast to test.

Every problem raises AudioInputError with a message that can be shown to the user as is.
"""
import numpy as np
import soundfile as sf

from voiceclone.config import ANALYSIS_SR, REF_SCALE_DIFFERENT, REF_SCALE_SAME

SR = ANALYSIS_SR           # analysis rate, also used for the reference given to the model
MAX_LOAD_S = 60.0          # never decode more than this from an upload
MIN_SPEECH_S = 3.0         # speech needed after trimming silence
MAX_REF_S = 15.0           # longer references are cut
MIN_RMS_DBFS = -50.0       # quieter than this counts as silence
TARGET_RMS_DBFS = -20.0
TRIM_TOP_DB = 35
SUPPORTED = "WAV, FLAC, OGG (Vorbis or Opus) and MP3"


class AudioInputError(ValueError):
    """A user-facing problem with an uploaded or recorded file."""


def load_audio(path, max_seconds=MAX_LOAD_S, sr=SR):
    """Read at most max_seconds of a file as mono float32 at sr. Raises AudioInputError if unreadable."""
    import librosa
    # libsndfile reads WAV, FLAC, OGG (Vorbis/Opus) and MP3. Other formats (e.g. M4A/AAC) are
    # refused with a clear message instead of falling back to the deprecated audioread decoder.
    try:
        info = sf.info(str(path))
        frames = int(max_seconds * info.samplerate)
        y, native_sr = sf.read(str(path), frames=frames, dtype="float32", always_2d=True)
        y = y.mean(axis=1)
    except Exception as e:
        raise AudioInputError(f"Could not read this audio file. Supported formats: {SUPPORTED}.") from e
    if y.size == 0:
        raise AudioInputError("The audio file is empty.")
    if not np.all(np.isfinite(y)):
        raise AudioInputError("The audio file contains invalid samples.")
    if native_sr != sr:
        y = librosa.resample(y, orig_sr=native_sr, target_sr=sr)
    return y.astype(np.float32)


def rms_dbfs(y):
    return float(20 * np.log10(np.sqrt(np.mean(np.square(y, dtype=np.float64))) + 1e-12))


def prepare_reference(y, denoise=False, sr=SR):
    """Check there is enough real speech, then trim, cut and normalise it. Returns float32 audio."""
    import librosa
    if rms_dbfs(y) < MIN_RMS_DBFS:
        raise AudioInputError("The voice sample is silent or almost silent. Please record or upload speech.")
    if denoise:
        import noisereduce as nr
        y = nr.reduce_noise(y=y, sr=sr).astype(np.float32)
    # Split on silence relative to the loudest part, and keep only the non-silent parts.
    intervals = librosa.effects.split(y, top_db=TRIM_TOP_DB)
    speech_s = sum(e - s for s, e in intervals) / sr
    if speech_s < MIN_SPEECH_S:
        raise AudioInputError(f"Only {speech_s:.1f} s of speech was found; at least {MIN_SPEECH_S:.0f} s is needed.")
    y = y[intervals[0][0]: intervals[-1][1]]          # trim leading and trailing silence
    y = y[: int(MAX_REF_S * sr)]
    gain = 10 ** ((TARGET_RMS_DBFS - rms_dbfs(y)) / 20)
    return np.clip(y * gain, -1, 1).astype(np.float32)


def match_band(sim, different=REF_SCALE_DIFFERENT, same=REF_SCALE_SAME):
    """Turn a single similarity score into a coarse band. Single clips vary a lot between runs
    (0.47 and 0.71 were seen for the same input), so a precise percentage would mislead."""
    position = (sim - different) / (same - different)
    if position >= 0.75:
        return "high"
    if position >= 0.4:
        return "medium"
    return "low"
