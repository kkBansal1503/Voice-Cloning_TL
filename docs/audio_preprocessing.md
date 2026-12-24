# Audio Loading and Preprocessing

## 1. Overview

This module provides the audio-processing foundation for the
Voice Cloning & Speech Synthesis Studio.

It handles loading, validating and preprocessing audio files
before they are passed to the voice-cloning model.

## 2. Supported Formats

The current implementation supports:

- WAV
- MP3
- FLAC

Actual decoding support can depend on the installed audio
backend and its available codecs.

## 3. Audio Loading

File: `src/audio/loader.py`

The `load_audio()` function loads an audio file using Librosa.

It extracts:

- Audio waveform
- Original sample rate
- Number of channels
- Duration
- Resolved file path

The loader preserves the original sample rate and channel
configuration.

It raises `AudioLoadError` when the file is missing,
unsupported, empty or cannot be decoded.

## 4. Audio Validation

File: `src/audio/validator.py`

Two validation functions are provided.

### validate_audio_file()

Checks:

- File existence
- Whether the path points to a file
- Supported file extension
- Valid minimum and maximum duration settings

This function checks the file path and extension. It does
not decode the audio.

### validate_audio_data()

Checks the already-loaded audio:

- Whether the waveform contains samples
- Whether the sample rate is valid
- Whether the duration is within the configured range

Default accepted duration: 1–30 seconds.

## 5. Audio Preprocessing

File: `src/audio/preprocessing.py`

### Stereo-to-mono conversion

`convert_to_mono()` converts multichannel audio into a
single-channel waveform using Librosa.

Mono audio is returned without unnecessary conversion.

### Sample-rate conversion

`resample_audio()` converts audio to a target sample rate.

The default target is 22,050 Hz.

The waveform is resampled using Librosa while preserving
the channel configuration.

### Amplitude normalization

`normalize_audio()` scales the waveform so its peak
absolute amplitude becomes 1.0.

Silent audio is rejected because it cannot be normalized
using peak normalization.

## 6. AudioData Structure

The loader returns an `AudioData` object containing:

| Field | Description |
|---|---|
| waveform | NumPy audio array |
| sample_rate | Samples per second |
| channels | Number of audio channels |
| duration | Duration in seconds |
| file_path | Resolved source file path |

## 7. Testing

Automated tests are located in the `tests/` directory.

| Test module | Tests |
|---|---:|
| test_audio_loader.py | 4 |
| test_audio_validator.py | 11 |
| test_preprocessing.py | 7 |
| **Total** | **22** |

Latest test result:

22 passed, 0 failed.

Three deprecation warnings originate from the
`audioread` dependency.

## 8. Limitations and Future Improvements

- MP3 decoding depends on available backend support.
- Peak normalization does not perform loudness normalization.
- Silent audio is rejected during normalization.
- Validation currently uses duration limits and basic
  metadata checks; more advanced quality checks can be added.
- The default 22,050 Hz target is configurable and may
  need adjustment to match the selected voice-cloning model.

## 9. Current Status

Audio loading, validation and preprocessing have been
implemented and tested.

The module is ready to be integrated into the application
and subsequent voice-cloning pipeline.