# Voice Cloning & Speech Synthesis Studio

A 4-week Python project combining **Digital Signal Processing (DSP)** and **Generative AI** to analyze voice acoustics, run zero-shot voice cloning with **Coqui XTTS-v2**, and wrap the workflow in an interactive **Gradio Studio UI** with noise reduction and responsible-AI safeguards.

> **Demo video:** _Add your 2-minute demo link here after recording (script ready in [docs/demo_script.md](docs/demo_script.md))._

---

## Project Structure

```text
Voice-Cloning_TL/
├── app.py                              # Gradio web studio UI (Weeks 3–4)
├── src/
│   ├── __init__.py
│   ├── audio_preprocess.py             # Audio loading, resampling, normalization, metadata (Week 1)
│   ├── audio_analysis.py               # Waveforms, FFT spectra, Mel-spectrograms & CLI (Week 1)
│   ├── audio_utils.py                  # Reference validation, WAV saving & preparation (Week 2)
│   ├── voice_cloning.py                # Reusable Coqui XTTS-v2 inference wrapper & CLI (Week 2)
│   ├── noise_reduction.py              # Spectral noise cleaning via noisereduce (Week 3)
│   └── safety.py                       # Consent gating, audible watermark & JSON disclosure (Week 4)
├── notebooks/
│   └── week2_voice_cloning_mvp.ipynb   # Executed Google Colab T4 GPU notebook (Week 2)
├── docs/
│   ├── model_comparison.md             # Coqui XTTS-v2 vs. MyShell OpenVoice (v2)
│   └── demo_script.md                  # 2-minute demo video script
├── samples/
│   └── README.md                       # Consented sample usage instructions
├── tests/
│   ├── test_audio.py                   # Audio preprocessing & visualization tests
│   ├── test_voice_cloning.py           # Validation, wrapper & notebook JSON tests
│   ├── test_noise_reduction.py         # Noise reduction & Gradio handler tests
│   └── test_validation.py              # Consent, watermark, disclosure & boundary tests
├── requirements.txt
├── ROADMAP.md
└── Contribute.md
```

---

## Setup

### Local Environment (Analysis, Noise Cleaning, UI Preview & Tests)

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

### Google Colab (T4 GPU — Full Voice Cloning)

Open [notebooks/week2_voice_cloning_mvp.ipynb](notebooks/week2_voice_cloning_mvp.ipynb) in Google Colab (**Runtime → Change runtime type → T4 GPU**) or install `coqui-tts` alongside `requirements.txt` and run:

```bash
pip install coqui-tts -r requirements.txt
python app.py --share
```

---

## Usage

### 1. Analyze & Compare Voice Recordings (Week 1)

```powershell
python -m src.audio_analysis samples/my_voice.wav
python -m src.audio_analysis samples/my_voice.wav --compare samples/friend_voice.wav
```

Saves Waveform, FFT Frequency Spectrum, and Mel-Spectrogram plots under `outputs/` (ignored by Git).

### 2. Zero-Shot Voice Cloning CLI (Week 2)

```bash
python -m src.voice_cloning --ref samples/my_voice.wav --text "Hello from Voice Cloning Studio!" --language en
```

### 3. Interactive Gradio Studio UI (Weeks 3–4)

```powershell
python app.py
```

Open `http://127.0.0.1:7860` to:
- Upload or record a **5–10 second** reference clip.
- Toggle `noisereduce` cleaning while **preserving the original clip** for comparison.
- Inspect side-by-side Waveform, FFT, and Mel-Spectrogram plots via **Preview / Clean Reference** (works locally without GPU or `coqui-tts`).
- Confirm speaker consent, optionally enable the **audible watermark chime**, and generate cloned speech with XTTS-v2 (with automatic `.disclosure.json` metadata sidecar).

---

## Real Evaluation Findings & Limitations

From executed runs in [notebooks/week2_voice_cloning_mvp.ipynb](notebooks/week2_voice_cloning_mvp.ipynb) (Google Colab **Tesla T4 GPU**) and local noise-reduction tests:

| Test Case | Result & Observation |
| --- | --- |
| **1.31s reference clip** | Rejected cleanly by the 3.0s minimum duration check. |
| **10-year-old child voice** | Preserved high pitch, but sounded like a ~25–30 year old woman — likely due to adult training-data bias in XTTS-v2. |
| **~3–4s expressive broadcast clip** | Output prosody sounded flatter (neutral target text vs. dramatic source clip) and slightly sharp in high frequencies. |
| **~7.5s calm adult clip** | Synthesized in **7.42s** on T4 GPU with noticeably closer speaker similarity — confirming **5–10s of clean adult speech** works best. |
| **Noise reduction check** | On a synthetic 6.00s noisy clip, `noisereduce` lowered background noise RMS from **0.0801 → 0.0582** while preserving the original file. |

See [docs/model_comparison.md](docs/model_comparison.md) for the trade-offs between **Coqui XTTS-v2** (CPML, 17 languages) and **MyShell OpenVoice v2** (MIT license, lighter footprint).

---

## Running Tests

```powershell
.venv\Scripts\python.exe -m pytest -v -p no:huggingface_hub
```

*(Uses an offline mock engine for `VoiceCloner` so all preprocessing, visualization, noise reduction, Gradio handlers, consent gating, watermarking, and validation tests run quickly without GPU weights.)*

---

## Responsible AI & Licensing

- **Consent required:** Use only your own voice or recordings for which you have explicit permission from the speaker.
- **Safeguards & limitations:** The studio enforces an explicit consent checkbox, offers an optional audible intro chime (`src/safety.py`), and writes a `.disclosure.json` sidecar file marking audio as AI-generated. Disclosure metadata and intro chimes improve transparency, **but they can be removed or ignored and do not prevent misuse by themselves.**
- **Model license:** Coqui XTTS-v2 weights use the **Coqui Public Model License (CPML)** (non-commercial / research use). Check licensing terms before any commercial deployment.
