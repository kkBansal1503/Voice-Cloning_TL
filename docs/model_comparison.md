# Model Comparison: Coqui XTTS-v2 vs. MyShell OpenVoice

Evaluation of the two open-source zero-shot voice cloning options outlined in [ROADMAP.md](../ROADMAP.md).

| Dimension | Coqui XTTS-v2 | MyShell OpenVoice (v2) |
| --- | --- | --- |
| **Setup Complexity** | **Simple** — single `pip install coqui-tts` and one `TTS(...).tts_to_file(...)` call. | **Moderate** — separate base TTS (MeloTTS) + tone-color converter checkpoints and OpenVoice repo install. |
| **Supported Languages** | **17 languages** (including English, Hindi, Spanish, French, German, Japanese, Chinese, Arabic, etc.) with cross-lingual cloning. | **6 base languages** in v2 (English, Spanish, French, Chinese, Japanese, Korean) via MeloTTS; tone converter is language-agnostic. |
| **Output Quality** | High naturalness, emotion transfer, and strong speaker similarity from a clean 5–10s clip. | Very fast synthesis and clean tone-color transfer; prosody depends on the base TTS speaker. |
| **Hardware Requirements** | ~4–6 GB VRAM recommended (runs smoothly on free Colab T4 GPU); CPU inference is slow. | Lighter VRAM footprint and faster inference; usable on smaller GPUs or CPU for short clips. |
| **Licensing** | **Coqui Public Model License (CPML)** — free for non-commercial/research use; commercial use requires a separate license. | **MIT License** (OpenVoice v2 code and weights) — permissive for academic and commercial projects. |

## Decision for Week 2 MVP

- **Selected model:** **Coqui XTTS-v2** (`tts_models/multilingual/multi-dataset/xtts_v2`) because it integrates into [src/voice_cloning.py](../src/voice_cloning.py) with minimal boilerplate, supports English and Hindi, and runs cleanly on Google Colab's free T4 GPU.
- **When to switch:** **OpenVoice v2** is the better choice if we later need an MIT-licensed model or faster CPU / low-VRAM inference.

## Practical Notes

- **Package choice:** Use `coqui-tts` (the actively maintained fork) instead of the legacy `TTS` package, which breaks on newer Python 3.11/3.12 runtimes.
- **Reference audio quality:** Clean, single-speaker speech between **5 and 10 seconds** gives noticeably better speaker similarity than shorter (<3s) or background-noisy clips (addressed in Week 3 with `noisereduce`).
- **License prompt:** Coqui XTTS-v2 asks to accept the CPML terms on first download; for academic/demo use, review the terms before setting `COQUI_TOS_AGREED=1` in Colab.
