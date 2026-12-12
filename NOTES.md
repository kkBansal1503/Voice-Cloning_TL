# Project Notes — Voice Cloning & Speech Synthesis Studio

Running log of tools used, issues/bugs encountered, fixes, and key learnings (used for final submission notes).

---

## Tools & Environment
- **OS / Hardware:** Linux x86_64, 15 GiB RAM, no local NVIDIA GPU (will use Google Colab T4 GPU for Week 2 model inference, local machine for DSP + UI).
- **Python & Tooling:** Python 3.14.10 + `uv` for isolated virtual environments; Git 2.56.1.
- **Planned Libraries (checked for compatibility):**
  - Week 1: `librosa` (0.11+ / `numba` 0.63+ support Python 3.14) + `matplotlib`
  - Week 2 (Colab GPU): `coqui-tts` (Idiap community-maintained fork of Coqui TTS; supports Python 3.9–3.12 on Colab) or OpenVoice
  - Week 3: `gradio` (Python 3.10+) + `noisereduce`

