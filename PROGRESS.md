# Project Progress — Voice Cloning & Speech Synthesis Studio

- **Current Week:** Week 3, Step 2 Done (31 Dec — Gradio Audio Studio UI `src/app.py`); Week 2 Colab run logs pending
- **Target Deadline:** 10 January (buffer: 9–10 January; target finish: 8 January)
- **Last Commit Date:** 2026-12-28 (PR #116 merged `jaydeeppatel-ai-week3-denoise` into `upstream/jaydeeppatel-ai` as `ae0fb5d`)

## Done
- Forked `kkBansal1503/Voice-Cloning_TL` as `jaydeeppatel-ai/Voice-Cloning_TL` and cloned into `/home/jaydeep/TL/Voice_Cloning`
- Configured `upstream`, created `.gitignore`, `PROGRESS.md`, and `NOTES.md`, and opened Part 1 PR #16 (`jaydeeppatel-ai` → `kkBansal1503:main`, merged)
- **Mentor confirmed workflow (2026-12-16):** All future PRs target `jaydeeppatel-ai` (never `main`) using branches named `jaydeeppatel-ai-<topic>` branched from `upstream/jaydeeppatel-ai`. Standard folder layout: `src/`, `notebooks/`, `samples/`, `tests/`.
- Verified local environment: Linux x86_64, 15 GiB RAM, CPU-only (no local NVIDIA GPU), Python 3.14.10 (`uv` available)
- Completed Week 1, Step 1 (code, tests & PR #55 merged 2026-12-17):
  - `samples/arctic_a0001.wav` (`16,000 Hz`, `62,081` samples, `3.88 s`), `src/waveform_demo.py`, `tests/test_waveform_demo.py` (6 tests passing)
- Completed Week 1, Step 2 (2026-12-20 — Frequency domain, FFT & STFT):
  - `src/spectrogram_demo.py` (`compute_stft_db`, `plot_stft_spectrogram`, `main`) and `tests/test_spectrogram_demo.py` (6 tests; 12/12 passing)
  - Generated linear STFT spectrograms (`outputs/stft_linear.png`, `stft_linear_nfft512.png`, `stft_linear_nfft4096.png`)
  - Committed `11fd5a5` on `jaydeeppatel-ai-week1-spectrogram` and merged PR #77 into `upstream/jaydeeppatel-ai` on 2026-12-22 (`d23637d`)
- Completed Week 1, Step 3 (2026-12-21/22 — Mel-Spectrograms & Two-Voice Comparison):
  - Verified laptop microphone and added `samples/my_voice.wav` (`48,000 Hz`, stereo, `16-bit PCM`, `4.75 s`, `892 KB`, peak `0.6006`, RMS `0.0824`), speaking the exact same sentence as `samples/arctic_a0001.wav`
  - Implemented `src/mel_demo.py` (`load_and_resample`, `compute_mel_db`, `plot_mel_spectrogram`, `plot_voice_comparison`, `main`) and `tests/test_mel_demo.py` (7 tests)
  - Ran `.venv/bin/python -m src.mel_demo` to generate `outputs/mel_arctic.png` (`(80, 243)`) and `outputs/mel_comparison.png` (`(80, 298)`, shared `0–8,000 Hz` Mel axis and `-80` to `0 dB` scale)
  - Ran full test suite: **19/19 tests passing** (`unittest`)
  - Merged into `upstream/jaydeeppatel-ai` via PR #85 (`7cbb1f4`) and PR #100 (`2c33f6d`, including `samples/my_voice.wav` and Week 1 docs)
- Completed Week 2, Step 1 (code & tests merged via PR #102 as `06c7dc2`):
  - `notebooks/week2_xtts_mvp.ipynb` — Google Colab T4 GPU zero-shot XTTS-v2 cloning notebook (2 prompts, RTF logging, inline playback, shared-scale Mel comparison)
  - `src/compare_clone.py` (`prepare_reference_audio`, `compare_audio_clips`, CLI) and `tests/test_compare_clone.py` (8 tests)
- Completed Week 3, Step 1 (2026-12-28 — Noise Reduction & Before/After Mel Comparison):
  - Installed `noisereduce==3.0.3` in `.venv` (Python 3.14.10, pure-Python install with zero dependency conflicts)
  - Implemented `src/denoise.py` (`estimate_noise_sample`, `reduce_noise`, `compute_rms_change_db`, `denoise_audio_file`, `compare_denoised`, CLI) and `tests/test_denoise.py` (9 tests)
  - Ran `.venv/bin/python -m src.denoise` on `samples/my_voice.wav` → `outputs/my_voice_denoised.wav` and `outputs/mel_denoise_comparison.png` (trailing room noise `3.9–4.7 s` RMS dropped `0.000677 → 0.000151`, while speech `0.3–3.6 s` stayed `0.097595 → 0.092862`, total `-0.44 dB`)
  - Merged into `upstream/jaydeeppatel-ai` via PR #116 (`ae0fb5d`)
- Completed Week 3, Step 2 (2026-12-31 — Local Gradio Audio Studio UI):
  - Installed `gradio==6.34.0` in `.venv` cleanly on Python 3.14.10 (zero dependency conflicts with existing audio libraries)
  - Implemented `src/app.py` with 3 tabs (**Denoise & Prepare Reference**, **Compare Two Voices**, **Inspect Single Clip**), responsible-AI notice banner, unique per-run output folders under `outputs/studio/` (gitignored), and clean `gr.Error` input guards
  - Added `tests/test_app.py` (5 unit tests covering `build_app()`, all 3 callbacks, XTTS-v2 prep, default labels, and invalid/missing input errors)
  - Verified all callbacks against `samples/arctic_a0001.wav` and `samples/my_voice.wav` and ran full test suite: **41/41 tests passing** (`unittest`)

## In Progress
- Push `jaydeeppatel-ai-week3-gradio` and open PR targeting `jaydeeppatel-ai` (do not target `main`)
- Log Week 2 Google Colab T4 GPU execution results (cloned WAVs, latency, RTF, VRAM, listening notes) in `NOTES.md`

## Next
1. Push `jaydeeppatel-ai-week3-gradio`, open & merge PR against `jaydeeppatel-ai`
2. Log Week 2 Colab T4 XTTS-v2 run metrics and listening comparison (raw vs. denoised `my_voice.wav`)
3. Week 4 (by 8 Jan): Responsible AI watermark/notice polish, final tests, docs, and 2-minute demo video

## Blockers / Open Questions
- Week 2 Colab T4 execution outputs are not yet downloaded to `outputs/` or logged in `NOTES.md`.
