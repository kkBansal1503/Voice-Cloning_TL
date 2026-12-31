# Experiment: XTTS-v2 Fine-Tuning (8 Epochs vs. 20 Epochs)

- **Date:** 2026-12-31
- **Current Candidate Repo:** `kaineuralis/tts-ljspeech-ft-300` (20 epochs)
- **Previous Checkpoint Repo:** `kaineuralis/tts-ljspeech-ft-8ep` (8 epochs)
- **Decision:** Do not promote the 20-epoch checkpoint over Base XTTS-v2 or the 8-epoch checkpoint for default studio inference.

## Results

| Run | Model | Epochs | Duration | Peak | Speaker Similarity (↑) | WER (↓) | ASR Transcript |
|---|---|---:|---:|---:|---:|---:|---|
| 8-epoch eval | Base XTTS-v2 | 0 | 7.69s | 1.000 | 0.7302 | 0.0000 (0.0%) | `Hello, this is a voice cloning test generated directly from our studio app.` |
| 8-epoch eval | Fine-Tuned XTTS-v2 (`tts-ljspeech-ft-8ep`) | 8 | 6.31s | 1.000 | 0.7460 | 0.0000 (0.0%) | `Hello. This is a voice cloning test, generated directly from our studio app.` |
| 20-epoch eval | Base XTTS-v2 | 0 | 8.95s | 1.000 | 0.7597 | 0.0769 (7.7%) | `This is a voice cloning test, generated directly from our studio app.` |
| 20-epoch eval | Fine-Tuned XTTS-v2 (`tts-ljspeech-ft-300`) | 20 | 8.67s | 1.000 | 0.6768 | 0.0000 (0.0%) | `Hello, this is a voice cloning test generated directly from our studio app.` |

## Findings
- **8-epoch run improved over its baseline:** Speaker similarity rose by **+0.0158** (`0.7302` → `0.7460`) while keeping WER at `0.0%` (`0.0000`).
- **20-epoch run regressed on speaker similarity:** Speaker similarity dropped by **-0.0829** (`0.7597` → `0.6768`) compared to its Base XTTS-v2 run, and dropped **-0.0692** relative to the 8-epoch checkpoint (`0.7460` → `0.6768`).
- **Note on WER & transcripts:** Both the 8-epoch and 20-epoch fine-tuned runs scored `0.0%` WER, whereas the 20-epoch baseline dropped `"Hello,"` and scored `7.7%` WER.
- **Peak amplitude:** All four clips hit `1.000` peak amplitude.
