# Voice Cloning & Speech Synthesis Studio

Give it a few seconds of someone's voice and any text, and it speaks the text in that voice.
This project compares two open-source zero-shot voice-cloning models on four CMU ARCTIC speakers,
measures how close the clones get, wraps the better model in a web studio, and marks every clone
with an inaudible watermark.

Tinkering Lab Winter Projects 2026 · Hardik Gautam

## Results at a glance
| System | Speaker similarity (95% CI) | Gap closed | Word error rate |
| :--- | :--- | ---: | ---: |
| Real recording, same speaker | 0.684 | 100% | 1.3% |
| **XTTS-v2** (10 s reference) | **0.443 (0.427–0.457)** | **59%** | 2.8% |
| OpenVoice V2 (10 s reference, best of 8 settings) | 0.225 (0.209–0.241) | 23% | 4.5% |
| Real recording, different speaker | 0.089 | 0% | — |

- **Speaker similarity:** the cosine between ECAPA speaker embeddings of a clone and of the speaker's real recordings of *other* sentences, which the model never heard. Averaged over 4 speakers × 30 held-out sentences.
- **Gap closed:** where that sits between a different person (0%) and the speaker's own recordings (100%).
- **Reference length:** going from 3 s to 6 s helps XTTS-v2 (+0.034, 95% CI +0.023 to +0.045); from 6 s to 10 s there is no measurable difference.
- **OpenVoice V2 settings:** tuning (2 embedding methods × 4 `tau` values) moves it by less than 0.01, so the gap is due to its method (it changes timbre only), not its settings.
- **Accents:** on three non-US speakers (Indian, Scottish, Canadian English), XTTS-v2 scores 0.435 at 10 s overall, close to the US set, but per speaker it ranges from 0.363 (Indian English) to 0.537 (Canadian). Only one speaker per accent.
- **The watermark:** 0 of 4,528 real recordings were falsely flagged. It survives resampling, MP3, Opus and light noise, but **not** heavier noise, short crops or speed changes. Treat it as a signal, not proof.
- **Full table and method:** [week2/README.md](week2/README.md). Generated tables are in `figures/results_table.md`.

## Repository map
| Folder | What it holds |
| :--- | :--- |
| `voiceclone/` | The installable package: `analysis` (FFT, Mel, pitch), `audio_checks` (input validation), `metrics` (speaker similarity, WER), `synthesis` (sentence-by-sentence generation with a time limit), `consent` (spoken consent check), `watermark` (AudioSeal + metadata), `service` (the pipeline), `app` (Gradio studio), `api` (HTTP API), `config` |
| `week1/` | `analyze.py`: plots a clip, or compares speakers |
| `scripts/` | `dataset_quality.py`: per-clip quality report for the dataset |
| `week2/` | `build_eval_set.py` (references and held-out test sentences); Kaggle notebooks for XTTS-v2 and OpenVoice V2 (pinned) |
| `week3/` | `score.py`, `compare.py` (table, CIs, chart), `studio.py` (starts the app) |
| `week4/` | `evaluate_watermark.py` (false alarms, robustness), `build_site_assets.py` (site samples, and page numbers generated from the results) |
| `site/` | Static showcase page with audio samples |
| `tests/` | pytest suite; CI in `.github/workflows/tests.yml` (lint, tests, Docker build and smoke test) |
| `Dockerfile` | Container for the API (default) or the studio |
| `figures/` | Plots and generated result tables |

## Run the studio
```bash
python -m venv .venv && .venv\Scripts\activate          # Python 3.11
pip install -r requirements-lock-windows-cpu.txt --extra-index-url https://download.pytorch.org/whl/cpu
pip install -e . --no-deps                                # the voiceclone package
python week3/studio.py                                    # open http://127.0.0.1:7860
pytest                                                    # "-m 'not slow'" skips the tests that load models
```
`requirements.txt` lists the direct dependencies. `requirements-lock-windows-cpu.txt` is the full, tested set (clean install checked on Windows, CPU). CI (`.github/workflows/tests.yml`) runs lint and the model-free tests on every push, then builds the Docker image and checks that the API starts.

## Run the HTTP API
```bash
uvicorn voiceclone.api:app --port 8000                    # interactive docs at http://127.0.0.1:8000/docs
# or in a container (models are cached in the volume):
docker build -t voiceclone .
docker run -p 8000:8000 -e COQUI_TOS_AGREED=1 -v voiceclone-models:/home/app/.cache voiceclone
```
- **Flow:** `POST /v1/consent` returns a phrase. The person in the voice sample reads it aloud. `POST /v1/clone` takes the voice sample, that recording, the `challenge_id` and the text, and returns a watermarked WAV. `POST /v1/detect` checks any file for the watermark.
- **Safety and limits:** spoken consent is always required, uploads are limited to 20 MB, each client may make 20 clones per hour, and a busy server answers 503. Set `VOICECLONE_API_KEYS` to require an `X-API-Key` header.
- **Logs:** one JSON line per request, with a request ID and a hashed client ID (no raw IPs or keys).
- **One worker process:** rate limits, phrases and the queue are kept in memory. Several workers would need Redis or similar.
- `COQUI_TOS_AGREED=1` records that you accept the XTTS-v2 licence (non-commercial).
The first run downloads XTTS-v2 and asks you to accept its licence ([CPML](https://coqui.ai/cpml): non-commercial use only, including the audio it generates).

## Data
CMU ARCTIC (http://festvox.org/cmu_arctic/), speakers clb, slt, bdl and rms (US English), plus ksp (Indian English), awb (Scottish English) and jmk (Canadian English) for the accent check. The audio is not stored in this repo, apart from the few samples on the showcase page.
The evaluation set used by the Kaggle notebooks is the Kaggle dataset `hardikgautam25/cmu-arctic-voice-clone-eval` (Kaggle account `hardikgautam25`; the GitHub account is `gautamhardik`). Rebuild it locally with `python week2/build_eval_set.py`.

## Credits
Borrowed (not this project's own work):
- **Cloning models:** XTTS-v2 (Coqui, [Coqui Public Model License](https://coqui.ai/cpml): non-commercial use of the model and its outputs), OpenVoice V2 and MeloTTS (MyShell, MIT).
- **Watermark:** AudioSeal (Meta, MIT).
- **Speaker similarity:** SpeechBrain ECAPA.
- **Transcription:** faster-whisper.
- **Audio, UI and data:** librosa, Gradio, and the CMU ARCTIC databases (Carnegie Mellon University).

This project's own work: the evaluation set and method (held-out similarity, baselines, confidence intervals), the analysis and scoring code, the Kaggle notebooks (including the fixes needed to run OpenVoice V2 today), the studio and its input checks, the watermark integration and its evaluation, the tests, and the showcase page.

## Responsible use
- **Consent:** the studio only clones after the user confirms they have the speaker's permission. It can also check spoken consent, where the speaker reads a random phrase and the studio checks the words and the voice; the API always requires this.
- **Labelling:** every output is watermarked and tagged as AI-generated, and the studio can check any file for the watermark.
- **Limits:** the spoken check stops casual misuse, not a determined attacker. A clone made with another tool can pass the voice check (`voiceclone/consent.py` gives the numbers), and the watermark can be removed by heavy noise or a speed change.

## Licence
The project's own code is under the MIT licence ([LICENSE](LICENSE)). The models, libraries and recordings it uses keep their own licences (see Credits); in particular, audio made with XTTS-v2 is non-commercial under the [CPML](https://coqui.ai/cpml).
