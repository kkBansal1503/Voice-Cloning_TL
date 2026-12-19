# Resonance: voice cloning and speech synthesis studio

Give it a few seconds of someone's voice and any text, and it speaks the text in that voice.
This project compares open-source zero-shot voice-cloning models on four CMU ARCTIC speakers,
measures how close the clones get, wraps the best one (Chatterbox) in a web studio, and marks
every clone with an inaudible watermark.

Tinkering Lab Winter Projects 2026 · Hardik Gautam

**Online showcase:** https://voice-cloning-studio-hg.vercel.app: the web app's page with the example voices and the real-versus-clone samples. Cloning and the detector need the model, so they run on the local studio (`python week3/studio.py`); the free hosts tried cannot run a 3 GB model (Vercel's size limit; Hugging Face Docker Spaces now need a paid plan).

## Results at a glance
| System | Speaker similarity (95% CI) | Gap closed | Word error rate |
| :--- | :--- | ---: | ---: |
| Real recording, same speaker | 0.684 | 100% | 1.3% |
| **Chatterbox** (10 s reference, used in the studio) | **0.552 (0.540–0.566)** | **78%** | 2.5% |
| XTTS-v2 (10 s reference, the studio's first model) | 0.443 (0.427–0.457) | 59% | 2.8% |
| OpenVoice V2 (10 s reference, best of 8 settings) | 0.225 (0.209–0.241) | 23% | 4.5% |
| Real recording, different speaker | 0.089 | 0% | — |

- **Speaker similarity:** the cosine between ECAPA speaker embeddings of a clone and of the speaker's real recordings of *other* sentences, which the model never heard. Averaged over 4 speakers × 30 held-out sentences.
- **Gap closed:** where that sits between a different person (0%) and the speaker's own recordings (100%).
- **Reference length:** going from 3 s to 6 s helps XTTS-v2 (+0.034, 95% CI +0.023 to +0.045); from 6 s to 10 s there is no measurable difference.
- **OpenVoice V2 settings:** tuning (2 embedding methods × 4 `tau` values) moves it by less than 0.01, so the gap is due to its method (it changes timbre only), not its settings.
- **Chatterbox** (Resemble AI, MIT licence for code and weights) scores higher than XTTS-v2 on every speaker: +0.110 (95% CI +0.095 to +0.124), paired over the same sentences. Its lead holds on the accented speakers (+0.124) and on noisy voice samples (+0.08 to +0.11). **The studio now uses Chatterbox** (English only); it was first built on XTTS-v2 ([experiments/README.md](experiments/README.md)).
- **XTTS-v2 settings:** 7 alternatives to the published generation settings (temperature, top_p, repetition penalty) were tried on separate tuning sentences. None did measurably better, so the defaults stay.
- **Noisy recordings:** noise and echo in the voice sample lower similarity by 0.06–0.20 (white noise at 10 dB is worst). Noise reduction helped XTTS-v2 only with steady hiss and made babble and echo worse; for Chatterbox it made every case worse, so the studio no longer offers it.
- **Accents:** on three non-US speakers (Indian, Scottish, Canadian English), XTTS-v2 scores 0.435 at 10 s overall, close to the US set, but per speaker it ranges from 0.363 (Indian English) to 0.537 (Canadian). Chatterbox scores 0.559, with ksp at 0.621. Only one speaker per accent.
- **The watermark:** 0 of 4,528 real recordings were falsely flagged. On 120 Chatterbox clones it survives resampling, MP3, Opus and light noise, but **not** heavier noise, short crops or speed changes. Treat it as a signal, not proof.
- **Full table and method:** [week2/README.md](week2/README.md). Generated tables are in `figures/results_table.md`.

## Repository map
| Folder | What it holds |
| :--- | :--- |
| `voiceclone/` | The installable package: `analysis` (FFT, Mel, pitch), `audio_checks` (input validation), `metrics` (speaker similarity, WER), `synthesis` (sentence-by-sentence generation with a time limit), `consent` (spoken consent check), `watermark` (AudioSeal + metadata), `service` (the pipeline), `api` (HTTP API), `web` + `webapp/` (the web app: its routes and its HTML, CSS and JavaScript front end), `app` (the earlier Gradio studio), `config` |
| `week1/` | `analyze.py`: plots a clip, or compares speakers |
| `scripts/` | `dataset_quality.py`: per-clip quality report for the dataset |
| `week2/` | `build_eval_set.py` (references and held-out test sentences); Kaggle notebooks for XTTS-v2 and OpenVoice V2 (pinned) |
| `week3/` | `score.py`, `compare.py` (table, CIs, chart), `studio.py` (starts the app) |
| `experiments/` | Model checks: XTTS-v2 settings grid, Chatterbox benchmark (US, accented, noisy), noisy references (Kaggle notebooks, `make_noisy_refs.py`, `compare_variants.py`) |
| `week4/` | `evaluate_watermark.py` (false alarms, robustness), `build_site_assets.py` (site samples, and page numbers generated from the results) |
| `site/` | Static showcase page with audio samples |
| `tests/` | pytest suite; CI in `.github/workflows/tests.yml` (lint, tests, Docker build and smoke test) |
| `Dockerfile` | Container for the web app and its API |
| `figures/` | Plots and generated result tables |

## Run the studio
```bash
python -m venv .venv && .venv\Scripts\activate          # Python 3.11
pip install -r requirements-lock-windows-cpu.txt --extra-index-url https://download.pytorch.org/whl/cpu
pip install -e . --no-deps                                # the voiceclone package
python week3/studio.py                                    # open http://127.0.0.1:8000
pytest                                                    # "-m 'not slow'" skips the tests that load models
```
The studio is a single-page web app (`voiceclone/webapp/`, plain HTML, CSS and JavaScript, no build step) served by the same FastAPI process as the API:
- **Voice stage:** a 3D scene (Three.js) with two particle spheres, blue for the voice sample and orange for the clone. They move with the audio that is playing or being recorded, and the clone forms as the job progresses. Around them: a slow nebula, a floor of points that ripples with the sound, a stream of particles from the sample to the clone while it is made, bloom, and film grain. The scene lowers its resolution by itself on slow graphics hardware.
- **Three steps:** choose a voice (an example, a microphone recording or a file), type the text, confirm consent. Cloning runs as a background job with a progress read-out.
- **Result:** a similarity gauge on the measured scale, A/B playback, the two Mel-spectrograms as 3D landscapes or flat heat maps with the pitch line, and the download.
- **Also on the page:** the benchmark results with real-versus-clone samples, the watermark detector, and the safeguards.
- `python week3/studio.py --gradio` starts the earlier Gradio studio on port 7860.

`requirements.txt` lists the direct dependencies. `requirements-lock-windows-cpu.txt` is the full, tested set (clean install checked on Windows, CPU). CI (`.github/workflows/tests.yml`) runs lint and the model-free tests on every push, then builds the Docker image and checks that the API starts.

## Run the HTTP API
```bash
uvicorn voiceclone.api:app --port 8000                    # the web app at /, interactive API docs at /docs
# or in a container (models are cached in the volume):
docker build -t voiceclone .
docker run -p 8000:8000 -v voiceclone-models:/home/app/.cache voiceclone
```
- **Flow:** `POST /v1/consent` returns a phrase. The person in the voice sample reads it aloud. `POST /v1/clone` takes the voice sample, that recording, the `challenge_id` and the text, and returns a watermarked WAV. `POST /v1/detect` checks any file for the watermark.
- **Safety and limits:** spoken consent is always required, uploads are limited to 20 MB, each client may make 20 clones per hour, and a busy server answers 503. Set `VOICECLONE_API_KEYS` to require an `X-API-Key` header.
- **Logs:** one JSON line per request, with a request ID and a hashed client ID (no raw IPs or keys).
- **Web app routes:** the page uses `/web/api/*` (same checks and rate limits; spoken consent is optional there unless `VOICECLONE_REQUIRE_SPOKEN_CONSENT=1`). `VOICECLONE_WEB_UI=0` serves the API without the page.
- **One worker process:** rate limits, phrases and the queue are kept in memory. Several workers would need Redis or similar.
The first run downloads Chatterbox from Hugging Face (`ResembleAI/chatterbox`, MIT licence).

## Data
CMU ARCTIC (http://festvox.org/cmu_arctic/), speakers clb, slt, bdl and rms (US English), plus ksp (Indian English), awb (Scottish English) and jmk (Canadian English) for the accent check. The audio is not stored in this repo, apart from the few samples on the showcase page.
The evaluation set used by the Kaggle notebooks is the Kaggle dataset `hardikgautam25/cmu-arctic-voice-clone-eval` (Kaggle account `hardikgautam25`; the GitHub account is `gautamhardik`). Rebuild it locally with `python week2/build_eval_set.py`.

## Credits
Borrowed (not this project's own work):
- **Cloning models:** Chatterbox (Resemble AI, [MIT](https://github.com/resemble-ai/chatterbox/blob/master/LICENSE) for code and weights; used in the studio; it adds its own Perth watermark), XTTS-v2 (Coqui, [Coqui Public Model License](https://coqui.ai/cpml), non-commercial; benchmark only), OpenVoice V2 and MeloTTS (MyShell, MIT; benchmark only).
- **Watermark:** AudioSeal (Meta, MIT).
- **Web app:** Three.js 0.187 (MIT) for the 3D scene; fonts Geist, Instrument Serif and JetBrains Mono (SIL OFL 1.1). Copies and licences are in `voiceclone/webapp/vendor/` and `voiceclone/webapp/fonts/`. The page design, shaders and interface code are this project's own; the simplex-noise shader function is by Ian McEwan and Stefan Gustavson (MIT).
- **Speaker similarity:** SpeechBrain ECAPA.
- **Transcription:** faster-whisper.
- **Audio, UI and data:** librosa, Gradio, and the CMU ARCTIC databases (Carnegie Mellon University).

This project's own work: the evaluation set and method (held-out similarity, baselines, confidence intervals), the analysis and scoring code, the Kaggle notebooks (including the fixes needed to run OpenVoice V2 today), the studio and its input checks, the watermark integration and its evaluation, the tests, and the showcase page.

## Responsible use
- **Consent:** the studio only clones after the user confirms they have the speaker's permission. It can also check spoken consent, where the speaker reads a random phrase and the studio checks the words and the voice; the API always requires this.
- **Labelling:** every output is watermarked and tagged as AI-generated, and the studio can check any file for the watermark.
- **Limits:** the spoken check stops casual misuse, not a determined attacker. A clone made with another tool can pass the voice check (`voiceclone/consent.py` gives the numbers), and the watermark can be removed by heavy noise or a speed change.

## Licence
The project's own code is under the MIT licence ([LICENSE](LICENSE)). The models, libraries and recordings it uses keep their own licences (see Credits). The studio's model, Chatterbox, is MIT-licensed; the XTTS-v2 clips used in the benchmark and on the showcase page are non-commercial under the [CPML](https://coqui.ai/cpml).
