# Model checks: generation settings, a newer model, noisy references

Four questions about the chosen model, XTTS-v2, each answered with the same scoring as the main
comparison (`week3/score.py`: held-out ECAPA speaker similarity and Whisper word error rate,
95% bootstrap intervals). Runs use the four US CMU ARCTIC speakers (bdl, clb, rms, slt), and section 4 adds the three accented speakers.
Clips are paired: the same sentence, speaker and random seed (`1000 + sentence index`) in every
variant, so differences are measured clip by clip.

## 1. Do other XTTS-v2 generation settings help?
**No.** The published defaults (temperature 0.75, top_p 0.85, top_k 50, repetition penalty 5.0)
are as good as anything tried.

- **Grid:** temperature 0.3 / 0.5 / 0.9, top_p 0.6 / 0.95, repetition penalty 2 / 10, each changed
  alone from the default (8 variants, 10 s references).
- **No choosing on the test set:** the setting was chosen on 20 separate tuning sentences
  (`arctic_a0031`–`a0050`, built with `week2/build_eval_set.py --dev`). The rule was fixed
  before any result was seen (`compare_variants.py` docstring):
  1. Drop any setting more than 1 point worse in word error rate.
  2. Take the highest similarity.
  3. Adopt it only if its paired 95% interval against the default is above zero.

| Sentences | Result | Table |
| :--- | :--- | :--- |
| Tuning (80 clips per setting) | Best: temperature 0.3, +0.004 (−0.004 to +0.012), so the **default is kept**. Only temperature 0.9 is clearly worse (−0.008). | [xtts_settings_tuning.md](../figures/experiments/xtts_settings_tuning.md) |
| Test (120 clips) | Default 0.444, temperature 0.3 0.444 (paired −0.000, −0.007 to +0.007) | [xtts_settings_test.md](../figures/experiments/xtts_settings_test.md) |

## 2. Is XTTS-v2 still the right model? Chatterbox on the same 30 sentences
**Chatterbox scores higher.** [Chatterbox](https://github.com/resemble-ai/chatterbox) is by Resemble AI.
Version `chatterbox-tts` 0.1.7 was run with its default settings.

| Reference | Chatterbox | XTTS-v2 | Paired difference (95% CI) |
| :--- | :--- | :--- | :--- |
| 10 s | 0.552 (0.540–0.566), 78% of the gap, WER 2.5% | 0.443 (0.427–0.457), 59%, WER 2.8% | +0.110 (+0.095 to +0.124) |
| 6 s | 0.547 | 0.442 | +0.105 |
| 3 s | 0.521 | 0.408 | +0.113 |

- **Consistency:** Chatterbox is higher on 105–108 of the 120 clips at each length, and for all four speakers.
  At 10 s, Chatterbox vs XTTS-v2 by speaker:

| Speaker | Chatterbox | XTTS-v2 |
| :--- | ---: | ---: |
| bdl | 0.495 | 0.470 |
| clb | 0.596 | 0.511 |
| rms | 0.513 | 0.372 |
| slt | 0.605 | 0.418 |

- **Word error rates** are similar.
- **Speed:** on a Kaggle GPU (type not logged), 3.6 s per clip on average for 3.1 s of audio, so roughly real time.
- **Licence:** MIT for the code (repository LICENSE) and the weights (Hugging Face model card
  `ResembleAI/chatterbox`), unlike XTTS-v2 (CPML, non-commercial).
- **Watermark:** Chatterbox always adds Resemble's Perth watermark to its output.
- **Install:** it pins `torch==2.6.0`, `numpy<2`, `transformers==5.2.0` and `gradio==6.8.0`. The project's
  requirements now follow these pins (XTTS-v2 needed transformers < 5, so the two cannot share one environment).
- **Limits:** one metric (ECAPA similarity), no listening test, one seed per clip. Accented and
  noisy speech are covered in section 4.
- **Decision: the studio now uses Chatterbox** (English only, default settings, no noise reduction).
  The watermark robustness test was re-run on Chatterbox clips; the consent threshold comes from real
  recordings only, so it did not change.

## 3. What happens with noisy recordings?
**Quality drops sharply, and the studio's noise reduction helps only with steady hiss.**
`make_noisy_refs.py` damages the 10 s references in a reproducible way:
- **Noise types:** white noise at 20 and 10 dB SNR; babble at 10 dB (5 other CMU speakers talking at once); synthetic room reverb with RT60 0.6 s.
- **Noise reduction:** each type is also run through the studio's noise-reduction option.
- **Same path as an upload:** every reference then goes through `prepare_reference`, as an upload would.
- **Run:** XTTS-v2 default settings, 30 test sentences, 120 clips per condition.

| Reference | Similarity | vs clean (95% CI) | WER |
| :--- | ---: | :--- | ---: |
| Clean | 0.445 | — | 1.7% |
| Reverb | 0.388 | −0.057 (−0.068 to −0.047) | 7.1% |
| White noise 20 dB | 0.364 | −0.081 (−0.093 to −0.069) | 4.0% |
| Babble 10 dB | 0.362 | −0.083 (−0.097 to −0.069) | 5.4% |
| Babble 10 dB + noise reduction | 0.309 | −0.136 | 5.2% |
| Reverb + noise reduction | 0.302 | −0.143 | 5.3% |
| White noise 10 dB + noise reduction | 0.276 | −0.169 | 5.7% |
| White noise 10 dB | 0.242 | −0.203 (−0.217 to −0.190) | 8.3% |

- **What noise does to the clone:**
  Noise and echo pull the similarity down by 0.06–0.20, and the transcript error rate rises to 4–8%.
- **Noise reduction (`noisereduce`):** it helps with strong steady hiss (0.242 → 0.276), but it
  makes babble (0.362 → 0.309) and reverb (0.388 → 0.302) worse.
  The studio's checkbox is off by default, and its label now says so.
- Full table: [xtts_noisy_references.md](../figures/experiments/xtts_noisy_references.md).

## 4. Does Chatterbox's lead hold on accents and noise?
**Yes, with one exception: after noise reduction, the two models are level.**
The same accented and noisy sets were run through Chatterbox (`kaggle_chatterbox_accent_noisy/`).
Every clip is paired with its XTTS-v2 clip: same sentence, speaker and seed.

**Accented speakers:** ksp (Indian English), awb (Scottish), jmk (Canadian); 30 sentences.
The same-speaker level is 0.684 and the different-speaker level 0.142.

| Reference | Chatterbox | XTTS-v2 | Paired difference (95% CI) |
| :--- | :--- | :--- | :--- |
| 10 s | 0.559 (0.544–0.574), 77% of the gap, WER 4.4% | 0.435 (0.417–0.453), 54%, WER 4.9% | +0.124 (+0.100 to +0.147) |
| 6 s | 0.552 | 0.426 | +0.126 (+0.103 to +0.151) |
| 3 s | 0.535 | 0.408 | +0.127 (+0.099 to +0.156) |

- **By speaker at 10 s:** Chatterbox is higher for all three. The gap is largest for ksp.

| Speaker | Chatterbox | XTTS-v2 |
| :--- | ---: | ---: |
| ksp (Indian English) | 0.621 | 0.363 |
| awb (Scottish) | 0.497 | 0.405 |
| jmk (Canadian) | 0.558 | 0.537 |

- **Caveat:** one speaker per accent.
- **Table:** [figures/accent/results_table.md](../figures/accent/results_table.md).

**Noisy references:** 4 US speakers, 10 s references.

| Reference | XTTS-v2 | Chatterbox | Difference (95% CI) |
| :--- | ---: | ---: | :--- |
| Clean | 0.445 | 0.549 | +0.104 (+0.089 to +0.118) |
| White noise 20 dB | 0.364 | 0.463 | +0.099 (+0.082 to +0.116) |
| White noise 10 dB | 0.242 | 0.321 | +0.079 (+0.058 to +0.100) |
| Babble 10 dB | 0.362 | 0.471 | +0.109 (+0.092 to +0.125) |
| Reverb | 0.388 | 0.465 | +0.078 (+0.061 to +0.095) |
| White 10 dB + noise reduction | 0.276 | 0.270 | −0.006 (−0.025 to +0.013) |
| Babble 10 dB + noise reduction | 0.309 | 0.284 | −0.025 (−0.043 to −0.007) |
| Reverb + noise reduction | 0.302 | 0.306 | +0.004 (−0.012 to +0.020) |

- **Without noise reduction:** Chatterbox stays ahead under every kind of noise. Its word error
  rate under noise is also lower (1.9–4.0% vs 4.0–8.3%).
- **With noise reduction:** the two models are level, and noise reduction makes Chatterbox worse in
  all three cases. For Chatterbox, noise reduction should not be offered at all.
- **Tables:** [noisy_xtts_vs_chatterbox.md](../figures/experiments/noisy_xtts_vs_chatterbox.md),
  [chatterbox_noisy_references.md](../figures/experiments/chatterbox_noisy_references.md).

## Reproduce
```
python week2/build_eval_set.py <cmu_arctic_dir> <eval_set_dev> --dev    # tuning sentences
python experiments/make_noisy_refs.py <eval_set_v2> <cmu_arctic_dir> <noisy_refs>
# GPU (Kaggle): experiments/kaggle_xtts_settings/, kaggle_chatterbox/, kaggle_chatterbox_accent_noisy/
python week3/score.py <eval_set> <outputs>/<variant> <variant> <scores_dir>/<variant>.csv
python experiments/compare_variants.py <scores_dir> default <out.md> --choose   # tuning set
python experiments/compare_variants.py <scores_dir> clean <out.md>             # noisy references
python week3/compare.py <scores_v3> figures                                     # main table with Chatterbox
```
