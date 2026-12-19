"""Copy audio samples and figures into site/assets for the static showcase page.

For each speaker: the 10 s reference, the real recording of one test sentence, and the XTTS-v2
and OpenVoice V2 clones of that sentence. Clones are watermarked and tagged before publishing.

Usage:
    python week4/build_site_assets.py <eval_set_dir> <xtts_dir> <openvoice_dir> <site_dir>
"""
import re
import shutil
import sys
from pathlib import Path

import librosa
import pandas as pd
import soundfile as sf

from voiceclone import watermark

SPEAKERS = ["clb", "slt", "bdl", "rms"]
SENTENCE = "arctic_a0002"


def main(eval_dir, xtts_dir, ov_dir, site_dir):
    eval_dir, xtts_dir, ov_dir, site_dir = map(Path, (eval_dir, xtts_dir, ov_dir, site_dir))
    audio = site_dir / "assets" / "audio"
    audio.mkdir(parents=True, exist_ok=True)
    for old in audio.glob("*.wav"):
        old.unlink()                            # the page uses MP3 (about 9x smaller)
    for spk in SPEAKERS:
        for name, src in [("reference", eval_dir / "refs" / f"{spk}_ref10s.wav"), ("real", eval_dir / "real" / f"{spk}_{SENTENCE}.wav")]:
            y, sr = librosa.load(src, sr=None, mono=True)
            with sf.SoundFile(audio / f"{spk}_{name}.mp3", "w", samplerate=sr, channels=1, format="MP3",
                              subtype="MPEG_LAYER_III", compression_level=0.6) as f:
                f.comment = "CMU ARCTIC (Carnegie Mellon University); trimmed and loudness-normalised"
                f.write(y)
        for name, src in [("xtts", xtts_dir), ("openvoice", ov_dir)]:
            y, sr = librosa.load(src / spk / "ref10s" / f"{SENTENCE}.wav", sr=None, mono=True)
            model = "XTTS-v2" if name == "xtts" else "OpenVoice V2"
            watermark.save_tagged(audio / f"{spk}_{name}.mp3", watermark.embed(y, sr), sr, model_name=model)
    figs = Path(__file__).resolve().parents[1] / "figures"
    for f in ["model_comparison.png", "compare_speakers.png"]:
        shutil.copy(figs / f, site_dir / "assets" / f)
    total = sum(p.stat().st_size for p in (site_dir / "assets").rglob("*") if p.is_file())
    print(f"assets: {total / 1e6:.1f} MB")


if __name__ == "__main__" and (len(sys.argv) < 2 or sys.argv[1] != "render"):
    main(*sys.argv[1:5])


# ---------------------------------------------------------------------------------------------
# Generated page sections (audit M9): the numbers on the page come from the result files, so
# they cannot drift from them. Run:
#   python week4/build_site_assets.py render <results_table.csv> <scores_dir> <site_dir>
# ---------------------------------------------------------------------------------------------
NAMES = {"xtts_v2": "XTTS-v2", "chatterbox": "Chatterbox", "openvoice_v2": "OpenVoice V2", "melo_base": "MeloTTS base voice (no cloning)"}


def _replace(html, name, body):
    return re.sub(rf"<!--GEN:{name}-->.*?<!--/GEN:{name}-->", lambda _: f"<!--GEN:{name}-->{body}<!--/GEN:{name}-->", html, flags=re.S)


def render(results_csv, scores_dir, site_dir):
    scores_dir, site_dir = Path(scores_dir), Path(site_dir)
    t = pd.read_csv(results_csv)
    real = pd.read_csv(scores_dir / "real.csv")
    same, diff = real.sim_heldout.mean(), pd.read_csv(scores_dir / "different_speakers.csv").sim.mean()
    n_sent = real.id.nunique()
    x = t[(t.model == "xtts_v2")].set_index("ref_s")
    o = t[(t.model == "openvoice_v2")].set_index("ref_s")
    rob = pd.read_csv(scores_dir / "watermark_robustness_chatterbox.csv")  # clones from the studio's model
    fa = pd.read_csv(scores_dir / "watermark_false_alarms.csv")
    n_clones = rob["clip"].nunique()
    unchanged = rob[rob["edit"] == "unchanged"]

    stats = f'''<div class="stats">
    <div class="stat"><b>{x.loc[10, "sim_heldout"]:.3f}</b><span>XTTS-v2 similarity to the speaker's real recordings it never saw (same speaker: {same:.3f}, different speaker: {diff:.3f})</span></div>
    <div class="stat"><b>{x.loc[10, "gap_closed"]:.0f}%</b><span>of the gap from "different person" to "same person" closed by XTTS-v2 (OpenVoice V2: {o.loc[10, "gap_closed"]:.0f}%)</span></div>
    <div class="stat"><b>{int((fa.p > 0.5).sum())} / {len(fa)}</b><span>real CMU recordings wrongly flagged as watermarked; {int((unchanged.p_marked > 0.5).sum())} / {n_clones} watermarked clones detected</span></div>
  </div>'''

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "week3"))
    import compare
    real_wer = compare.pooled_wer(real)
    rows = [f'<tr><td>Real recording, same speaker</td><td>—</td><td class="n">{same:.3f}</td><td class="n">100%</td><td class="n">{real_wer * 100:.1f}%</td></tr>',
            f'<tr><td>Real recording, different speaker</td><td>—</td><td class="n">{diff:.3f}</td><td class="n">0%</td><td class="n">—</td></tr>']
    order = {m: k for k, m in enumerate(NAMES)}
    t = t.assign(_order=t["model"].map(order)).sort_values(["_order", "ref_s"], ascending=[True, False])
    for _, r in t.iterrows():
        ref = "—" if r.model == "melo_base" else f"{r.ref_s:.0f} s"
        best = ' class="best"' if (r.model == "xtts_v2" and r.ref_s == 10) else ""
        rows.append(f'<tr{best}><td>{NAMES[r.model]}</td><td>{ref}</td><td class="n">{r.sim_heldout:.3f} '
                    f'<small>({r.ci_low:.3f}–{r.ci_high:.3f})</small></td><td class="n">{r.gap_closed:.0f}%</td><td class="n">{r.wer * 100:.1f}%</td></tr>')
    xs = pd.read_csv(scores_dir / "xtts_v2.csv").pivot_table(index=["speaker", "id"], columns="ref_s", values="sim_heldout")

    def paired(a, b):
        d = (xs[b] - xs[a]).to_numpy()
        lo, hi = compare.bootstrap_ci(d)
        return d.mean(), lo, hi

    def step_text(a, b):
        m, lo, hi = paired(a, b)
        verdict = "a measurable gain" if lo > 0 else ("a measurable loss" if hi < 0 else "no measurable difference")
        return f"from {a} to {b} seconds of reference: {m:+.3f} (95% CI {lo:+.3f} to {hi:+.3f}), {verdict}"
    c = t[t["model"] == "chatterbox"].set_index("ref_s")
    chatterbox_text = "" if c.empty else (
        f"Chatterbox (Resemble AI, MIT licence), tested after the first version of the studio, scores higher still: "
        f"{c.loc[10, 'sim_heldout']:.3f} at 10 s ({c.loc[10, 'gap_closed']:.0f}% of the gap), higher than XTTS-v2 for all four speakers. "
        "The studio now uses Chatterbox. ")
    results_intro = f'''<p>4 speakers × {n_sent} held-out sentences × 3 reference lengths per model. <b>Speaker similarity</b> is the cosine between ECAPA speaker embeddings of the clone and of the speaker's real recordings of <i>other</i> sentences, which the model never heard. <b>Gap closed</b> places it between a different speaker (0%) and the speaker's own recordings (100%). <b>Word error rate</b> compares a Whisper transcript with the text (pooled over all words).</p>
<figure><img src="assets/model_comparison.png" alt="Held-out speaker similarity with 95% confidence intervals, and word error rate, by reference length"><figcaption>Left: similarity to held-out real recordings, with 95% bootstrap confidence intervals and the same-speaker and different-speaker levels. Right: word error rate.</figcaption></figure>
<table>
  <thead><tr><th>System</th><th>Reference</th><th class="n">Held-out similarity (95% CI)</th><th class="n">Gap closed</th><th class="n">Word error rate</th></tr></thead>
  <tbody>
    {chr(10).join("    " + r for r in rows).strip()}
  </tbody>
</table>
<p><b>What this shows.</b> XTTS-v2 gets much closer to the target voice than OpenVoice V2, and their confidence intervals do not overlap. OpenVoice V2 does move its base voice towards the speaker, but it only changes timbre: rhythm and timing stay those of its base voice. For XTTS-v2, paired over the same sentences: {step_text(3, 6)}; {step_text(6, 10)}. {chatterbox_text}Word error rates are low for every system; some of the errors are names such as "Whittemore", which the transcriber itself gets wrong.</p>
'''
    limits = (f'<p class="note">Limits: {n_sent} sentences per speaker, 4 speakers, all US English studio speech, one sampling seed per clip. '
              'XTTS-v2 output varies from run to run, so single clips can score well above or below these averages. '
              'OpenVoice V2 is shown with the best of 8 settings tried (embedding method × tau).</p>')

    rate = rob.assign(det=rob.p_marked > 0.5).groupby("edit", sort=False).det.mean()
    label = lambda e: e.replace("_", " ").replace("noise 30dB", "light noise (30 dB)").replace("noise 20dB", "heavier noise (20 dB)").replace("crop 1.5s", "cutting to 1.5 s").replace("speed 1.1x", "a 10% speed change").replace("resample 16k", "resampling").replace("mp3", "MP3").replace("opus", "Opus")
    survives = ", ".join(label(e) for e, r in rate.items() if r >= 0.9 and e != "unchanged")
    fails = ", ".join(label(e) for e, r in rate.items() if r < 0.5)
    wm_rows = []
    for name, g in rob.groupby("edit", sort=False):
        wm_rows.append(f'<tr><td>{name.replace("_", " ")}</td><td class="n">{int((g.p_marked > 0.5).sum())} / {len(g)}</td>'
                       f'<td class="n">{int(((g.p_marked > 0.5) & g.id_ok).sum())} / {len(g)}</td><td class="n">{int((g.p_plain > 0.5).sum())} / {len(g)}</td></tr>')
    wm = f'''<table>
  <thead><tr><th>Edit ({n_clones} Chatterbox clones)</th><th class="n">Detected</th><th class="n">ID read correctly</th><th class="n">False alarms on unmarked copy</th></tr></thead>
  <tbody>
    {chr(10).join("    " + r for r in wm_rows).strip()}
  </tbody>
</table>
<p>The watermark sits about {unchanged.wm_snr_db.median():.0f} dB below the speech. On all {len(fa)} real CMU ARCTIC recordings, the detector flagged {int((fa.p > 0.5).sum())} as watermarked.
It survives {survives}, but not {fails}. So it is a useful signal that audio came from this studio, not proof: a determined person can remove it.</p>'''

    page = site_dir / "index.html"
    html = page.read_text(encoding="utf-8")
    for name, body in [("stats", stats), ("results_intro", results_intro), ("limits", limits), ("watermark", wm)]:
        html = _replace(html, name, body)
    page.write_text(html, encoding="utf-8")
    print("rendered", page)


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "render":
    render(*sys.argv[2:5])
