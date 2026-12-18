"""Score cloned speech against the speakers' real recordings.

For every clip it computes:
  sim_heldout  PRIMARY. Mean cosine similarity (ECAPA speaker embeddings) between the clip and
               the speaker's real recordings of the OTHER test sentences. The model never saw
               these recordings, so this measures the voice, not copying of the reference.
  sim_ref      Similarity to the reference audio the model was given. Secondary: it is
               inflated because the model was conditioned on exactly this audio.
  sim_real     Similarity to the real recording of the same sentence.
  wer          Word error rate of a Whisper transcript against the sentence text.
In "real" mode it scores the real recordings themselves and also writes the different-speaker
baseline (real recordings of other speakers, other sentences).

Usage:
    python week3/score.py <eval_set_dir> <outputs_dir> <model_name> <out_csv>
<outputs_dir> holds <speaker>/ref<N>s/<id>.wav (the layout the Week 2 notebooks write).
Use model_name "real" (and any outputs_dir) to score the real recordings.
Add --no-wer to skip transcription (similarity only).
"""
import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from voiceclone.config import REF_LENGTHS
from voiceclone.metrics import file_similarity as cos
from voiceclone.metrics import heldout_ids, normalise, transcribe


def speakers_in(eval_dir):
    """The speakers an evaluation set holds, from its 10 s reference files (in a fixed order)."""
    return sorted(p.name.split("_")[0] for p in (Path(eval_dir) / "refs").glob("*_ref10s.wav"))


def main(eval_dir, out_dir, model, out_csv, with_wer=True):
    import jiwer
    eval_dir, out_dir = Path(eval_dir), Path(out_dir)
    tests = pd.read_csv(eval_dir / "tests.csv")
    ids = list(tests["id"])
    real = lambda spk, i: eval_dir / "real" / f"{spk}_{i}.wav"
    rows = []

    def score(spk, ref_s, tid, text, clip, ref):
        hyp = transcribe(clip) if with_wer else ""
        rows.append({
            "model": model, "speaker": spk, "ref_s": ref_s, "id": tid,
            "sim_heldout": float(np.mean([cos(clip, real(spk, j)) for j in heldout_ids(ids, tid)])),
            "sim_ref": cos(clip, ref),
            "sim_real": cos(clip, real(spk, tid)) if model != "real" else np.nan,
            "wer": jiwer.wer(normalise(text), normalise(hyp)) if with_wer else np.nan,
            "ref_text": normalise(text), "hyp": hyp,
        })

    speakers = speakers_in(eval_dir)
    for spk in speakers:
        for _, t in tests.iterrows():
            if model == "real":
                score(spk, 0, t["id"], t["text"], real(spk, t["id"]), eval_dir / "refs" / f"{spk}_ref10s.wav")
                continue
            for n in REF_LENGTHS:
                clip = out_dir / spk / f"ref{n}s" / f"{t['id']}.wav"
                if clip.exists():
                    score(spk, n, t["id"], t["text"], clip, eval_dir / "refs" / f"{spk}_ref{n}s.wav")
        print(spk, "done", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(out_csv, index=False)

    if model == "real":
        other = [{"pair": f"{a}-{b}", "sim": cos(real(a, i), real(b, j))}
                 for a, b in itertools.combinations(speakers, 2) for i in ids for j in ids if i != j]
        pd.DataFrame(other).to_csv(Path(out_csv).with_name("different_speakers.csv"), index=False)

    print(df.groupby(["speaker", "ref_s"])[["sim_heldout", "sim_ref", "wer"]].mean().round(3).to_string())
    print("overall:", df[["sim_heldout", "sim_ref", "wer"]].mean().round(3).to_dict())


if __name__ == "__main__":
    # optional 5th argument "--no-wer": similarity only (used for the OpenVoice settings grid)
    main(*sys.argv[1:5], with_wer="--no-wer" not in sys.argv[5:])
