"""Compare variants of one model (generation settings, or noisy references) against a baseline variant.

Each variant has its own score file from `week3/score.py` (model name = variant name). Clips are
matched on (speaker, reference length, sentence), so every difference is paired: same sentence,
same speaker, same random seed. The 95% interval is a bootstrap over the matched clips.

Rule for choosing a generation setting (fixed before any results were seen):
  1. Use the tuning sentences only.
  2. Drop any setting whose pooled word error rate is more than 1 percentage point worse than the default.
  3. Of the rest, take the highest mean held-out similarity, and adopt it only if its paired
     difference from the default has a 95% interval above zero. Otherwise keep the default.
  4. Report the chosen setting and the default on the test sentences.

Usage:
    python experiments/compare_variants.py <scores_dir> <baseline> <out_md> [--choose]
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "week3"))
from compare import bootstrap_ci, pooled_wer

KEY = ["speaker", "ref_s", "id"]
MAX_WER_LOSS = 0.01


def load(scores_dir):
    return {f.stem: pd.read_csv(f) for f in sorted(Path(scores_dir).glob("*.csv"))}


def table(runs, baseline):
    base = runs[baseline]
    rows = []
    for name, df in runs.items():
        m = df.merge(base, on=KEY, suffixes=("", "_b"))
        assert len(m) == len(df) == len(base), f"{name}: clips do not match the baseline"
        d = m["sim_heldout"] - m["sim_heldout_b"]
        lo, hi = bootstrap_ci(d) if name != baseline else (0.0, 0.0)
        rows.append({"variant": name, "n": len(df), "sim_heldout": df["sim_heldout"].mean(),
                     "delta": d.mean(), "delta_low": lo, "delta_high": hi,
                     "wer": pooled_wer(df), "wer_diff": pooled_wer(df) - pooled_wer(base)})
    return pd.DataFrame(rows).sort_values("sim_heldout", ascending=False)


def choose(t, baseline):
    ok = t[(t["variant"] != baseline) & (t["wer_diff"] <= MAX_WER_LOSS)]
    if ok.empty:
        return baseline, "no setting kept word error rate within 1 point of the default"
    best = ok.iloc[0]
    lo, hi, gain = best["delta_low"], best["delta_high"], best["delta"]
    if lo > 0:
        return best["variant"], f"{best['variant']}: {gain:+.3f} ({lo:+.3f} to {hi:+.3f}) over the default"
    return baseline, (f"best was {best['variant']} ({gain:+.3f}, {lo:+.3f} to {hi:+.3f}), "
                      "an interval that includes zero, so the default is kept")


def markdown(t, baseline):
    lines = [f"| Variant | Clips | Held-out similarity | Paired difference vs {baseline} (95% CI) | Word error rate | WER change |",
             "| :--- | ---: | ---: | :--- | ---: | ---: |"]
    for _, r in t.iterrows():
        base = r["variant"] == baseline
        delta = "—" if base else f"{r['delta']:+.3f} ({r['delta_low']:+.3f} to {r['delta_high']:+.3f})"
        wd = "—" if base else f"{r['wer_diff'] * 100:+.1f}"
        lines.append(f"| {r['variant']} | {r['n']} | {r['sim_heldout']:.3f} | {delta} | {r['wer'] * 100:.1f}% | {wd} |")
    return "\n".join(lines) + "\n"


def main(scores_dir, baseline, out_md, pick=False):
    t = table(load(scores_dir), baseline)
    text = markdown(t, baseline)
    if pick:
        chosen, why = choose(t, baseline)
        text += f"\nChosen: **{chosen}**. {why}.\n"
    Path(out_md).parent.mkdir(parents=True, exist_ok=True)
    Path(out_md).write_text(text, encoding="utf-8")
    t.round(4).to_csv(Path(out_md).with_suffix(".csv"), index=False)
    print(text)


if __name__ == "__main__":
    main(*sys.argv[1:4], pick="--choose" in sys.argv[4:])
