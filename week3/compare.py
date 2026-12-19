"""Combine score CSVs (from week3/score.py) into one results table and chart.

Primary metric: held-out speaker similarity (clone vs the speaker's real recordings of other
sentences, which the model never saw). Baselines: real recordings of the same speaker (other
sentences) and of different speakers. "Gap closed" places a system between the two:
0% = sounds like a different person, 100% = as similar as the speaker's own recordings.

Usage:
    python week3/compare.py <scores_dir> <out_dir>
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

MODELS = {"xtts_v2": "XTTS-v2", "chatterbox": "Chatterbox", "openvoice_v2": "OpenVoice V2",
          "melo_base": "MeloTTS base voice (no cloning)"}


def pooled_wer(df):
    """Word error rate over all words together (not the mean of per-sentence rates)."""
    import jiwer

    from voiceclone.metrics import normalise
    # Both sides go through the same normaliser (the transcript is stored raw).
    return jiwer.wer([normalise(t) for t in df.ref_text.astype(str)], [normalise(h) for h in df.hyp.fillna("").astype(str)])


def bootstrap_ci(x, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    x = np.asarray(x)
    means = [rng.choice(x, x.size).mean() for _ in range(n)]
    return np.percentile(means, [2.5, 97.5])


def baselines(scores_dir):
    real = pd.read_csv(Path(scores_dir) / "real.csv")
    other = pd.read_csv(Path(scores_dir) / "different_speakers.csv")
    return real, real.sim_heldout.mean(), other.sim.mean()


def results(scores_dir):
    """One row per (model, reference length) with similarity, CI, gap closed and pooled WER."""
    _, same, diff = baselines(scores_dir)
    rows = []
    for m in MODELS:
        f = Path(scores_dir) / f"{m}.csv"
        if not f.exists():
            continue
        df = pd.read_csv(f)
        for ref_s, g in df.groupby("ref_s"):
            lo, hi = bootstrap_ci(g.sim_heldout)
            rows.append({"model": m, "ref_s": ref_s, "n": len(g), "sim_heldout": g.sim_heldout.mean(),
                         "ci_low": lo, "ci_high": hi, "gap_closed": (g.sim_heldout.mean() - diff) / (same - diff) * 100,
                         "sim_ref": g.sim_ref.mean(), "wer": pooled_wer(g) if "ref_text" in g else g.wer.mean()})
    return pd.DataFrame(rows)


def main(scores_dir, out_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    real, same, diff = baselines(scores_dir)
    table = results(scores_dir)

    lines = ["| System | Reference | Held-out similarity (95% CI) | Gap closed | Word error rate |",
             "| :--- | :--- | :--- | ---: | ---: |",
             f"| Real recording, same speaker | — | {same:.3f} | 100% | {pooled_wer(real) * 100:.1f}% |",
             f"| Real recording, different speaker | — | {diff:.3f} | 0% | — |"]
    order = {m: k for k, m in enumerate(MODELS)}
    table = table.assign(_order=table["model"].map(order)).sort_values(["_order", "ref_s"], ascending=[True, False])
    for _, r in table.drop(columns="_order").iterrows():
        ref = "—" if r.model == "melo_base" else f"{r.ref_s:.0f} s"
        lines.append(f"| {MODELS[r.model]} | {ref} | {r.sim_heldout:.3f} ({r.ci_low:.3f}–{r.ci_high:.3f}) | "
                     f"{r.gap_closed:.0f}% | {r.wer * 100:.1f}% |")
    (out_dir / "results_table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    table.round(4).to_csv(out_dir / "results_table.csv", index=False)
    print("\n".join(lines))

    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2), constrained_layout=True)
    for m, label in MODELS.items():
        t = table[table.model == m].sort_values("ref_s")
        if t.empty:
            continue
        if m == "melo_base":
            ax[0].axhline(t.sim_heldout.iloc[0], color="grey", ls=":", label=label)
            continue
        ax[0].errorbar(t.ref_s, t.sim_heldout, yerr=[t.sim_heldout - t.ci_low, t.ci_high - t.sim_heldout],
                       fmt="o-", capsize=3, label=label)
        ax[1].plot(t.ref_s, t.wer * 100, "o-", label=label)
    ax[0].axhline(same, color="green", ls="--", label="real, same speaker")
    ax[0].axhline(diff, color="red", ls="--", label="real, different speaker")
    ax[0].set(title="Speaker similarity to held-out recordings (95% CI)", xlabel="Reference length (s)",
              ylabel="ECAPA cosine similarity", xticks=[3, 6, 10], ylim=(0, 1.0))
    ax[0].legend(fontsize=8, loc="upper center", ncol=2)
    ax[1].axhline(pooled_wer(real) * 100, color="green", ls="--", label="real recordings")
    ax[1].set(title="Word error rate (Whisper small.en, pooled)", xlabel="Reference length (s)", ylabel="WER (%)",
              xticks=[3, 6, 10], ylim=(0, 7))
    ax[1].legend(fontsize=8)
    fig.savefig(out_dir / "model_comparison.png", dpi=120)
    print(out_dir / "model_comparison.png")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
