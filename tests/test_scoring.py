import pandas as pd
import pytest

from voiceclone.metrics import gap_closed, heldout_ids, normalise


@pytest.mark.parametrize(("raw", "expected"), [
    ("Author of the danger trail, Philip Steels, etc.", "author of the danger trail philip steels et cetera"),
    ("Not at this particular case, Tom, apologized Whittemore.", "not at this particular case tom apologized whittemore"),
    ("well-known   SPACES", "well known spaces"),
])
def test_normalise(raw, expected):
    assert normalise(raw) == expected


def test_gap_closed_endpoints():
    assert gap_closed(0.67, same=0.67, different=0.07) == pytest.approx(100)
    assert gap_closed(0.07, same=0.67, different=0.07) == pytest.approx(0)


def test_heldout_excludes_own_sentence_only():
    ids = ["a1", "a2", "a3"]
    assert heldout_ids(ids, "a2") == ["a1", "a3"]


def test_results_table_uses_heldout_metric(tmp_path):
    import compare
    rows = []
    for model, sim in [("xtts_v2", 0.4), ("openvoice_v2", 0.2)]:
        for ref in (3, 6, 10):
            rows.append({"model": model, "speaker": "clb", "ref_s": ref, "id": "a1", "sim_heldout": sim,
                         "sim_ref": sim + 0.1, "sim_real": sim, "wer": 0.05, "ref_text": "a b", "hyp": "a b"})
    pd.DataFrame(rows[:3]).to_csv(tmp_path / "xtts_v2.csv", index=False)
    pd.DataFrame(rows[3:]).to_csv(tmp_path / "openvoice_v2.csv", index=False)
    pd.DataFrame([{"model": "real", "speaker": "clb", "ref_s": 0, "id": "a1", "sim_heldout": 0.67, "sim_ref": 0.68,
                   "sim_real": None, "wer": 0.0, "ref_text": "a b", "hyp": "a b"}]).to_csv(tmp_path / "real.csv", index=False)
    pd.DataFrame([{"pair": "clb-rms", "sim": 0.07}]).to_csv(tmp_path / "different_speakers.csv", index=False)
    table = compare.results(tmp_path)
    xtts10 = table[(table.model == "xtts_v2") & (table.ref_s == 10)].iloc[0]
    assert xtts10.sim_heldout == pytest.approx(0.4)
    assert xtts10.gap_closed == pytest.approx((0.4 - 0.07) / (0.67 - 0.07) * 100)


def test_pooled_wer_normalises_raw_transcripts():
    import compare
    df = pd.DataFrame({"ref_text": ["author of the danger trail philip steels et cetera"],
                       "hyp": ["Author of the Danger Trail, Philip Steels, etc."]})
    assert compare.pooled_wer(df) == 0.0
