import numpy as np
import pandas as pd
import pytest

from compare_variants import choose, table
from make_noisy_refs import at_snr, room_impulse

TEXT = "the cat sat on the mat"


def scores(sim, hyp=TEXT, n=40, seed=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({"speaker": "clb", "ref_s": 10, "id": [f"a{i}" for i in range(n)],
                         "sim_heldout": sim + rng.normal(0, 0.01, n), "ref_text": TEXT, "hyp": hyp})


def test_clear_gain_is_chosen():
    t = table({"default": scores(0.40), "better": scores(0.45, seed=1)}, "default")
    assert choose(t, "default")[0] == "better"


def test_gain_with_worse_wer_is_rejected():
    t = table({"default": scores(0.40), "garbled": scores(0.45, hyp="the dog sat", seed=1)}, "default")
    assert choose(t, "default")[0] == "default"


def test_noise_level_gain_keeps_default():
    t = table({"default": scores(0.40), "same": scores(0.40, seed=1)}, "default")
    assert choose(t, "default")[0] == "default"


def test_unmatched_clips_are_refused():
    with pytest.raises(AssertionError):
        table({"default": scores(0.40), "short": scores(0.40, n=10)}, "default")


def test_snr_is_exact():
    rng = np.random.default_rng(0)
    speech, noise = rng.standard_normal(16000), rng.standard_normal(16000) * 3
    mixed = at_snr(speech, noise, 10)
    added = mixed - speech
    assert 20 * np.log10(np.sqrt(np.mean(speech ** 2)) / np.sqrt(np.mean(added ** 2))) == pytest.approx(10)


def test_room_impulse_decays():
    ir = room_impulse(np.random.default_rng(0))
    assert ir[0] == 1.0
    tail = np.abs(ir[1:])
    assert tail[: len(tail) // 10].mean() > 10 * tail[-len(tail) // 10:].mean()
